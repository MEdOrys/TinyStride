"""Run every experiment. Finished rows are kept, so an interrupted run resumes.

python -m scripts.run_experiments [baselines] [grid] [uci] [analyse]     (default: all)
"""
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src import preprocessing as pp
from src.evaluation import bootstrap_f1, by_subject, interval, per_class, summary
from src.models import baseline_parameters, baselines, cnn_macs
from src.pareto import choose, pareto_mask

ROOT = Path(__file__).resolve().parents[1]


def find(root, name):
    hits = [p for p in Path(root).rglob(name) if p.is_dir() and "__MACOSX" not in p.parts]
    if not hits:
        raise SystemExit(f"'{name}' not found under {root}: run python data/download_data.py first")
    return hits[0]


class Store:
    """A CSV of runs plus per-participant confusion matrices."""
    def __init__(self, path, keys):
        self.path, self.keys = Path(path), keys
        self.rows = pd.read_csv(path).to_dict("records") if self.path.exists() else []
        self.done = {tuple(r[k] for k in keys) for r in self.rows}

    def add(self, **row):
        self.rows.append(row)
        self.done.add(tuple(row[k] for k in self.keys))
        pd.DataFrame(self.rows).to_csv(self.path, index=False)


def score(row, probs, parts, classes):
    for part in ("val", "test"):
        X, y, g = parts[part]
        p = probs[part].argmax(1) if probs[part].ndim == 2 else probs[part]
        ids, cms = by_subject(y, p, g, classes)
        row |= {f"{part}_{k}": v for k, v in summary(cms.sum(0)).items()}
        if part == "test":
            row["test_subjects"], row["test_cms"] = json.dumps(ids.tolist()), json.dumps(cms.tolist())
    return row


def run_cnn(store, parts, classes, key, seed, cfg, out, precisions):
    """Train once, then convert and score each precision."""
    from src.benchmark import LiteModel, peak_activation_bytes
    from src.quantization import calibration_set, convert, weight_bytes
    from src.train import train_cnn
    if all((*key.values(), p, seed) in store.done for p in precisions):
        return
    t0 = time.time()
    model, epochs = train_cnn(parts, classes, seed, cfg)
    Xtr, ytr, _ = parts["train"]
    T, C = Xtr.shape[1:]
    cal = calibration_set(Xtr, ytr, cfg["quantization"]["calibration_windows"], seed)
    ref = None
    for prec in precisions:
        blob = convert(model, prec, cal)
        name = "_".join(str(v) for v in key.values())
        f = out / prec.lower() / f"{name}_s{seed}.tflite"
        f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(blob)
        lite = LiteModel(blob)
        probs = {p: lite.predict(parts[p][0]) for p in ("val", "test")}
        ref = probs["test"] if prec == "FP32" else ref
        row = dict(**key, precision=prec, seed=seed, epochs=epochs, params=model.count_params(),
                   macs=cnn_macs(T, C, classes), size_bytes=len(blob), weight_bytes=weight_bytes(blob),
                   peak_activation_bytes=peak_activation_bytes(T, C, prec),
                   latency_us=lite.latency_us(parts["test"][0][0], **cfg["latency"]),
                   prob_mae_vs_fp32=float(np.abs(probs["test"] - ref).mean()),
                   agreement_vs_fp32=float((probs["test"].argmax(1) == ref.argmax(1)).mean()))
        if (*key.values(), prec, seed) not in store.done:
            store.add(**score(row, probs, parts, classes))
    print(key, seed, f"{epochs} epochs, {time.time() - t0:.0f} s", flush=True)


def wisdm(cfg, raw, results):
    segments, qc = pp.load_wisdm(find(raw, "raw"), cfg)
    qc.to_csv(results / "data_quality.csv", index=False)
    split = pp.split_subjects(np.array([s[0] for s in segments]), cfg)
    (results / "split.json").write_text(json.dumps({k: v.tolist() for k, v in split.items()}, indent=1))
    return segments, split


def main(stages=None, cfg_path=ROOT / "configs/experiments.yaml", raw=ROOT / "data/raw",
         results=ROOT / "results", models=ROOT / "models"):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    raw, results, models = Path(raw), Path(results), Path(models)
    results.mkdir(parents=True, exist_ok=True)
    stages = stages or ["baselines", "grid", "uci", "analyse"]
    k, base, grid = len(cfg["data"]["activities"]), cfg["data"]["base_rate_hz"], cfg["grid"]

    if {"baselines", "grid"} & set(stages):
        segments, split = wisdm(cfg, raw, results)
        windows = {r: pp.make_windows(segments, base // r, cfg) for r in grid["rates_hz"]}

    if "baselines" in stages:
        from src.feature_extraction import features
        st = Store(results / "baselines.csv", ["model", "seed"])
        parts = pp.partition(*windows[base], split, "FUSION")
        F = {p: features(v[0]) for p, v in parts.items()}
        for seed in grid["seeds"]:
            for name, m in baselines(seed).items():
                if (name, seed) in st.done:
                    continue
                m.fit(F["train"], parts["train"][1])
                one, t = parts["test"][0][:1], []
                for _ in range(200):               # features + prediction, one window
                    a = time.perf_counter(); m.predict(features(one)); t.append(time.perf_counter() - a)
                row = dict(model=name, seed=seed, params=baseline_parameters(m),
                           size_bytes=len(pickle.dumps(m)), latency_us=float(np.median(t) * 1e6))
                st.add(**score(row, {p: m.predict(F[p]) for p in ("val", "test")}, parts, k))
                print(name, seed, flush=True)

    if "grid" in stages:
        st = Store(results / "metrics.csv", ["sensor", "rate_hz", "precision", "seed"])
        for rate in grid["rates_hz"]:
            for sensor in grid["sensors"]:
                parts = pp.partition(*windows[rate], split, sensor)
                for seed in grid["seeds"]:
                    run_cnn(st, parts, k, dict(sensor=sensor, rate_hz=rate), seed, cfg, models,
                            grid["precisions"])

    if "uci" in stages:
        root = find(raw, "UCI HAR Dataset")
        st = Store(results / "uci_har.csv", ["dataset", "rate_hz", "precision", "seed"])
        for rate in cfg["uci_har"]["rates_hz"]:
            X, y, g, split = pp.load_uci_har(root, rate, cfg)
            parts = pp.partition(X, y, g, split, "FUSION")
            for seed in grid["seeds"]:
                run_cnn(st, parts, 6, dict(dataset="UCI_HAR", rate_hz=rate), seed, cfg,
                        models / "uci_har", ["FP32", "INT8"])

    if "analyse" in stages:
        analyse(cfg, results)


def stack(d):
    return np.array([json.loads(c) for c in d.sort_values("seed").test_cms])


def analyse(cfg, results):
    """Aggregate over seeds, bootstrap participants, find the Pareto front."""
    m, B, grid = pd.read_csv(results / "metrics.csv"), cfg["bootstrap"], cfg["grid"]
    names = list(cfg["data"]["activities"].values())
    key, rows, draws = ["sensor", "rate_hz", "precision"], [], {}
    for cfg_key, d in m.groupby(key):
        cfg_key = (cfg_key[0], int(cfg_key[1]), cfg_key[2])
        cms = stack(d)
        draws[cfg_key] = bootstrap_f1(cms, B["resamples"], B["seed"])
        lo, hi = interval(draws[cfg_key])
        f = per_class(cms.sum(1))[2].mean(0)
        rows.append(dict(zip(key, cfg_key)) | dict(
            seeds=len(d), val_f1=d.val_macro_f1.mean(), test_f1=d.test_macro_f1.mean(),
            test_f1_sd=d.test_macro_f1.std(), ci_low=lo, ci_high=hi,
            test_accuracy=d.test_accuracy.mean(), macs=d.macs.iloc[0], params=d.params.iloc[0],
            size_bytes=d.size_bytes.mean(), weight_bytes=d.weight_bytes.mean(),
            peak_activation_bytes=d.peak_activation_bytes.iloc[0], latency_us=d.latency_us.median(),
            agreement_vs_fp32=d.agreement_vs_fp32.mean()) | {f"f1_{n}": v for n, v in zip(names, f)})
    s = pd.DataFrame(rows)
    s["pareto"] = pareto_mask(s[["size_bytes", "macs"]].to_numpy(), s.val_f1)
    s["feasible"], floor, best = choose(s, cfg["constraints"])
    s["selected"] = s.index == best
    s.to_csv(results / "summary.csv", index=False)

    def contrast(what, a, b):
        d = draws[a] - draws[b]; lo, hi = interval(d)
        g = s.set_index(key).test_f1
        return dict(contrast=what, a=str(a), b=str(b), f1_difference=g[a] - g[b], ci_low=lo, ci_high=hi)
    top, out = max(grid["rates_hz"]), []
    for sn in grid["sensors"]:
        out += [contrast("rate vs full", (sn, r, "FP32"), (sn, top, "FP32")) for r in grid["rates_hz"] if r != top]
        out += [contrast("INT8 vs FP32", (sn, r, "INT8"), (sn, r, "FP32")) for r in grid["rates_hz"]]
    out += [contrast("ACC vs FUSION", ("ACC", r, "FP32"), ("FUSION", r, "FP32")) for r in grid["rates_hz"]]
    pd.DataFrame(out).to_csv(results / "contrasts.csv", index=False)
    print(f"validation F1 floor {floor:.4f}; selected:",
          "none meets every constraint" if best is None else s.loc[best, key].tolist())


if __name__ == "__main__":
    main(sys.argv[1:])

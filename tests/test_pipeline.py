"""Checks on synthetic signals. These verify the code, not any research finding."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))
from src import preprocessing as pp                                    # noqa: E402
from src.evaluation import bootstrap_f1, confusion, summary            # noqa: E402
from src.models import build_cnn, cnn_macs                             # noqa: E402
from src.pareto import pareto_mask                                     # noqa: E402
from src.signal_processing import antialias, common_segments, reduced_windows  # noqa: E402

CFG = yaml.safe_load((Path(__file__).parents[1] / "configs/experiments.yaml").read_text())


def test_antialias_removes_what_would_alias():
    t = np.arange(2000) / 20
    slow, fast = np.sin(2 * np.pi * 0.4 * t)[:, None], np.sin(2 * np.pi * 4.3 * t)[:, None]
    mid = slice(200, -200)
    assert fast[::10].std() > 0.5                       # naive decimation: strong false signal
    assert antialias(fast, 10)[mid].std() < 0.01        # filtered: gone
    assert np.abs(antialias(slow, 10) - slow)[mid].max() < 0.05


def test_windows_cover_same_moments_at_every_rate():
    seg = np.random.default_rng(0).normal(size=(1000, 6))
    n = {k: reduced_windows(seg, k, 100, 50).shape for k in (1, 2, 4, 10)}
    assert n == {1: (19, 100, 6), 2: (19, 50, 6), 4: (19, 25, 6), 10: (19, 10, 6)}


def test_alignment_recovers_shared_clock_and_splits_gaps():
    ta, tg = np.arange(0, 20, .05), np.arange(.013, 20, .0497)
    ta = ta[(ta < 8) | (ta > 10)]
    f = lambda t: np.stack([np.sin(t)] * 3, 1)
    segs = common_segments(ta, f(ta), tg, f(tg), 20, 0.25)
    assert len(segs) == 2
    assert all(np.abs(s[:, 0] - s[:, 3]).max() < 1e-3 for s in segs)


def test_split_is_by_participant():
    s = pp.split_subjects(np.repeat(np.arange(51), 9), CFG)
    assert [len(s[k]) for k in ("train", "val", "test")] == [35, 8, 8]
    assert len(set(np.concatenate(list(s.values())))) == 51


def test_normalisation_uses_training_participants_only():
    X = np.random.default_rng(0).normal(size=(30, 10, 6)).astype("float32"); g = np.repeat([0, 1, 2], 10)
    split = {"train": [0], "val": [1], "test": [2]}
    a = pp.partition(X, g, g, split, "ACC")["train"][0]
    X[20:] += 100
    assert np.array_equal(a, pp.partition(X, g, g, split, "ACC")["train"][0])


def test_metrics_match_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(1); y, p = rng.integers(0, 5, (2, 400))
    assert summary(confusion(y, p, 5))["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    cms = np.stack([[confusion(y[i::8], p[i::8], 5) for i in range(8)]] * 2)
    assert abs(np.median(bootstrap_f1(cms, 500, 0)) - f1_score(y, p, average="macro")) < 0.03


def test_pareto():
    assert pareto_mask(np.array([[1, 1], [2, 2], [2, 2], [3, 1]]), [.5, .9, .8, .5]).tolist() == [True, True, False, False]


def test_macs_match_layer_shapes():
    for T, C in [(100, 6), (25, 3), (10, 6)]:
        m = build_cnn(T, C, 5); total = 0
        for l in m.layers:
            if "conv1d" in l.name: total += l.output.shape[1] * int(np.prod(l.kernel.shape))
            if "dense" in l.name: total += int(np.prod(l.kernel.shape))
        assert total == cnn_macs(T, C, 5)


def test_weight_storage_matches_hand_count():
    """2368 kernel values + 69 biases for 3 channels; INT8 keeps biases in 32 bits."""
    from src.quantization import convert, weight_bytes
    rng = np.random.default_rng(0); m = build_cnn(50, 3, 5)
    m.set_weights([w + np.abs(rng.normal(0, .01, w.shape)) for w in m.get_weights()])
    cal = rng.normal(size=(20, 50, 3)).astype("float32")
    size = {p: weight_bytes(convert(m, p, cal)) for p in ("FP32", "FP16", "INT8")}
    assert size == {"FP32": 4 * 2437, "FP16": 2 * 2437, "INT8": 2368 + 4 * 69}


@pytest.fixture()
def fake_wisdm(tmp_path):
    """51 synthetic people in the WISDM text format, five separable motions."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data/wisdm-dataset/raw/watch"
    for s in ("accel", "gyro"): (root / s).mkdir(parents=True)
    for sid in range(1600, 1651):
        lines = {"accel": [], "gyro": []}
        for j, code in enumerate("ABCDE"):
            for s in lines:
                t = np.arange(600) * 0.05
                x = np.sin(2 * np.pi * [2, 3, 1.4, 0, 0][j] * t + rng.uniform(0, 6)) * [1, 3, 1, 0, 0][j]
                x = x + rng.normal(0, .3, 600) + (j == 4)
                ns = 10**15 + int(1e12) * j + (t * 1e9).astype(int)
                lines[s] += [f"{sid},{code},{a},{b:.5f},{b/2:.5f},{-b:.5f};" for a, b in zip(ns, x)]
        for s in lines: (root / s / f"data_{sid}_{s}_watch.txt").write_text("\n".join(lines[s]))
    return tmp_path


def test_end_to_end(fake_wisdm):
    from scripts import run_experiments as run
    c = yaml.safe_load(yaml.safe_dump(CFG))
    c["grid"] |= {"rates_hz": [20, 2], "seeds": [42]}
    c["training"] |= {"epochs": 3}; c["latency"] = {"warmup": 5, "runs": 20}
    (fake_wisdm / "c.yaml").write_text(yaml.safe_dump(c))
    kw = dict(cfg_path=fake_wisdm / "c.yaml", raw=fake_wisdm / "data", results=fake_wisdm / "r", models=fake_wisdm / "m")
    run.main(["baselines", "grid", "analyse"], **kw)
    s = pd.read_csv(fake_wisdm / "r/summary.csv"); m = pd.read_csv(fake_wisdm / "r/metrics.csv")
    assert len(m) == 18 and s.pareto.any() and (m.test_macro_f1 > 0.3).all()
    assert (m[m.precision == "INT8"].agreement_vs_fp32 > 0.8).all()
    run.main(["grid"], **kw)                             # resuming adds nothing
    assert len(pd.read_csv(fake_wisdm / "r/metrics.csv")) == 18
    from figures.gallery import main as draw
    kw.pop("models"); draw(**kw)
    assert len(list((fake_wisdm / "r/figures").glob("*.png"))) == 9


def test_uci_har_loader(tmp_path):
    rng = np.random.default_rng(0)
    for part, ids in (("train", range(1, 22)), ("test", range(22, 31))):
        d = tmp_path / part / "Inertial Signals"; d.mkdir(parents=True)
        g = np.repeat(list(ids), 6)
        for s in ("total_acc", "body_gyro"):
            for ax in "xyz":
                np.savetxt(d / f"{s}_{ax}_{part}.txt", rng.normal(size=(len(g), 128)))
        np.savetxt(tmp_path / part / f"y_{part}.txt", np.tile(range(1, 7), len(ids)), fmt="%d")
        np.savetxt(tmp_path / part / f"subject_{part}.txt", g, fmt="%d")
    for rate, n in ((50, 128), (25, 64), (10, 26), (5, 13), (2, 6)):
        X, y, g, split = pp.load_uci_har(tmp_path, rate, CFG)
        assert X.shape == (180, n, 6) and set(y) == set(range(6))
        assert [len(split[k]) for k in ("train", "val", "test")] == [17, 4, 9]
        assert not set(split["train"]) & set(split["val"])

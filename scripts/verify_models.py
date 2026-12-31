"""Reproduce holdout metrics and paired CIs using released models, without training."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.benchmark import LiteModel
from src.evaluation import bootstrap_f1, by_subject, interval, summary
from src.preprocessing import partition

ROOT = Path(__file__).resolve().parents[1]


def verify():
    results = ROOT / "results"
    cfg = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
    normalization = json.loads((ROOT / "models/normalization.json").read_text())
    draws = {}
    for phone in (False, True):
        split = json.loads((results / ("uci_split.json" if phone else "split.json")).read_text())
        assert len(set(sum(split.values(), []))) == sum(map(len, split.values()))
        df = pd.read_csv(results / ("uci_har.csv" if phone else "metrics.csv"))
        assert len(df) == (30 if phone else 108)
        key = "dataset" if phone else "sensor"
        for (label, rate), group in df.groupby([key, "rate_hz"]):
            with np.load(ROOT / f"data/{'u' if phone else 'w'}{rate}.npz") as data:
                x, y, ids = [data[k] for k in ("X", "y", "g")]
            parts = partition(x, y, ids, split, "FUSION" if phone else label)
            norm = normalization[f"{label}_{rate}"]
            raw = x[np.isin(ids, split["test"])]
            raw = raw[:, :, {"GYRO": slice(3, 6), "ACC": slice(0, 3)}.get(label, slice(None))]
            np.testing.assert_allclose((raw - np.float32(norm["mean"])) / np.float32(norm["sd"]),
                                       parts["test"][0], atol=1e-5)
            for precision, runs in group.groupby("precision"):
                matrices = []
                assert sorted(runs.seed.tolist()) == sorted(cfg["grid"]["seeds"])
                for row in runs.sort_values("seed").itertuples():
                    prefix = ROOT / ("models/uci_har" if phone else "models")
                    path = prefix / precision.lower() / f"{label}_{rate}_s{row.seed}.tflite"
                    model = LiteModel(path.read_bytes())
                    for part in ("val", "test"):
                        xx, yy, gg = parts[part]
                        people, cm = by_subject(yy, model.predict(xx).argmax(1), gg, 6 if phone else 5)
                        assert sorted(split[part]) == people.tolist()
                        for metric, score in summary(cm.sum(0)).items():
                            np.testing.assert_allclose(score, getattr(row, f"{part}_{metric}"),
                                                       atol=1e-10, err_msg=f"{path} {part}")
                    expected = (np.array(json.loads(row.test_confusion)) if hasattr(row, "test_confusion")
                                else np.array(json.loads(row.test_cms)).sum(0))
                    np.testing.assert_array_equal(expected, cm.sum(0))
                    matrices.append(cm)
                if not phone:
                    draws[label, rate, precision] = bootstrap_f1(np.stack(matrices), **cfg["bootstrap"])
        print(f"Verified {len(df)} exports against validation and test data.")
    table = pd.read_csv(results / "summary.csv")
    for row in table.itertuples():
        np.testing.assert_allclose(interval(draws[row.sensor, row.rate_hz, row.precision]),
                                   [row.ci_low, row.ci_high], atol=1e-10)
    sel = table[table.selected].iloc[0]
    key = (sel.sensor, sel.rate_hz, sel.precision)
    print("Paired 95% CI for selected minus reference F1:",
          interval(draws[key] - draws["FUSION", 20, "FP32"]))


if __name__ == "__main__":
    verify()

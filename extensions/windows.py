"""Retrain the 5 Hz networks for other window lengths under the same five folds."""

import copy
import json
import sys
import numpy as np
from src import preprocessing as pp
from src.benchmark import LiteModel
from src.evaluation import by_subject, confusion, summary
from src.models import cnn_macs
from src.quantization import calibration_set, convert
from src.train import train_cnn
from validation.evaluate import predict
from validation.protocol import CFG, ROOT, SENSORS, folds
from .perturb import segments
from .protocol import WINDOW_RATE, WINDOW_TASKS, WINDOWS, WORK


def prepare():
    segs = segments()
    for seconds in WINDOWS:
        cfg = copy.deepcopy(CFG)
        cfg["data"]["window_s"] = seconds
        x, y, g = pp.make_windows(segs, 20 // WINDOW_RATE, cfg)
        np.savez(WORK / f"win{seconds}.npz", X=x, y=y, g=g)
        print(seconds, x.shape, len(np.unique(g)), np.bincount(y), flush=True)


def train(task):
    fold, seconds, sensor, seed = task
    dest = WORK / f"win_f{fold}_{seconds}s_{sensor}_{seed}.json"
    if dest.exists():
        return
    with np.load(ROOT / "data/w20.npz") as d:
        split = list(folds(d["g"]))[fold - 1]  # identical people to the main study
    with np.load(WORK / f"win{seconds}.npz") as d:
        x, y, g = d["X"][:, :, SENSORS[sensor]], d["y"], d["g"]
    part = {k: np.isin(g, ids) for k, ids in split.items()}
    mu, sd = x[part["train"]].mean((0, 1)), x[part["train"]].std((0, 1))
    data = {k: ((x[i] - mu) / sd, y[i], g[i]) for k, i in part.items()}
    # The test partition is removed before the training call.
    net, epochs = train_cnn({k: data[k] for k in ("train", "val")}, 5, seed, CFG)
    cal = calibration_set(*data["train"][:2], CFG["quantization"]["calibration_windows"], seed)
    rows = []
    for precision in ("FP32", "INT8"):
        blob = convert(net, precision, cal)
        m = LiteModel(blob)
        v = summary(confusion(data["val"][1], predict(m, data["val"][0]), 5))
        tx, ty, tg = data["test"]
        ids, cms = by_subject(ty, predict(m, tx), tg, 5)
        rows.append(
            dict(
                fold=fold, window_s=seconds, sensor=sensor, seed=seed,
                precision=precision, epochs=epochs, macs=cnn_macs(*x.shape[1:], 5),
                size_bytes=len(blob), val_f1=v["macro_f1"],
                people=len(ids), test_n=len(ty), cms=cms.tolist(),
            )
        )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(dest)
    print(task, epochs, flush=True)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "prepare":
        prepare()
    else:
        start, stop, step = map(int, sys.argv[1:])
        for t in WINDOW_TASKS[start:stop:step]:
            train(t)

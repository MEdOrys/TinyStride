"""Train and calibrate on development data. The test partitions are never scored here."""

import json
import sys
import time
import hashlib
from .protocol import CFG, WORK, TASKS, GRID, folder, load
from src.models import cnn_macs
from src.train import train_cnn
from src.benchmark import LiteModel
from src.quantization import calibration_set, convert
from src.evaluation import confusion, summary


def train(task):
    fold, rate, sensor, seed = task
    dest = folder(*task)
    if (dest / "validation.json").exists():
        return
    start = time.time()
    dest.mkdir(exist_ok=True, parents=True)
    raw, mu, sd = load(fold, rate, sensor)
    parts = {k: ((x - mu) / sd, y, g) for k, (x, y, g) in raw.items() if k != "test"}
    del raw
    x, y, _ = parts["train"]
    v, t, _ = parts["val"]
    net, epochs = train_cnn(parts, 5, seed, CFG)
    cal = calibration_set(x, y, CFG["quantization"]["calibration_windows"], seed)
    rows = []
    for prec in GRID["precisions"]:
        blob = convert(net, prec, cal)
        (dest / f"{prec}.tflite").write_bytes(blob)
        model = LiteModel(blob)
        scores = summary(confusion(t, model.predict(v).argmax(1), 5))
        rows.append(
            dict(
                fold=fold,
                sensor=sensor,
                rate_hz=rate,
                precision=prec,
                seed=seed,
                window_s=5,
                epochs=epochs,
                macs=cnn_macs(*x.shape[1:], 5),
                size_bytes=len(blob),
                val_f1=scores["macro_f1"],
                train_n=len(y),
                val_n=len(t),
                digest=hashlib.sha256(blob).hexdigest(),
            )
        )
    tmp = dest / "pending"
    tmp.write_text(json.dumps(rows))
    tmp.replace(dest / "validation.json")
    print(task, epochs, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    start, stop, step = map(int, sys.argv[1:])
    for task in TASKS[start:stop:step]:
        train(task)

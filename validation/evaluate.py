"""Lock each fold's design on validation scores, then open the held-out partition."""

import json
import hashlib
import numpy as np
import pandas as pd
from src.benchmark import LiteModel
from src.evaluation import by_subject, summary
from src.pareto import choose
from .protocol import CFG, TASKS, WORK, load, folder

KEY = ["sensor", "rate_hz", "precision"]


def gather(fold):
    tasks = [t for t in TASKS if t[0] == fold]
    rows = []
    for task in tasks:
        rows.extend(json.loads((folder(*task) / "validation.json").read_text()))
    df = pd.DataFrame(rows)
    assert len(df) == 108
    assert not df.duplicated(KEY + ["seed", "window_s"]).any()
    return df


def select(df):
    assert not any(c.startswith("test") for c in df)
    group = df.groupby(KEY, as_index=False).agg(
        val_f1=("val_f1", "mean"),
        macs=("macs", "max"),
        size_bytes=("size_bytes", "max"),
    )
    eligible, floor, idx = choose(group, CFG["constraints"])
    return dict(
        fold=int(df.fold.iloc[0]),
        floor=floor,
        eligible=int(sum(eligible)),
        **(group.loc[idx].to_dict() if idx is not None else {"sensor": "NONE"}),
    )


def predict(m, x):
    """Prepare the complete array once and invoke LiteRT with batch size one."""
    if m.i["dtype"] == np.int8:
        scale, z = m.i["quantization"]
        x = np.clip(np.round(x / scale + z), -128, 127).astype(np.int8)
    x = np.ascontiguousarray(x)
    it = m.it
    set_x, invoke, get_y = it.set_tensor, it.invoke, it.get_tensor
    a, b = m.i["index"], m.o["index"]
    preds = np.empty((len(x), 5), dtype=m.o["dtype"])
    for i in range(len(x)):
        set_x(a, x[i : i + 1])
        invoke()
        preds[i] = get_y(b)[0]
    return preds.argmax(1)


def model(row):
    directory = folder(row.fold, row.rate_hz, row.sensor, row.seed)
    blob = (directory / f"{row.precision}.tflite").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == row.digest
    return LiteModel(blob)


def clean(fold):
    prefix = WORK / f"core{fold}"
    df = gather(fold)
    decision = select(df)
    (WORK / f"lock{fold}.json").write_text(json.dumps(decision))
    rows = []
    for (sensor, rate, seconds), runs in df.groupby(["sensor", "rate_hz", "window_s"]):
        assert seconds == 5
        raw, mu, sd = load(fold, rate, sensor)
        x, y, g = raw["test"]
        norm = (x - mu) / sd
        for r in runs.itertuples(index=False):
            m = model(r)
            pred = predict(m, norm)
            assert np.array_equal(pred[:8], m.predict(norm[:8]).argmax(1))
            _, cms = by_subject(y, pred, g, 5)
            scores = summary(cms.sum(0))
            rows.append(
                dict(
                    **r._asdict(),
                    test_n=len(y),
                    test_f1=scores["macro_f1"],
                    accuracy=scores["accuracy"],
                    cms=json.dumps(cms.tolist()),
                )
            )
    pd.DataFrame(rows).to_csv(prefix.with_suffix(".tmp"), index=False)
    prefix.with_suffix(".tmp").replace(prefix.with_suffix(".csv"))
    print("Clean fold", fold, decision, flush=True)


if __name__ == "__main__":
    for fold in range(1, 6):
        clean(fold)

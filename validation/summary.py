"""Pool out-of-fold predictions, pairing designs by participant and seed."""

import json
from functools import lru_cache
import numpy as np
import pandas as pd
from .protocol import WORK, OUT, CFG
from .evaluate import KEY, select, gather
from src.evaluation import per_class, interval

REFERENCE = ("FUSION", 20, "FP32")
BOTH = ("FUSION", 5, "INT8")
BOOT = CFG["bootstrap"]["resamples"]


def write(name, rows):
    df = pd.DataFrame(rows)
    assert not df.empty and not df.isna().any().any(), name
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.9g")
    return df


def pooled(cm):
    """Last two dimensions are true and predicted class. Leading dimension is training seed."""
    return per_class(cm.sum(1))[2].mean(-1)


def individual(cm):
    # Exclude a class only if the wearer supplied no examples of that activity.
    keep = cm.sum(-1) > 0
    return ((per_class(cm)[2] * keep).sum(-1) / keep.sum(-1)).mean(0)


@lru_cache(None)
def weights(n):
    ids = np.random.default_rng(CFG["bootstrap"]["seed"]).integers(0, n, (BOOT, n))
    return np.stack([np.bincount(row, minlength=n) for row in ids]).astype(float)


def bootstrap(cm):
    k, n = cm.shape[:2]
    pooled_counts = (weights(n) @ cm.transpose(1, 0, 2, 3).reshape(n, -1)).reshape(
        BOOT, k, 5, 5
    )
    # F1 only, for speed.
    den = pooled_counts.sum(-1) + pooled_counts.sum(-2)
    return (
        2 * np.diagonal(pooled_counts, axis1=-2, axis2=-1) / np.maximum(den, 1)
    ).mean((1, 2))


def estimate(cm):
    f = pooled(cm)
    draws = bootstrap(cm)
    low, high = interval(draws)
    total = cm.sum(1)
    return (
        dict(
            oof_f1=f.mean(),
            ci_low=low,
            ci_high=high,
            accuracy=(np.trace(total, axis1=1, axis2=2) / total.sum((1, 2))).mean(),
        ),
        draws,
    )


def contrast(a, b):
    lo, hi = interval(a[1] - b[1])
    return dict(delta=a[0] - b[0], ci_low=lo, ci_high=hi)


def matrix(df):
    d = df.sort_values(["seed", "fold"])
    assert len(d) == 15 and not d.duplicated(["seed", "fold"]).any()
    cm = np.stack(
        [
            np.concatenate([np.asarray(json.loads(x)) for x in grp.cms])
            for _, grp in d.groupby("seed")
        ]
    )
    assert cm.shape == (3, 51, 5, 5)
    assert (cm.sum((2, 3)) > 0).all()
    return cm


def select_rows(d, key):
    return d[(d.sensor == key[0]) & (d.rate_hz == key[1]) & (d.precision == key[2])]


def clean_tables():
    core = pd.concat(
        [pd.read_csv(WORK / f"core{i}.csv") for i in range(1, 6)], ignore_index=True
    )
    assert len(core) == 540
    assert core.digest.nunique() == 540
    assert not core.duplicated(KEY + ["seed", "fold"]).any()
    assert (core.train_n + core.val_n + core.test_n == 17329).all()
    write("core_runs", core.drop(columns=["cms"]))
    chosen = []
    locks = []
    for i in range(1, 6):
        lock = json.loads((WORK / f"lock{i}.json").read_text())
        assert lock == select(gather(i))
        d = core[core.fold == i]
        ref = select_rows(d, REFERENCE)
        b = select_rows(d, BOTH)
        row = dict(
            fold=i,
            train_n=int(ref.train_n.iloc[0]),
            val_n=int(ref.val_n.iloc[0]),
            test_n=int(ref.test_n.iloc[0]),
            test_people=len(json.loads(ref.cms.iloc[0])),
            eligible=lock["eligible"],
            floor=lock["floor"],
            reference_f1=ref.test_f1.mean(),
            fusion5_f1=b.test_f1.mean(),
            reference_val=ref.val_f1.mean(),
            fusion5_val=b.val_f1.mean(),
        )
        if lock["eligible"]:
            sel = select_rows(d, [lock[k] for k in KEY])
            assert len(sel) == 3
            chosen.append(sel)
            row.update(
                design=f"{lock['sensor']} {lock['rate_hz']} Hz {lock['precision']}",
                macs=lock["macs"],
                size_bytes=lock["size_bytes"],
                val_f1=lock["val_f1"],
                test_f1=sel.test_f1.mean(),
                gap=lock["val_f1"] - sel.test_f1.mean(),
            )
        else:
            row.update(
                design="None", macs="", size_bytes="", val_f1="", test_f1="", gap=""
            )
        locks.append(row)
    write("folds", locks)
    mats = {key: matrix(d) for key, d in core.groupby(KEY)}
    for v in mats.values():
        assert np.array_equal(v.sum(-1), mats[REFERENCE].sum(-1))
    rows = []
    for key, cm in mats.items():
        stats, _ = estimate(cm)
        d = select_rows(core, key)
        by_fold = d.groupby("fold")[["val_f1", "test_f1"]].mean()
        gaps = by_fold.val_f1 - by_fold.test_f1
        rows.append(
            dict(zip(KEY, key))
            | stats
            | dict(
                macs=d.macs.max(),
                bytes_max=d.size_bytes.max(),
                mean_validation_f1=by_fold.val_f1.mean(),
                mean_gap=gaps.mean(),
                sd_gap=gaps.std(),
                mean_fold_f1=d.groupby("fold").test_f1.mean().mean(),
                sd_fold_f1=d.groupby("fold").test_f1.mean().std(),
                seed_sd=pooled(cm).std(ddof=1),
            )
        )
    assert len(rows) == 36
    write("designs", rows)
    main = {"Reference": mats[REFERENCE], "FUSION 5 Hz INT8": mats[BOTH]}
    if len(chosen) == 5:
        main["Selected by fold"] = matrix(pd.concat(chosen))
    dist = []
    hist = []
    for name, cm in main.items():
        scores = individual(cm)
        p10, q1, median, q3, p90 = np.quantile(scores, [0.1, 0.25, 0.5, 0.75, 0.9])
        dist.append(
            dict(
                design=name,
                people=len(scores),
                mean=scores.mean(),
                sd=scores.std(ddof=1),
                p10=p10,
                q1=q1,
                median=median,
                q3=q3,
                p90=p90,
                **estimate(cm)[0],
            )
        )
        bins = np.linspace(0, 1, 21)
        for lo, hi, n in zip(bins, bins[1:], np.histogram(scores, bins)[0]):
            hist.append(dict(design=name, low=lo, high=hi, people=n))
    write("participants", dist)
    write("histogram", hist)
    comparisons = []

    def compare(name, a, b):
        x, y = individual(a), individual(b)
        comparisons.append(
            dict(
                comparison=name,
                **contrast(
                    (pooled(a).mean(), bootstrap(a)), (pooled(b).mean(), bootstrap(b))
                ),
                better_people=int((x > y + 1e-12).sum()),
                worse_people=int((x < y - 1e-12).sum()),
                tied_people=int((abs(x - y) <= 1e-12).sum()),
                median_individual_delta=np.median(x - y),
            )
        )

    compare("Fixed 5 Hz INT8 fusion minus reference", mats[BOTH], mats[REFERENCE])
    if len(chosen) == 5:
        compare("Selected minus reference", main["Selected by fold"], mats[REFERENCE])
    write("paired", comparisons)
    classes = []
    for name, cm in main.items():
        for label, score in zip(
            CFG["data"]["activities"].values(), per_class(cm.sum(1))[2].mean(0)
        ):
            classes.append(dict(design=name, activity=label, f1=score))
    write("activities", classes)
    names = list(CFG["data"]["activities"].values())
    write(
        "confusion",
        [
            dict(design=name, true=t, predicted=p, windows=int(cm.sum((0, 1))[i, j]))
            for name, cm in main.items()
            for i, t in enumerate(names)
            for j, p in enumerate(names)
        ],
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    clean_tables()

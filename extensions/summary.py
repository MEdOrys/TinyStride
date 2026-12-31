"""Gyroscope, robustness and window-length summaries, paired by participant."""

import json
from functools import lru_cache
import numpy as np
import pandas as pd
from src.evaluation import interval, per_class
from src.models import cnn_macs
from validation.protocol import CFG, WORK as CV
from validation.summary import bootstrap, individual, matrix, pooled, select_rows, weights
from .protocol import CONDITIONS, DESIGNS, OUT, WINDOWS, WORK

KEY = ["sensor", "rate_hz", "precision"]
MARGIN = CFG["constraints"]["max_f1_drop"]
ACTIVITIES = list(CFG["data"]["activities"].values())


def write(name, rows):
    df = pd.DataFrame(rows)
    assert len(df) and not df.isna().any().any(), name
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.9g")
    return df


def ci(draws):
    low, high = interval(draws)
    return dict(ci_low=low, ci_high=high)


def class_draws(cm):
    k, n = cm.shape[:2]
    c = (weights(n) @ cm.transpose(1, 0, 2, 3).reshape(n, -1)).reshape(-1, k, 5, 5)
    return per_class(c)[2].mean(1)


def gyroscope():
    """Both sensors minus accelerometer alone at every matched rate and format."""
    core = pd.concat([pd.read_csv(CV / f"core{i}.csv") for i in range(1, 6)])
    rows, classes, by_fold = [], [], []
    for rate in (2, 5, 10, 20):
        for precision in ("FP32", "FP16", "INT8"):
            a, f = (select_rows(core, (s, rate, precision)) for s in ("ACC", "FUSION"))
            ma, mf = matrix(a), matrix(f)
            d = individual(mf) - individual(ma)
            fold = (
                f.groupby("fold").test_f1.mean() - a.groupby("fold").test_f1.mean()
            )
            rows.append(
                dict(
                    rate_hz=rate, precision=precision,
                    acc_f1=pooled(ma).mean(), fusion_f1=pooled(mf).mean(),
                    delta=pooled(mf).mean() - pooled(ma).mean(),
                    **ci(bootstrap(mf) - bootstrap(ma)),
                    folds_better=int((fold > 0).sum()),
                    people_better=int((d > 1e-12).sum()),
                    people_worse=int((d < -1e-12).sum()),
                    median_individual_delta=np.median(d),
                    acc_macs=a.macs.max(), fusion_macs=f.macs.max(),
                    acc_bytes=a.size_bytes.max(), fusion_bytes=f.size_bytes.max(),
                )
            )
            if precision == "INT8":
                point = per_class(mf.sum(1))[2].mean(0) - per_class(ma.sum(1))[2].mean(0)
                draws = class_draws(mf) - class_draws(ma)
                for i, name in enumerate(ACTIVITIES):
                    classes.append(
                        dict(rate_hz=rate, activity=name, delta=point[i], **ci(draws[:, i]))
                    )
                for k, v in fold.items():
                    by_fold.append(dict(rate_hz=rate, fold=k, delta=v))
    write("gyroscope", rows)
    # Added after the matched comparisons: cheapest frequent selection against other INT8 designs.
    get = lambda s, r: select_rows(core, (s, r, "INT8"))
    low = get("ACC", 5)
    ml = matrix(low)
    trade = []
    for sensor in ("ACC", "FUSION"):
        for rate in (2, 5, 10, 20):
            g = get(sensor, rate)
            m = matrix(g)
            trade.append(
                dict(sensor=sensor, rate_hz=rate, precision="INT8", f1=pooled(m).mean(),
                     delta_vs_acc5=pooled(m).mean() - pooled(ml).mean(),
                     **ci(bootstrap(m) - bootstrap(ml)),
                     macs=g.macs.max(), mac_ratio=g.macs.max() / low.macs.max())
            )
    write("gyroscope_tradeoff", trade)
    write("gyroscope_activities", classes)
    write("gyroscope_folds", by_fold)


def average(parts):
    """Mean over rotation axes of a statistic and of its paired bootstrap draws."""
    return np.mean([pooled(m).mean() for m in parts]), np.mean([bootstrap(m) for m in parts], 0)


def stress():
    d = pd.concat(
        [pd.read_csv(WORK / f"stress_{k}_{v}_{a}.csv") for k, v, a in CONDITIONS]
    )
    d["axis"] = d.axis.fillna("")
    assert len(d) == len(CONDITIONS) * len(DESIGNS) * 15
    core = pd.concat([pd.read_csv(CV / f"core{i}.csv") for i in range(1, 6)])
    mats = {
        (k, v, a, *key): matrix(g)
        for (k, v, a, *key), g in d.groupby(["kind", "level", "axis"] + KEY)
    }
    for design in DESIGNS:  # the unperturbed path must reproduce the published study
        assert np.array_equal(mats[("clean", 0.0, "", *design)], matrix(select_rows(core, design)))

    @lru_cache(None)
    def value(kind, level, axis, design):
        axes = [axis] if axis != "mean" else list("xyz")
        return average([mats[(kind, level, a, *design)] for a in axes])

    @lru_cache(None)
    def change(kind, level, axis, design):
        a, c = value(kind, level, axis, design), value("clean", 0.0, "", design)
        return a[0] - c[0], a[1] - c[1]

    rows, contrasts = [], []
    grid = [(k, v, a) for k, v, a in CONDITIONS if k != "clean"]
    grid += [("rotation", v, "mean") for v in sorted({v for k, v, _ in grid if k == "rotation"})]
    for cond in grid:
        for design in DESIGNS:
            f, draws = value(*cond, design)
            delta, moved = change(*cond, design)
            c = ci(moved)
            rows.append(
                dict(kind=cond[0], level=cond[1], axis=cond[2] or "all")
                | dict(zip(KEY, design))
                | dict(clean_f1=value("clean", 0.0, "", design)[0], f1=f, **ci(draws))
                | dict(change=delta, change_low=c["ci_low"], change_high=c["ci_high"])
            )
        if cond[2] in ("x", "y", "z"):
            continue
        # Negative means the first design loses more than the second.
        for name, first, second in (
            [(f"rate|{s}|{p}", (s, 5, p), (s, 20, p)) for s in ("ACC", "FUSION") for p in ("FP32", "INT8")]
            + [(f"format|{s}|{r}", (s, r, "INT8"), (s, r, "FP32")) for s in ("ACC", "FUSION") for r in (5, 20)]
            + [(f"sensor|{r}|{p}", ("FUSION", r, p), ("ACC", r, p)) for r in (5, 20) for p in ("FP32", "INT8")]
        ):
            question, one, two = name.split("|")
            a, b = change(*cond, first), change(*cond, second)
            contrasts.append(
                dict(question=question, group=f"{one} {two}", kind=cond[0], level=cond[1],
                     first=" ".join(map(str, first)), second=" ".join(map(str, second)),
                     extra_change=a[0] - b[0], **ci(a[1] - b[1]))
            )
    write("robustness", rows)
    write("robustness_contrasts", contrasts)


def windows():
    d = pd.DataFrame(
        [r for p in sorted(WORK.glob("win_*.json")) for r in json.loads(p.read_text())]
    )
    assert len(d) == 240 and not d.duplicated(["fold", "window_s", "sensor", "seed", "precision"]).any()
    assert (d.groupby(["window_s", "sensor", "seed", "precision"]).people.sum() == 51).all()
    d["cms"] = d.cms.map(json.dumps)
    core = pd.concat([pd.read_csv(CV / f"core{i}.csv") for i in range(1, 6)])
    five = core[(core.rate_hz == 5) & core.sensor.isin(["ACC", "FUSION"]) & core.precision.isin(["FP32", "INT8"])]
    d = pd.concat([d, five], ignore_index=True)
    rows, runs = [], []
    for sensor in ("ACC", "FUSION"):
        for precision in ("FP32", "INT8"):
            sub = d[(d.sensor == sensor) & (d.precision == precision)]
            base = matrix(sub[sub.window_s == 5])
            for seconds in sorted([5] + WINDOWS):
                g = sub[sub.window_s == seconds]
                cm = matrix(g)
                delta = bootstrap(cm) - bootstrap(base)
                c = ci(delta)
                macs = cnn_macs(seconds * 5, 3 if sensor == "ACC" else 6, 5)
                assert g.macs.max() == macs
                rows.append(
                    dict(sensor=sensor, precision=precision, window_s=seconds,
                         windows=int(cm[0].sum()), f1=pooled(cm).mean(), **ci(bootstrap(cm)),
                         change=pooled(cm).mean() - pooled(base).mean(),
                         change_low=c["ci_low"], change_high=c["ci_high"],
                         macs=macs, macs_per_second=macs / (seconds / 2),
                         size_bytes=int(g.size_bytes.max()))
                )
    write("windows", rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    gyroscope()
    stress()
    windows()

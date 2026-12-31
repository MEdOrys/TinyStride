"""Stress-test the held-out five-fold models on perturbed recordings."""

import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from src import preprocessing as pp
from src.benchmark import LiteModel
from src.evaluation import by_subject
from validation.evaluate import predict
from validation.protocol import CFG, ROOT, SEEDS, SENSORS, folder, folds, load
from .protocol import AXES, CONDITIONS, DESIGNS, WORK


def segments():
    root = next(p for p in (ROOT / "data/raw").rglob("raw") if (p / "watch").is_dir())
    return pp.load_wisdm(root, CFG)[0]


def rotation(axis, degrees):
    a = np.deg2rad(degrees)
    i, j = [k for k in range(3) if k != AXES.index(axis)]
    r = np.eye(3)
    r[i, i] = r[j, j] = np.cos(a)
    r[i, j], r[j, i] = -np.sin(a), np.sin(a)
    return r


def perturb(segs, kind, level, axis, scale, seed):
    """Return perturbed copies. Draws depend on seed only, so designs stay paired."""
    if kind == "clean":
        return segs
    rng = np.random.default_rng([seed, 9001])
    people = sorted({s for s, _, _ in segs})
    sign = {p: rng.choice([-1.0, 1.0], 6) for p in people}
    out = []
    for person, label, x in segs:
        n = np.arange(len(x), dtype=float)
        if kind == "noise":
            x = x + rng.normal(size=x.shape) * scale * level
        elif kind == "bias":
            x = x + sign[person] * scale * level
        elif kind == "rotation":
            r = rotation(axis, level * sign[person][0])
            x = np.hstack([x[:, :3] @ r.T, x[:, 3:] @ r.T])
        elif kind == "missing":
            # One packet carries both sensors. The end samples are kept as anchors.
            keep = rng.random(len(x)) >= level
            keep[[0, -1]] = True
            x = np.stack([np.interp(n, n[keep], c[keep]) for c in x.T], 1)
        elif kind == "jitter":
            t = n + rng.uniform(-level, level, len(x))
            x = np.stack([np.interp(t, n, c) for c in x.T], 1)
        out.append((person, label, x))
    return out


@lru_cache(None)
def stats(fold, rate, sensor):
    _, mu, sd = load(fold, rate, sensor)
    return mu, sd


@lru_cache(None)
def model(fold, rate, sensor, seed, precision):
    return LiteModel((folder(fold, rate, sensor, seed) / f"{precision}.tflite").read_bytes())


def run(worker, workers):
    segs = segments()
    with np.load(ROOT / "data/w20.npz") as d:
        base_g, base_y, scale = d["g"], d["y"], d["X"].std((0, 1)).astype(float)
    split = [s["test"] for s in folds(base_g)]
    for kind, level, axis in CONDITIONS[worker::workers]:
        dest = WORK / f"stress_{kind}_{level}_{axis}.csv"
        if dest.exists():
            continue
        rows = []
        for seed in SEEDS:
            moved = perturb(segs, kind, level, axis, scale, seed)
            for rate in sorted({r for _, r, _ in DESIGNS}):
                x, y, g = pp.make_windows(moved, 20 // rate, CFG)
                assert np.array_equal(g, base_g) and np.array_equal(y, base_y)
                for sensor, r, precision in DESIGNS:
                    if r != rate:
                        continue
                    for fold, ids in enumerate(split, 1):
                        i = np.isin(g, ids)
                        mu, sd = stats(fold, rate, sensor)
                        z = (x[i][:, :, SENSORS[sensor]] - mu) / sd
                        p = predict(model(fold, rate, sensor, seed, precision), z)
                        _, cms = by_subject(y[i], p, g[i], 5)
                        rows.append(
                            dict(
                                kind=kind, level=level, axis=axis, sensor=sensor,
                                rate_hz=rate, precision=precision, seed=seed,
                                fold=fold, cms=json.dumps(cms.tolist()),
                            )
                        )
        tmp = Path(f"{dest}.tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(dest)
        print(kind, level, axis, flush=True)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    run(int(sys.argv[1]), int(sys.argv[2]))

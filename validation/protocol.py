"""Participant-disjoint outer folds with a fixed inner validation group."""

from pathlib import Path
from itertools import product
import numpy as np
import yaml
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/cv"
OUT = ROOT / "results/validation"
CFG = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
GRID = CFG["grid"]
SEEDS = GRID["seeds"]
SENSORS = {"ACC": slice(0, 3), "GYRO": slice(3, 6), "FUSION": slice(None)}
TASKS = list(product(range(1, 6), GRID["rates_hz"], GRID["sensors"], SEEDS))


def folds(g):
    seen = []
    for i, (dev, test) in enumerate(GroupKFold(5).split(g, groups=g), 1):
        ids = np.random.default_rng(2027 + i).permutation(np.unique(g[dev]))
        split = dict(train=ids[8:], val=ids[:8], test=np.unique(g[test]))
        assert sum(map(len, split.values())) == len(np.unique(g)) == 51
        assert len(np.unique(np.concatenate(list(split.values())))) == 51
        seen.extend(split["test"])
        yield split
    assert sorted(seen) == sorted(np.unique(g))


def load(fold, rate, sensor):
    file = ROOT / f"data/w{rate}.npz"
    with np.load(file) as d:
        x, y, g = d["X"], d["y"], d["g"]
    with np.load(ROOT / "data/w20.npz") as orig:
        base_g = orig["g"]
    assert np.array_equal(base_g, g)
    x = x[:, :, SENSORS[sensor]]
    split = list(folds(base_g))[fold - 1]
    parts = {}
    for key, ids in split.items():
        idx = np.isin(g, ids)
        assert set(g[idx]) == set(ids) and len(np.unique(y[idx])) == 5
        parts[key] = (x[idx], y[idx], g[idx])
    tr = parts["train"][0]
    mean, sd = tr.mean((0, 1)), tr.std((0, 1))
    assert np.all(sd > 0)
    return parts, mean, sd


def folder(fold, rate, sensor, seed):
    return WORK / f"f{fold}_{sensor}_{rate}_{seed}_w0"

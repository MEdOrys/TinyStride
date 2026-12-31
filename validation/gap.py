"""Ask whether the original 11.96-point validation-test gap reflects who was in each group.

Post hoc and descriptive. Every person is scored by the fold models that never saw them.
"""

import json
import numpy as np
import pandas as pd
from .protocol import OUT, ROOT, WORK, folds
from .summary import BOTH, REFERENCE, matrix, pooled, select_rows, write

DRAWS = 10_000
SIZE = 8


def score(cm, people):
    return pooled(cm[:, people]).mean()


def random_gaps(cm, draws=DRAWS, seed=0):
    """Score difference between two disjoint random groups of eight people."""
    rng = np.random.default_rng(seed)
    order = (rng.permutation(cm.shape[1])[: 2 * SIZE] for _ in range(draws))
    return np.array([score(cm, p[:SIZE]) - score(cm, p[SIZE:]) for p in order])


def main():
    core = pd.concat([pd.read_csv(WORK / f"core{i}.csv") for i in range(1, 6)])
    with np.load(ROOT / "data/w20.npz") as d:
        people = np.concatenate([s["test"] for s in folds(d["g"])])
    split = json.loads((ROOT / "results/split.json").read_text())
    published = pd.read_csv(ROOT / "results/summary.csv")
    rows = []
    for name, key in (("Reference", REFERENCE), ("FUSION 5 Hz INT8", BOTH)):
        cm = matrix(select_rows(core, key))
        one = select_rows(published, key).iloc[0]
        original = one.val_f1 - one.test_f1
        val, test = (score(cm, np.isin(people, split[k])) for k in ("val", "test"))
        gaps = random_gaps(cm)
        low, high = np.quantile(gaps, [0.025, 0.975])
        rows.append(
            dict(
                design=name,
                original_val=one.val_f1,
                original_test=one.test_f1,
                original_gap=original,
                oof_val_group=val,
                oof_test_group=test,
                oof_gap=val - test,
                random_sd=gaps.std(ddof=1),
                random_low=low,
                random_high=high,
                random_share_as_large=(np.abs(gaps) >= abs(original)).mean(),
                draws=DRAWS,
            )
        )
    write("gap", rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    main()

"""Pareto front and constrained choice, both decided on VALIDATION F1."""
import numpy as np


def pareto_mask(cost, gain):
    """cost: (n, c) lower is better; gain: (n,) higher is better."""
    M = np.column_stack([cost, -np.asarray(gain)])
    return np.array([not np.any(np.all(M <= m, 1) & np.any(M < m, 1)) for m in M])


def choose(df, limits):
    """Cheapest configuration meeting every constraint, or None.

    df: one row per sensor x rate x precision with val_f1, size_bytes, macs.
    """
    base = df[(df.sensor == "FUSION") & (df.rate_hz == df.rate_hz.max()) & (df.precision == "FP32")]
    floor = float(base.val_f1.iloc[0]) - limits["max_f1_drop"]
    ok = ((df.size_bytes <= limits["max_size_kb"] * 1024) & (df.macs <= limits["max_macs"])
          & (df.val_f1 >= floor))
    best = df[ok].sort_values(["macs", "size_bytes", "val_f1"], ascending=[True, True, False])
    return ok.to_numpy(), floor, (best.index[0] if len(best) else None)

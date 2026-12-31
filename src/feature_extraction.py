"""Per-channel summary statistics for the classical baselines."""
import numpy as np

NAMES = ["mean", "std", "max", "min", "rms", "energy"]


def features(X):
    """(N, T, C) -> (N, 6*C). Energy is the sum of squares, i.e. T * rms^2."""
    sq = (X.astype("float64") ** 2)
    f = [X.mean(1), X.std(1), X.max(1), X.min(1), np.sqrt(sq.mean(1)), sq.sum(1)]
    return np.concatenate(f, 1)

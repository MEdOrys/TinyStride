"""Conditions fixed before any extension result was computed. Nothing here is tuned."""

from itertools import product
from validation.protocol import ROOT, SEEDS

WORK = ROOT / "runs/ext"
OUT = ROOT / "results/extensions"

# Trained five-fold models that are stress-tested without retraining.
DESIGNS = list(product(["ACC", "FUSION"], [5, 20], ["FP32", "INT8"]))

# Levels act on the aligned 20 Hz signal, before filtering and decimation.
LEVELS = {
    "noise": [0.05, 0.10, 0.20, 0.50],  # SD, as a fraction of each channel's SD
    "rotation": [15, 30, 45, 90],  # degrees about one device axis
    "missing": [0.01, 0.05, 0.10, 0.20],  # share of samples dropped, then interpolated
    "bias": [0.05, 0.10, 0.20, 0.50],  # constant offset, fraction of channel SD
    "jitter": [0.10, 0.20, 0.30, 0.40],  # uniform timing error, fraction of 50 ms
}
AXES = "xyz"
CONDITIONS = [("clean", 0.0, "")] + [
    (kind, level, axis)
    for kind, levels in LEVELS.items()
    for level in levels
    for axis in (AXES if kind == "rotation" else [""])
]

# Window length changes the input shape, so these networks are trained from scratch.
# Five-second models come from the five-fold study.
WINDOWS = [1, 2, 3, 10]
WINDOW_RATE = 5
WINDOW_TASKS = list(product(range(1, 6), WINDOWS, ["ACC", "FUSION"], SEEDS))

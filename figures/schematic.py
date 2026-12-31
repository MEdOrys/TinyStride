"""Study design drawn as one strip. Traces are schematic, not recorded data."""

import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from .style import GREY, INDIGO, INK, ORANGE, TEAL


def wave(t, k=0):
    return 0.6 * np.sin(2 * np.pi * (0.9 * t + 0.13 * k)) + 0.3 * np.sin(2 * np.pi * (1.8 * t + 0.31 * k))


def strip(ax, base=7.5, folds=False):
    """Five numbered stages on a 100 x 30 canvas."""
    line = base / 7.5
    ax.set(xlim=(-0.4, 100), ylim=(0, 30))
    ax.axis("off")
    small = base - 0.5
    stages = [
        (0, "Wrist signals", "51 people, 5 activities"),
        (20.5, "Four sampling rates", "Same 5 s windows, 50% overlap"),
        (42.5, "One small network", "1D CNN, 3 training seeds"),
        (63.5, "Three formats", "Weights and file size"),
        (81, "Held-out people" if folds else "Validation decides",
         "Each person tested once" if folds else "Test people stay unseen"),
    ]
    for i, (x, title, detail) in enumerate(stages):
        ax.text(x, 27.6, str(i + 1), color=TEAL, weight="bold", fontsize=base + 1)
        ax.text(x + 2, 27.6, title, weight="bold", fontsize=base)
        ax.text(x, 24.2, detail, fontsize=small, color="#4a6170")
    for x in (18.2, 40.4, 61.6, 78.7):
        ax.add_patch(FancyArrowPatch((x - 0.9, 12), (x + 0.9, 12), arrowstyle="-|>", mutation_scale=base, color=GREY, lw=0.9 * line))
    t = np.linspace(0, 3, 200)
    for k in range(6):
        y = 20 - 3.3 * k
        ax.plot(3 + 4.4 * t, y + 1.25 * wave(t, k), color=ORANGE if k < 3 else INDIGO, lw=0.9 * line)
        ax.text(0, y - 0.6, ["ax", "ay", "az", "gx", "gy", "gz"][k], fontsize=small, color="#4a6170")
    for r, rate in enumerate((20, 10, 5, 2)):
        y = 19 - 4.8 * r
        ax.plot(25.2 + 4.3 * t, y + 1.5 * wave(t), color="#c9d6d4", lw=0.8 * line)
        s = np.arange(0, 3 + 1e-9, 1 / rate)
        ax.scatter(25.2 + 4.3 * s, y + 1.5 * wave(s), s=(base / 7.5) ** 2 * (3 if rate == 20 else 5), color=TEAL, lw=0, zorder=3)
        ax.text(20.5, y - 0.6, f"{rate} Hz", fontsize=small, color="#4a6170")
    # MACs of the 5 Hz dual-sensor network. They sum to src.models.cnn_macs(25, 6, 5).
    layers = [("Conv, 16 × 5", 25 * 5 * 6 * 16, TEAL), ("Conv, 32 × 3", 12 * 3 * 16 * 32, TEAL),
              ("Dense, 16", 32 * 16, INK), ("Softmax, 5", 16 * 5, INK)]
    for i, (name, macs, c) in enumerate(layers):
        y = 18.6 - 4.6 * i
        w = macs / 18432 * 4.9
        ax.text(42.5, y - 0.6, name, fontsize=small, color="#4a6170")
        ax.add_patch(Rectangle((51.4, y - 1.3), max(w, 0.15), 2.6, color=c, lw=0))
        ax.text(51.4 + w + 0.5, y - 0.6, f"{macs / 1000:.1f}", fontsize=small, color="#4a6170")
    ax.text(42.5, 0.4, "Thousand MACs at 5 Hz", fontsize=small, color="#4a6170")
    for i, (name, kib) in enumerate((("FP32", 14.71), ("FP16", 11.2), ("INT8", 9.06))):
        y = 17.4 - 5 * i
        ax.add_patch(Rectangle((67.5, y - 1.3), kib * 0.42, 2.6, color=TEAL if name == "INT8" else GREY, lw=0))
        ax.text(66.8, y - 0.6, name, fontsize=small, ha="right", color="#4a6170")
        ax.text(67.5 + kib * 0.42 + 0.5, y - 0.6, f"{kib:.1f}", fontsize=small, color="#4a6170")
    ax.text(67.5, 2.6, "KiB, both sensors", fontsize=small, color="#4a6170")
    if folds:
        for i in range(5):
            y = 18.6 - 3.5 * i
            ax.text(81, y - 0.6, f"Fold {i + 1}", fontsize=small, color="#4a6170")
            for j in range(5):
                c = TEAL if i == j else "#dbe3e4"
                ax.add_patch(Rectangle((86 + 2.75 * j, y - 1.1), 2.45, 2.2, color=c, lw=0))
        ax.text(86, 0.2, "Teal: test people", fontsize=small, color=TEAL)
    else:
        # one mark per participant
        look = {"train": dict(fc="#d3dde0", ec="#d3dde0"), "validation": dict(fc="white", ec=INK), "test": dict(fc=TEAL, ec=TEAL)}
        for i, kind in enumerate(["train"] * 35 + ["validation"] * 8 + ["test"] * 8):
            ax.add_patch(Rectangle((81.1 + 1.38 * (i % 13), 18.4 - 2.6 * (i // 13)), 0.98, 1.9, lw=0.7 * line, **look[kind]))
        for i, (n, kind) in enumerate(((35, "train"), (8, "validation"), (8, "test"))):
            ax.add_patch(Rectangle((81.1, 6.6 - 3 * i), 0.98, 1.9, lw=0.7 * line, **look[kind]))
            ax.text(83, 6.9 - 3 * i, f"{n} {kind}", fontsize=small, color="#4a6170")

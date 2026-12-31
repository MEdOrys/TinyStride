"""Build the cross-validation figure from released, aggregate CSV tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .protocol import OUT, ROOT

FIXED = "FUSION 5 Hz INT8"
INK, TEAL, ORANGE, GREY = "#1b2a33", "#00786b", "#b4501e", "#8a979e"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
}


def draw():
    f, h, p, d, act, gap = (
        pd.read_csv(OUT / f"{name}.csv")
        for name in (
            "folds",
            "histogram",
            "participants",
            "designs",
            "activities",
            "gap",
        )
    )
    g = gap[gap.design == FIXED].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.1))
    fig.subplots_adjust(
        left=0.075, right=0.985, bottom=0.085, top=0.925, wspace=0.27, hspace=0.52
    )
    for ax, letter in zip(axes.flat, "abcd"):
        ax.text(
            -0.13, 1.13, letter, fontsize=9, weight="bold", transform=ax.transAxes
        )
        ax.set_axisbelow(True)
    a, b, c, e = axes.flat
    above = dict(loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.2)
    slim = dict(handletextpad=0.4, columnspacing=1.2)

    # a, fold gaps, with the original split kept apart
    x = np.r_[f.fold, 6.9]
    val = 100 * np.r_[f.fusion5_val, g.original_val]
    test = 100 * np.r_[f.fusion5_f1, g.original_test]
    a.vlines(x, val, test, color=GREY, lw=1.2)
    a.scatter(x, val, fc="white", ec=ORANGE, lw=1.1, s=26, zorder=3, label="Validation")
    a.scatter(x, test, color=TEAL, s=22, zorder=4, label="Test")
    a.axvline(6.05, color=GREY, lw=0.6, ls=(0, (3, 3)))
    for xi, v, t in zip(x, val, test):
        a.annotate(
            f"{v - t:+.1f}".replace("-", "\N{MINUS SIGN}"),
            (xi, (v + t) / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
        )
    a.set(
        xlim=(0.5, 7.6),
        ylim=(70, 95),
        xticks=x,
        xticklabels=[*f.fold.astype(str), "Original\nsplit"],
        ylabel="Macro F1, 5 Hz INT8 (%)",
    )
    a.set_xlabel("Outer fold", x=0.36, labelpad=-7)
    a.legend(ncol=2, **above, **slim)

    # b, participants
    hist = h[h.design == FIXED]
    q = p[p.design == FIXED].iloc[0]
    b.axvspan(100 * q.q1, 100 * q.q3, color="#dfeeea", lw=0)
    b.bar(100 * hist.low + 2.5, hist.people, width=4.5, color=TEAL)
    b.axvline(100 * q["median"], color=INK, lw=1, ls=(0, (4, 2)))
    b.set(
        xlim=(20, 100),
        ylim=(0, 16.5),
        yticks=range(0, 17, 4),
        xlabel="Participant macro F1, 5 Hz INT8 (%)",
        ylabel="Participants",
    )
    b.text(
        0,
        1.03,
        f"Median {q['median']:.1%} (dashed), IQR {100 * q.q1:.1f}–{q.q3:.1%} (shaded)",
        fontsize=7,
        transform=b.transAxes,
    )

    # c, sampling rate, INT8 exports
    look = [
        ("FUSION", "Both sensors", TEAL, "o", 0),
        ("ACC", "Accelerometer", ORANGE, "s", -0.09),
        ("GYRO", "Gyroscope", "#4a5a8c", "^", 0.09),
    ]
    rates = [2, 5, 10, 20]
    for sensor, label, color, marker, shift in look:
        r = d[(d.sensor == sensor) & (d.precision == "INT8")].sort_values("rate_hz")
        y = 100 * r.oof_f1
        c.errorbar(
            np.arange(4) + shift,
            y,
            yerr=[y - 100 * r.ci_low, 100 * r.ci_high - y],
            color=color,
            marker=marker,
            ms=4,
            lw=1.1,
            elinewidth=0.8,
            capsize=2,
            label=label,
        )
    c.set(
        xticks=range(4),
        xticklabels=rates,
        xlabel="Sampling rate (Hz), INT8",
        ylabel="Pooled macro F1 (%)",
        ylim=(55, 90),
        xlim=(-0.35, 3.35),
    )
    c.legend(ncol=3, **above, **slim)

    # d, activities
    names = ["Walking", "Jogging", "Stairs", "Sitting", "Standing"]
    for design, label, color, marker, dx, face in (
        ("Reference", "20 Hz FP32", INK, "D", -0.13, "white"),
        (FIXED, "5 Hz INT8", TEAL, "o", 0.13, TEAL),
    ):
        y = 100 * act[act.design == design].set_index("activity").f1[names]
        e.scatter(
            np.arange(5) + dx, y, s=22, marker=marker, fc=face, ec=color, label=label
        )
    e.set(
        xticks=range(5),
        xticklabels=names,
        ylim=(70, 100),
        xlim=(-0.5, 4.5),
        ylabel="Pooled F1, both sensors (%)",
    )
    e.grid(axis="y", color="#e3e9eb", lw=0.5)
    e.legend(ncol=2, **above, **slim)
    return fig


def plot():
    with plt.rc_context(STYLE):
        fig = draw()
        fig.savefig(ROOT / "docs/validation.png", dpi=400)
    return fig


if __name__ == "__main__":
    plt.close(plot())

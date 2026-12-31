"""Figures for the gyroscope and robustness studies, from released tables only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures.style import GREY, INDIGO as BLUE, INK, ORANGE, STYLE, TEAL
from validation.protocol import ROOT
from .protocol import OUT

ABOVE = dict(loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.2,
             handletextpad=0.4, columnspacing=1.2)


def letters(axes, dx=-0.13):
    for ax, letter in zip(axes, "abcdefgh"):
        ax.text(dx, 1.13, letter, fontsize=9, weight="bold", transform=ax.transAxes)
        ax.set_axisbelow(True)


def bars(d, low="ci_low", high="ci_high", mid="delta"):
    return [100 * (d[mid] - d[low]), 100 * (d[high] - d[mid])]


def gyroscope():
    g = pd.read_csv(OUT / "gyroscope.csv").query("precision == 'INT8'")
    a = pd.read_csv(OUT / "gyroscope_activities.csv")
    f = pd.read_csv(OUT / "gyroscope_folds.csv")
    t = pd.read_csv(OUT / "gyroscope_tradeoff.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.16, top=0.83, wspace=0.36)
    letters(axes, -0.2)
    x = np.arange(4)
    ax = axes[0]
    ax.axhline(0, color=INK, lw=0.6)
    for i, rate in enumerate(g.rate_hz):
        v = 100 * f[f.rate_hz == rate].delta
        ax.scatter(i + 0.17 + np.linspace(-0.06, 0.06, 5), v, s=9, color=GREY, lw=0,
                   label="Each fold" if i == 0 else None)
    ax.errorbar(x - 0.08, 100 * g.delta, yerr=bars(g), fmt="o", ms=5, color=TEAL, capsize=2,
                elinewidth=1, label="Pooled, 95% CI")
    ax.set(xticks=x, xticklabels=g.rate_hz, xlabel="Sampling rate (Hz)", xlim=(-0.5, 3.5),
           ylabel="Gain from gyroscope (pp)", ylim=(-6, 7))
    ax.legend(ncol=2, **ABOVE)
    ax = axes[1]
    ax.axhline(0, color=INK, lw=0.6)
    for rate, color, marker, shift in ((5, ORANGE, "s", -0.13), (10, TEAL, "o", 0.13)):
        d = a[a.rate_hz == rate]
        ax.errorbar(np.arange(5) + shift, 100 * d.delta, yerr=bars(d), fmt=marker, ms=4, color=color,
                    capsize=2, elinewidth=0.9, label=f"{rate} Hz")
    ax.set(xticks=range(5), xticklabels=d.activity, ylabel="Gain in activity F1 (pp)", ylim=(-10, 13))
    ax.tick_params(axis="x", labelsize=6.8)
    ax.legend(ncol=2, **ABOVE)
    ax = axes[2]
    place = {("ACC", 2): (6, -4), ("ACC", 5): (-15, 5), ("ACC", 10): (4, 4), ("ACC", 20): (-8, -11),
             ("FUSION", 2): (6, -2), ("FUSION", 5): (3, -16), ("FUSION", 10): (-8, 6), ("FUSION", 20): (-12, 6)}
    for sensor, label, color, marker in (("ACC", "Accelerometer", ORANGE, "s"), ("FUSION", "Both sensors", TEAL, "o")):
        d = t[t.sensor == sensor]
        ax.plot(d.macs / 1000, 100 * d.f1, color=color, marker=marker, ms=4.5, lw=1, label=label)
        for r in d.itertuples():
            ax.annotate(f"{r.rate_hz} Hz", (r.macs / 1000, 100 * r.f1), xytext=place[sensor, r.rate_hz],
                        textcoords="offset points", fontsize=7, color=color)
    ax.set(xlabel="MACs per window (thousands)", ylabel="Pooled macro F1, INT8 (%)", xlim=(0, 142), ylim=(68, 86))
    ax.legend(ncol=1, loc="lower right")
    return fig


def robustness():
    d = pd.read_csv(OUT / "robustness.csv")
    d = d[(d.kind != "rotation") | (d.axis == "mean")]
    w = pd.read_csv(OUT / "windows.csv").query("precision == 'INT8'")
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.7))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.095, top=0.87, wspace=0.3, hspace=0.55)
    letters(axes.flat, -0.2)
    panels = [
        ("rotation", "Sensor rotation (degrees)", 1),
        ("noise", "Noise SD (% of channel SD)", 100),
        ("bias", "Constant offset (% of channel SD)", 100),
        ("missing", "Missing samples (%)", 100),
        ("jitter", "Timing error (± % of 50 ms)", 100),
    ]
    looks = [
        ("ACC", 5, ORANGE, "s", "-", "Accelerometer, 5 Hz"),
        ("ACC", 20, ORANGE, "D", "--", "Accelerometer, 20 Hz"),
        ("FUSION", 5, TEAL, "o", "-", "Both sensors, 5 Hz"),
        ("FUSION", 20, TEAL, "^", "--", "Both sensors, 20 Hz"),
    ]
    for ax, (kind, label, unit) in zip(axes.flat, panels):
        for k, (sensor, rate, color, marker, dash, name) in enumerate(looks):
            r = d[(d.kind == kind) & (d.sensor == sensor) & (d.rate_hz == rate) & (d.precision == "INT8")].sort_values("level")
            x = np.arange(5) + (k - 1.5) * 0.07
            y = np.r_[r.clean_f1.iloc[0], r.f1] * 100
            ax.plot(x, y, color=color, ls=dash, lw=1, marker=marker, ms=3.5,
                    mfc="white" if rate == 20 else color, label=name)
            ax.vlines(x[1:], 100 * r.ci_low, 100 * r.ci_high, color=color, lw=0.7)
        ax.set(xticks=range(5), xticklabels=["0"] + [f"{v * unit:g}" for v in r.level], xlabel=label, ylim=(25, 90))
        ax.grid(axis="y", color="#e3e9eb", lw=0.5)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 1.0), handletextpad=0.5, columnspacing=1.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("Pooled macro F1, INT8 (%)")
    ax = axes[1, 2]
    for sensor, color, marker, shift in (("ACC", ORANGE, "s", -0.06), ("FUSION", TEAL, "o", 0.06)):
        r = w[w.sensor == sensor].sort_values("window_s")
        ax.errorbar(np.arange(5) + shift, 100 * r.f1, yerr=bars(r, mid="f1"), color=color, marker=marker, ms=3.5,
                    lw=1, elinewidth=0.7)
    ax.set(xticks=range(5), xticklabels=r.window_s, xlabel="Window length (s), retrained, 5 Hz", ylim=(70, 90))
    ax.grid(axis="y", color="#e3e9eb", lw=0.5)
    return fig


def plot():
    with plt.rc_context(STYLE):
        figs = {"gyroscope": gyroscope(), "robustness": robustness()}
        for name, fig in figs.items():
            fig.savefig(ROOT / f"docs/assets/{name}.png", dpi=400)
    return figs


if __name__ == "__main__":
    plot()

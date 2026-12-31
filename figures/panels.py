"""Panels shared by the README figures, the study figures and the poster. All read released tables."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .style import ABOVE, GREY, INK, PALE, SENSOR, TEAL, plt, scale, ygrid

R = Path(__file__).resolve().parents[1] / "results"
FIXED = "FUSION 5 Hz INT8"


def table(name):
    return pd.read_csv(R / f"{name}.csv")


def signed(v, digits=1):
    return f"{v:+.{digits}f}".replace("-", "\N{MINUS SIGN}")


def dot():
    """Marker scale. Posters can use smaller marks than their type size suggests."""
    return plt.rcParams["lines.markersize"] / 4


def note():
    return plt.rcParams["legend.fontsize"]


def point(ax, x, y, color=INK, marker="o", filled=True, size=5, **kw):
    u, paper = scale(), ax.get_facecolor()
    return ax.plot(x, y, ls="", marker=marker, ms=size * dot(), color=color, mfc=color if filled else paper,
                   mec=paper if filled else color, mew=(0.5 if filled else 1.1) * u, zorder=4, **kw)


def interval(ax, at, low, high, color, vertical=True):
    (ax.vlines if vertical else ax.hlines)(at, low, high, color=color, lw=1.1 * scale(), zorder=3)


def key(color, marker="o", filled=True, line=None, label="", size=5):
    u = scale()
    return plt.Line2D([], [], color=color, marker=marker, ls=line or "", lw=1.1 * u, ms=size * dot(), mfc=color if filled else "white",
                      mec="white" if filled else color, mew=(0.5 if filled else 1.1) * u, label=label)


def rate_axis(ax, rates, label="Sampling rate (Hz)"):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sorted(rates)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(label)


def name_ends(ax, ends):
    """Write each series name right of its last point. ends: (y, text, colour). Names never overlap."""
    ax.figure.canvas.draw()
    lo, hi = ax.get_ylim()
    gap = 1.25 * note() / 72 / (ax.get_position().height * ax.figure.get_figheight()) * (hi - lo)
    ends = sorted(ends)
    y = [e[0] for e in ends]
    for _ in range(60):
        for i in range(len(y) - 1):
            short = gap - (y[i + 1] - y[i])
            if short > 1e-9:
                y[i] -= short / 2
                y[i + 1] += short / 2
    for at, (_, text, color) in zip(y, ends):
        ax.text(1.025, at, text, color=color, fontsize=note(), va="center", transform=ax.get_yaxis_transform())


def rates(ax, d, value, low="ci_low", high="ci_high", direct=True, look=None):
    """Macro F1 against sampling rate for three sensor inputs."""
    look, ends = look or SENSOR, []
    for k, (sensor, (label, color, mark)) in enumerate(look.items()):
        r = d[d.sensor == sensor].sort_values("rate_hz")
        x = r.rate_hz * 1.045 ** (1 - k)
        ax.plot(x, 100 * r[value], color=color, zorder=2)
        interval(ax, x, 100 * r[low], 100 * r[high], color)
        point(ax, x, 100 * r[value], color, mark)
        ends.append((100 * r[value].iloc[-1], label, color))
    rate_axis(ax, [2, 5, 10, 20])
    ygrid(ax)
    if direct:
        name_ends(ax, ends)
    else:
        ax.legend(handles=[key(c, m, line="-", label=n) for n, c, m in look.values()], ncols=3, **ABOVE | dict(columnspacing=0.8, handlelength=1.5))


def folds(ax):
    """Validation and test scores of each fold, with the original split kept apart."""
    u, f = scale(), table("validation/folds")
    g = table("validation/gap").set_index("design").loc[FIXED]
    x = np.r_[f.fold, 6.9]
    val, test = 100 * np.r_[f.fusion5_val, g.original_val], 100 * np.r_[f.fusion5_f1, g.original_test]
    ax.vlines(x, val, test, color="#a9b8be", lw=2 * u, zorder=1)
    point(ax, x, val, INK, filled=False)
    point(ax, x, test, TEAL, size=5.5)
    ax.axvline(6.05, color=GREY, lw=0.6 * u, ls=(0, (3, 3)))
    for xi, v, t in zip(x, val, test):
        ax.annotate(signed(v - t), (xi, (v + t) / 2), (5 * u, 0), textcoords="offset points", va="center", fontsize=note())
    ax.set(xlim=(0.5, 7.85), ylim=(69, 96), xticks=x, xticklabels=[*f.fold.astype(str), "Original\nsplit"], ylabel="Macro F1 (%)")
    ax.set_xlabel("Outer fold", x=0.36, labelpad=-7 * u)
    ygrid(ax)
    ax.legend(handles=[key(INK, filled=False, label="Validation people"), key(TEAL, label="Test people")], ncols=2, **ABOVE)


def people(ax):
    u, h = scale(), table("validation/histogram")
    h, q = h[h.design == FIXED], table("validation/participants").set_index("design").loc[FIXED]
    ax.axvspan(100 * q.q1, 100 * q.q3, color=PALE, lw=0, zorder=0)
    ax.bar(100 * h.low + 2.5, h.people, width=4.5, color=TEAL)
    ax.axvline(100 * q["median"], color=INK, lw=u, ls=(0, (4, 2)))
    ax.set(xlim=(20, 100), ylim=(0, 16.5), yticks=range(0, 17, 4), xlabel="Participant macro F1 (%)", ylabel="Participants")
    ax.text(0, 1.045, f"Median {q['median']:.1%} (dashed), IQR {100 * q.q1:.1f}–{q.q3:.1%} (shaded)", fontsize=note(), transform=ax.transAxes)


def activities(ax):
    """Pooled F1 of each activity for the reference and the low-rate design."""
    a = table("validation/activities").pivot(index="activity", columns="design", values="f1").loc[["Walking", "Jogging", "Stairs", "Sitting", "Standing"]] * 100
    x = np.arange(5)
    ax.vlines(x, a.Reference, a[FIXED], color="#a9b8be", lw=2 * scale(), zorder=1)
    point(ax, x, a.Reference, INK, "D", filled=False, size=4.5)
    point(ax, x, a[FIXED], TEAL, size=5.5)
    ax.set(xticks=x, xticklabels=a.index, ylim=(70, 100), xlim=(-0.5, 4.5), ylabel="F1, both sensors (%)")
    ygrid(ax)
    ax.legend(handles=[key(INK, "D", False, label="20 Hz FP32", size=4.5), key(TEAL, label="5 Hz INT8")], ncols=2, **ABOVE)


def cost(ax, ink=INK, grey=GREY, color=TEAL):
    """MACs and file size of the reference and the selected design."""
    s = table("summary")
    ref = s.query("sensor == 'FUSION' and precision == 'FP32' and rate_hz == 20").iloc[0]
    pick = s[s.selected].iloc[0]
    y, ticks = 0, []
    for col, title in (("macs", "MACs per window"), ("size_bytes", "Model file (bytes)")):
        ax.text(0, y - 0.75, title, weight="bold", va="center", color=ink)
        ax.text(1.25, y - 0.75, f"−{1 - pick[col] / ref[col]:.1%}", color=color, weight="bold", ha="right", va="center")
        for r, c in ((ref, grey), (pick, color)):
            ax.barh(y, r[col] / ref[col], 0.64, color=c)
            ax.text(r[col] / ref[col] + 0.02, y, f"{r[col]:,.0f}", va="center", fontsize=note(), color=ink)
            ticks.append((y, f"{r.rate_hz} Hz {r.precision}"))
            y += 0.9
        y += 1.0
    ax.set(xlim=(0, 1.25), ylim=(y - 1.3, -1.2), xticks=[], yticks=[t[0] for t in ticks], yticklabels=[t[1] for t in ticks])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def phone(ax, u=None):
    u = 100 * table("uci_har").groupby(["precision", "rate_hz"]).test_macro_f1.agg(["mean", "min", "max"]) if u is None else u
    looks = (("FP32", (0, (4, 2)), GREY, "D", 4.5), ("INT8", "-", TEAL, "o", 5))
    for k, (p, ls, color, mark, size) in enumerate(looks):
        d = u.loc[p]
        x = d.index * 1.04 ** (2 * k - 1)
        ax.plot(x, d["mean"], ls=ls, color=color, zorder=2)
        interval(ax, x, d["min"], d["max"], color)
        point(ax, x, d["mean"], color, mark, size=size)
    rate_axis(ax, u.index.unique("rate_hz"), "Phone sampling rate (Hz)")
    ygrid(ax)
    ax.set_ylabel("Macro F1 (%)")
    ax.legend(handles=[key(c, m, line=ls, label=p, size=s) for p, ls, c, m, s in looks], ncols=2, **ABOVE)


def sure(r):
    return r.ci_low > 0 or r.ci_high < 0


def gain(ax):
    """Both sensors minus accelerometer, pooled and in each fold."""
    g, f = table("extensions/gyroscope").query("precision == 'INT8'"), table("extensions/gyroscope_folds")
    ax.axhline(0, color=INK, lw=0.6 * scale(), zorder=1)
    for i, r in enumerate(g.itertuples()):
        v = 100 * f[f.rate_hz == r.rate_hz].delta
        point(ax, i + 0.24 + np.linspace(-0.1, 0.1, len(v)), v, "#a9b8be", size=3)
        interval(ax, i - 0.08, 100 * r.ci_low, 100 * r.ci_high, TEAL)
        point(ax, i - 0.08, 100 * r.delta, TEAL, filled=sure(r), size=6)
    ax.set(xticks=range(4), xticklabels=g.rate_hz, xlabel="Sampling rate (Hz)", ylabel="Gain in macro F1 (pp)", xlim=(-0.5, 3.6), ylim=(-6, 7))
    ax.legend(handles=[key(TEAL, label="Pooled, 95% CI", size=6), key("#a9b8be", label="Each fold", size=3)], ncols=2, **ABOVE | dict(columnspacing=0.7))


def gain_by_activity(ax):
    a = table("extensions/gyroscope_activities")
    ax.axhline(0, color=INK, lw=0.6 * scale(), zorder=1)
    looks = ((5, "s", GREY, -0.15, 4.5), (10, "o", TEAL, 0.15, 5.5))
    for rate, mark, color, dx, size in looks:
        for i, r in enumerate(a[a.rate_hz == rate].itertuples()):
            interval(ax, i + dx, 100 * r.ci_low, 100 * r.ci_high, color)
            point(ax, i + dx, 100 * r.delta, color, mark, sure(r), size)
    ax.set(xticks=range(5), xticklabels=a.activity.unique(), ylabel="Gain in F1 (pp)", ylim=(-10, 13), xlim=(-0.5, 4.5))
    ax.legend(handles=[key(c, m, label=f"{h} Hz", size=s) for h, m, c, _, s in looks], ncols=2, **ABOVE)


def tradeoff(ax):
    u, t = scale(), table("extensions/gyroscope_tradeoff")
    place = {("ACC", 2): (6, -3, "left"), ("ACC", 5): (-3, 6, "right"), ("ACC", 10): (3, -10, "left"), ("ACC", 20): (0, -10, "center"),
             ("FUSION", 2): (6, -2, "left"), ("FUSION", 5): (1, -13, "left"), ("FUSION", 10): (0, 6, "center"), ("FUSION", 20): (0, 6, "center")}
    for sensor in ("ACC", "FUSION"):
        label, color, mark = SENSOR[sensor]
        d = t[t.sensor == sensor]
        ax.plot(d.macs / 1000, 100 * d.f1, color=color, zorder=2)
        point(ax, d.macs / 1000, 100 * d.f1, color, mark)
        for r in d.itertuples():
            dx, dy, ha = place[sensor, r.rate_hz]
            ax.annotate(f"{r.rate_hz} Hz", (r.macs / 1000, 100 * r.f1), (dx * u, dy * u), textcoords="offset points", fontsize=note(), color=color, ha=ha)
    ax.set(xlabel="MACs per window (thousands)", ylabel="Macro F1 (%)", xlim=(0, 137), ylim=(68, 87), yticks=[70, 75, 80, 85])
    ygrid(ax)
    ax.legend(handles=[key(SENSOR[s][1], SENSOR[s][2], line="-", label=SENSOR[s][0]) for s in ("FUSION", "ACC")], loc="lower right")


LINES = [("ACC", 5), ("ACC", 20), ("FUSION", 5), ("FUSION", 20)]
DASH = {5: "-", 20: (0, (4, 2))}
DISTURB = {
    "rotation": ("Rotation (degrees)", 1),
    "noise": ("Noise SD (% of channel SD)", 100),
    "bias": ("Offset (% of channel SD)", 100),
    "missing": ("Missing samples (%)", 100),
    "jitter": ("Timing error (± % of 50 ms)", 100),
}


def disturb(ax, kind):
    d = table("extensions/robustness").query("precision == 'INT8' and kind == @kind")
    d = d[d.axis == "mean"] if kind == "rotation" else d
    label, unit = DISTURB[kind]
    for k, (sensor, rate) in enumerate(LINES):
        _, color, mark = SENSOR[sensor]
        r = d[(d.sensor == sensor) & (d.rate_hz == rate)].sort_values("level")
        x = np.arange(5) + (k - 1.5) * 0.075
        y = 100 * np.r_[r.clean_f1.iloc[0], r.f1]
        ax.plot(x, y, color=color, ls=DASH[rate], zorder=2)
        interval(ax, x[1:], 100 * r.ci_low, 100 * r.ci_high, color)
        point(ax, x, y, color, mark, rate == 5, 4 if rate == 5 else 3.6)
    ax.set(xticks=range(5), xticklabels=["0"] + [f"{v * unit:g}" for v in r.level], xlabel=label, ylim=(28, 90))
    ygrid(ax)


def disturb_key():
    return [key(SENSOR[s][1], SENSOR[s][2], h == 5, DASH[h], f"{SENSOR[s][0]}, {h} Hz", 4) for s, h in LINES]


def windows(ax):
    w = table("extensions/windows").query("precision == 'INT8'")
    for sensor, dx in (("ACC", -0.08), ("FUSION", 0.08)):
        _, color, mark = SENSOR[sensor]
        r = w[w.sensor == sensor].sort_values("window_s")
        x = np.arange(len(r)) + dx
        ax.plot(x, 100 * r.f1, color=color, zorder=2)
        interval(ax, x, 100 * r.ci_low, 100 * r.ci_high, color)
        point(ax, x, 100 * r.f1, color, mark, size=4.5)
    ax.set(xticks=range(len(r)), xticklabels=r.window_s, xlabel="Window length (s), 5 Hz", ylim=(70, 90))
    ygrid(ax)

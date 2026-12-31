"""Panels shared by the README figures, the study figures and the poster. All read released tables."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .style import ABOVE, GREY, INK, PALE, SENSOR, NAVY, legible, plt, reads_white, scale, xgrid, ygrid

R = Path(__file__).resolve().parents[1] / "results"
FIXED = "FUSION 5 Hz INT8"
LINK = "#cfd7e5"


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


def interval(ax, at, low, high, color, vertical=True, width=3.6):
    """A translucent bar that ends exactly at the interval limits."""
    lines = (ax.vlines if vertical else ax.hlines)(at, low, high, color=color, lw=width * dot(), alpha=0.28, zorder=1.5)
    lines.set_capstyle("butt")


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
        ax.text(1.025, at, text, color=legible(color, ax.get_facecolor()), fontsize=note(), va="center", transform=ax.get_yaxis_transform())


def rates(ax, d, value, low="ci_low", high="ci_high", direct=True, look=None):
    """Macro F1 against sampling rate for three sensor inputs."""
    look, ends = look or SENSOR, []
    for k, (sensor, (label, color, mark)) in enumerate(look.items()):
        r = d[d.sensor == sensor].sort_values("rate_hz")
        x = r.rate_hz * 1.075 ** (1 - k)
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
    ax.axvspan(6.15, 7.65, color=PALE, lw=0, zorder=0)
    ax.vlines(x, val, test, color=LINK, lw=3.6 * dot(), zorder=1)
    point(ax, x, val, INK, filled=False)
    point(ax, x, test, NAVY, size=5.5)
    for xi, v, t in zip(x, val, test):
        ax.annotate(signed(v - t), (xi, max(v, t)), (0, 6 * u), textcoords="offset points", ha="center", fontsize=note(), color=INK, bbox=dict(fc=PALE if xi > 6 else "white", ec="none", pad=0.6 * u))
    ax.set(xlim=(0.4, 7.7), ylim=(69, 97), xticks=x, xticklabels=[*f.fold.astype(str), "Original\nsplit"], yticks=range(70, 96, 5), ylabel="Macro F1 (%)")
    ax.set_xlabel("Outer fold", x=0.36, labelpad=-7 * u)
    ygrid(ax)
    ax.legend(handles=[key(INK, filled=False, label="Validation people"), key(NAVY, label="Test people")], ncols=2, **ABOVE)


def people(ax):
    """One dot per participant, stacked in bins of five points. Position in a stack carries no meaning."""
    u, h = scale(), table("validation/histogram")
    h, q = h[(h.design == FIXED) & (h.people > 0)], table("validation/participants").set_index("design").loc[FIXED]
    x = np.repeat(100 * h.low + 2.5, h.people)
    y = np.concatenate([np.arange(n) + 0.5 for n in h.people])
    top = 19.5
    ax.set(xlim=(22, 101), ylim=(0, top), yticks=[], xticks=range(30, 101, 10), xlabel="Participant macro F1 (%)")
    ax.spines["left"].set_visible(False)
    tall = ax.get_position().height * ax.figure.get_figheight() * 72 / top
    wide = ax.get_position().width * ax.figure.get_figwidth() * 72 / 79 * 5
    ax.scatter(x, y, s=(0.86 * min(tall, wide)) ** 2, color=NAVY, lw=0, zorder=3)
    ax.hlines(17, 100 * q.q1, 100 * q.q3, color=NAVY, lw=3.6 * dot(), alpha=0.28)
    ax.vlines(100 * q["median"], 5.5, 17, color=INK, lw=0.7 * u, ls=(0, (2, 2)), zorder=2)
    point(ax, 100 * q["median"], 17, INK, filled=False, size=5)
    ax.text(100 * q.q1 - 1.5, 17, f"Median {q['median']:.1%}\nIQR {100 * q.q1:.1f}–{q.q3:.1%}", ha="right", va="center", fontsize=note(), linespacing=1.35)


def activities(ax):
    """Pooled F1 of each activity for the reference and the low-rate design, with the change at the right."""
    a = table("validation/activities").pivot(index="activity", columns="design", values="f1") * 100
    a = a.sort_values(FIXED, ascending=False)
    y = np.arange(5)
    ax.hlines(y, a.Reference, a[FIXED], color=LINK, lw=3.6 * dot(), zorder=1)
    point(ax, a[FIXED], y, NAVY, size=5)
    for mark in point(ax, a.Reference, y, INK, "D", filled=False, size=5):
        mark.set(markerfacecolor="none", zorder=5)  # the two scores can nearly coincide
    for yi, d in zip(y, a[FIXED] - a.Reference):
        ax.text(1.0, yi, signed(d), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=note())
    ax.text(1.0, -0.72, "Change (pp)", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=note(), color="#56637d")
    ax.set(yticks=y, yticklabels=a.index, xlim=(72, 101), ylim=(4.6, -1.05), xticks=range(75, 96, 5), xlabel="Pooled F1, both sensors (%)")
    xgrid(ax)
    ax.legend(handles=[key(INK, "D", False, label="20 Hz FP32", size=4.5), key(NAVY, label="5 Hz INT8")], ncols=2, **ABOVE)


def cost(ax, ink=INK, grey="#cfd7e5", color=NAVY, short=False):
    """The selected design drawn inside the reference, for MACs and file size. short: one line below each bar."""
    s = table("summary")
    ref = s.query("sensor == 'FUSION' and precision == 'FP32' and rate_hz == 20").iloc[0]
    pick = s[s.selected].iloc[0]
    size = plt.rcParams["font.size"]
    for y, col, title in ((0, "macs", "MACs per window"), (2.5, "size_bytes", "Model file (bytes)")):
        share = pick[col] / ref[col]
        ax.text(0, y - 0.62, title, va="baseline", color=ink)
        ax.text(1, y - 0.62, f"−{1 - share:.1%}", color=color, fontsize=(1.5 if short else 2) * size, ha="right", va="baseline")
        ax.barh(y, 1, 0.52, color=grey)
        ax.barh(y, share, 0.52, color=color)
        for x, side, r, c in ((0, "left", pick, color), (1, "right", ref, ink)):
            name = f"{r.rate_hz} Hz {r.precision}"
            if short:
                ax.text(x, y + 0.45, f"{name}  {r[col]:,.0f}", va="top", ha=side, fontsize=note(), color=c)
            else:
                ax.text(x, y + 0.45, f"{r[col]:,.0f}", va="top", ha=side, color=c, weight="bold")
                ax.text(x, y + 0.9, name, va="top", ha=side, fontsize=note(), color=ink)
    ax.set(xlim=(0, 1), ylim=(3.75, -1.45))
    ax.axis("off")


def phone(ax, u=None):
    u = 100 * table("uci_har").groupby(["precision", "rate_hz"]).test_macro_f1.agg(["mean", "min", "max"]) if u is None else u
    looks = (("FP32", (0, (4, 2)), GREY, "D", 4.5), ("INT8", "-", NAVY, "o", 5))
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
        point(ax, i + 0.24 + np.linspace(-0.1, 0.1, len(v)), v, "#aeb8ca", size=3)
        interval(ax, i - 0.08, 100 * r.ci_low, 100 * r.ci_high, NAVY, width=4.4)
        point(ax, i - 0.08, 100 * r.delta, NAVY, filled=sure(r), size=6)
    ax.set(xticks=range(4), xticklabels=g.rate_hz, xlabel="Sampling rate (Hz)", ylabel="Gain in macro F1 (pp)", xlim=(-0.5, 3.6), ylim=(-6, 7))
    ygrid(ax)
    ax.legend(handles=[key(NAVY, label="Pooled, 95% CI", size=6), key("#aeb8ca", label="Each fold", size=3)], ncols=2, **ABOVE | dict(columnspacing=0.7))


def gain_by_activity(ax):
    """The same gain for each activity, largest 10 Hz gain first."""
    a = table("extensions/gyroscope_activities")
    order = a[a.rate_hz == 10].sort_values("delta", ascending=False).activity
    ax.axvline(0, color=INK, lw=0.6 * scale(), zorder=1)
    looks = ((10, "o", NAVY, -0.17, 5.5), (5, "s", GREY, 0.17, 4.5))
    for rate, mark, color, dy, size in looks:
        for i, r in enumerate(a[a.rate_hz == rate].set_index("activity").loc[order].itertuples()):
            interval(ax, i + dy, 100 * r.ci_low, 100 * r.ci_high, color, vertical=False)
            point(ax, 100 * r.delta, i + dy, color, mark, sure(r), size)
    ax.set(yticks=range(5), yticklabels=order, xlabel="Gain in F1 (pp)", xlim=(-9, 12.5), ylim=(4.55, -0.55), xticks=[-5, 0, 5, 10])
    xgrid(ax)
    ax.legend(handles=[key(c, m, label=f"{h} Hz", size=s) for h, m, c, _, s in looks], ncols=2, **ABOVE)


def tradeoff(ax):
    u, t = scale(), table("extensions/gyroscope_tradeoff")
    place = {("ACC", 2): (6, -3, "left"), ("ACC", 5): (0, 7, "center"), ("ACC", 10): (3, -11, "left"), ("ACC", 20): (4, -11, "center"),
             ("FUSION", 2): (6, -3, "left"), ("FUSION", 5): (3, -12, "left"), ("FUSION", 10): (0, 7, "center"), ("FUSION", 20): (0, 7, "center")}
    for sensor in ("ACC", "FUSION"):
        label, color, mark = SENSOR[sensor]
        d = t[t.sensor == sensor]
        ax.plot(d.macs / 1000, 100 * d.f1, color=color, zorder=2)
        point(ax, d.macs / 1000, 100 * d.f1, color, mark, size=5.5)
        for r in d.itertuples():
            dx, dy, ha = place[sensor, r.rate_hz]
            ax.annotate(f"{r.rate_hz} Hz", (r.macs / 1000, 100 * r.f1), (dx * u, dy * u), textcoords="offset points", fontsize=note(), color=legible(color), ha=ha)
    rate_axis(ax, [10, 20, 50, 100], "MACs per window (thousands)")
    ax.set(ylabel="Macro F1 (%)", xlim=(8.5, 160), ylim=(68, 86), yticks=[70, 75, 80, 85])
    ygrid(ax)
    ax.legend(handles=[key(SENSOR[s][1], SENSOR[s][2], line="-", label=SENSOR[s][0]) for s in ("FUSION", "ACC")], loc="lower right")


SHORT = {"rotation": "Rotation (°)", "noise": "Noise SD (%)", "bias": "Offset (%)", "missing": "Missing (%)", "jitter": "Timing error (±%)"}
LINES = [("ACC", 5), ("ACC", 20), ("FUSION", 5), ("FUSION", 20)]
DASH = {5: "-", 20: (0, (4, 2))}
DISTURB = {
    "rotation": ("Rotation (degrees)", 1),
    "noise": ("Noise SD (% of channel SD)", 100),
    "bias": ("Offset (% of channel SD)", 100),
    "missing": ("Missing samples (%)", 100),
    "jitter": ("Timing error (± % of 50 ms)", 100),
}


def disturbed(kind):
    d = table("extensions/robustness").query("precision == 'INT8' and kind == @kind")
    return d[d.axis == "mean"] if kind == "rotation" else d


def disturb(ax, kind):
    d = disturbed(kind)
    label, unit = DISTURB[kind]
    for k, (sensor, rate) in enumerate(LINES):
        _, color, mark = SENSOR[sensor]
        r = d[(d.sensor == sensor) & (d.rate_hz == rate)].sort_values("level")
        x = np.arange(5) + (k - 1.5) * 0.13
        y = 100 * np.r_[r.clean_f1.iloc[0], r.f1]
        ax.plot(x, y, color=color, ls=DASH[rate], lw=0.9 * scale(), zorder=2)
        interval(ax, x[1:], 100 * r.ci_low, 100 * r.ci_high, color, width=2.8)
        point(ax, x, y, color, mark, rate == 5, 4 if rate == 5 else 3.4)
    ax.set(xticks=range(5), xticklabels=["0"] + [f"{v * unit:g}" for v in r.level], xlabel=label, xlim=(-0.4, 4.4), ylim=(28, 90))
    ygrid(ax)


def losses(ax):
    """Change from the undisturbed score, every disturbance and level. Bold when its 95% interval excludes zero."""
    cmap = LinearSegmentedColormap.from_list("loss", [(0, "#fcf8f5"), (0.25, "#f8d9c8"), (0.5, "#eda08a"), (0.55, "#df8577"), (0.6, "#b5475a"), (1, "#4a1a3f")])
    norm, size, x0, ticks = plt.Normalize(0, 45), note() - 0.4 * scale(), 0, []
    for kind, (_, unit) in DISTURB.items():
        d = disturbed(kind).set_index(["sensor", "rate_hz", "level"])
        levels = sorted(d.index.unique("level"))
        for i, (sensor, rate) in enumerate(LINES):
            for j, v in enumerate(levels):
                r = d.loc[(sensor, rate, v)]
                loss = -100 * r.change
                ax.add_patch(Rectangle((x0 + j, i), 1, 1, color=cmap(norm(max(loss, 0))), lw=0))
                bold = r.change_low > 0 or r.change_high < 0
                text = f"{abs(loss):.1f}"
                text = text if text == "0.0" else ("\N{MINUS SIGN}" if loss > 0 else "+") + text
                ax.text(x0 + j + 0.5, i + 0.52, text, ha="center", va="center", fontsize=size, weight="bold" if bold else "normal",
                        color="white" if reads_white(cmap(norm(max(loss, 0)))) else INK if bold else "#5b6780")
        ax.vlines(x0 + np.arange(1, len(levels)), 0, 4, color="white", lw=0.8 * scale())
        ax.text(x0, -0.28, SHORT[kind], fontsize=note(), va="bottom")
        ticks += [(x0 + j + 0.5, f"{v * unit:g}") for j, v in enumerate(levels)]
        x0 += len(levels) + 0.35
    ax.hlines([1, 2, 3], 0, x0, color="white", lw=0.8 * scale())
    ax.set(xlim=(0, x0 - 0.35), ylim=(4, 0), xticks=[t[0] for t in ticks], xticklabels=[t[1] for t in ticks],
           yticks=np.arange(4) + 0.5, yticklabels=[f"{SENSOR[s][0]}, {h} Hz" for s, h in LINES])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def disturb_key():
    return [key(SENSOR[s][1], SENSOR[s][2], h == 5, DASH[h], f"{SENSOR[s][0]}, {h} Hz", 4) for s, h in LINES]


def windows(ax):
    w = table("extensions/windows").query("precision == 'INT8'")
    for sensor, dx in (("ACC", -0.11), ("FUSION", 0.11)):
        _, color, mark = SENSOR[sensor]
        r = w[w.sensor == sensor].sort_values("window_s")
        x = np.arange(len(r)) + dx
        ax.plot(x, 100 * r.f1, color=color, zorder=2)
        interval(ax, x, 100 * r.ci_low, 100 * r.ci_high, color)
        point(ax, x, 100 * r.f1, color, mark, size=4.5)
    ax.set(xticks=range(len(r)), xticklabels=r.window_s, xlabel="Window length (s), 5 Hz", ylim=(70, 90), yticks=range(70, 91, 5))
    ygrid(ax)

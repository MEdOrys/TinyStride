"""Poster panels, drawn at printed size (A1) from released tables."""

import numpy as np
import pandas as pd
from figures.gallery import ROOT, phone, rate_axis
from figures.schematic import strip, wave
from figures.style import ABOVE, ACTIVITY, GREY, INK, ORANGE, SENSOR, STYLE, TEAL, heat, letter, plt, ygrid

R = ROOT / "results"
WIDTH = 21.39
FIXED = "FUSION 5 Hz INT8"
K = 2.6  # print scale relative to a journal figure
BIG = STYLE | {k: STYLE[k] * K for k in STYLE if k.endswith(("width", "markersize", "major.size")) and not isinstance(STYLE[k], str)}
BIG |= {"font.size": 20, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18}
CAP = dict(capsize=5, elinewidth=2, capthick=2)


def row(n, ratios=None, height=3.36, left=0.05, wspace=0.27):
    fig, axes = plt.subplots(1, n, figsize=(WIDTH, height), gridspec_kw=dict(width_ratios=ratios))
    fig.subplots_adjust(left=left, right=0.995, bottom=0.235, top=0.86, wspace=wspace)
    return fig, axes


def letters(axes, first, dx=0.047, y=0.925):
    """Bold letters at one height, clear of the axis titles."""
    for i, ax in enumerate(axes):
        x = max(0, ax.get_position().x0 - (dx if np.isscalar(dx) else dx[i]))
        ax.figure.text(x, y, chr(ord(first) + i), fontsize=24, weight="bold")


def design():
    fig = plt.figure(figsize=(WIDTH, 3.2))
    strip(fig.add_axes([0, 0.01, 1, 0.98]), base=20, folds=True)
    return fig


def sampling():
    d = pd.read_csv(R / "validation/designs.csv").query("precision == 'INT8'")
    s = pd.read_csv(R / "summary.csv")
    u = 100 * pd.read_csv(R / "uci_har.csv").groupby(["precision", "rate_hz"]).test_macro_f1.agg(["mean", "min", "max"])
    fig, (a, b, c) = row(3, wspace=0.3)
    for k, (sensor, (label, color, mark)) in enumerate(SENSOR.items()):
        r = d[d.sensor == sensor].sort_values("rate_hz")
        y = 100 * r.oof_f1
        a.errorbar(r.rate_hz * 1.05 ** (k - 1), y, [y - 100 * r.ci_low, 100 * r.ci_high - y], color=color, marker=mark, label=label, **CAP)
    rate_axis(a, [2, 5, 10, 20])
    a.set(ylabel="Macro F1 (%)", ylim=(56, 89))
    ygrid(a)
    a.legend(ncols=3, **ABOVE | dict(columnspacing=0.7, handlelength=1.3, handletextpad=0.3))
    ref = s.query("sensor == 'FUSION' and precision == 'FP32' and rate_hz == 20").iloc[0]
    pick = s[s.selected].iloc[0]
    y, ticks = 0, []
    for key, title in (("macs", "MACs per window"), ("size_bytes", "Model file (bytes)")):
        b.text(0, y - 0.75, title, weight="bold", va="center")
        b.text(1.25, y - 0.75, f"−{1 - pick[key] / ref[key]:.1%}", weight="bold", color=TEAL, ha="right", va="center")
        for r, color in ((ref, GREY), (pick, TEAL)):
            b.barh(y, r[key] / ref[key], 0.66, color=color)
            b.text(r[key] / ref[key] + 0.02, y, f"{r[key]:,.0f}", va="center", fontsize=18)
            ticks.append((y, f"{r.rate_hz} Hz {r.precision}"))
            y += 0.9
        y += 1.0
    b.set(xlim=(0, 1.25), ylim=(y - 1.3, -1.2), xticks=[], yticks=[t[0] for t in ticks], yticklabels=[t[1] for t in ticks])
    b.spines[:].set_visible(False)
    b.tick_params(length=0)
    box = b.get_position()
    b.set_position([box.x0 + 0.035, box.y0 - 0.14, box.width - 0.035, box.height + 0.2])
    phone(c, u)
    c.set(ylabel="Macro F1 (%)", yticks=[84, 87, 90], ylim=(82, 92.5))
    letters((a, b, c), "a", (0.05, 0.07, 0.047))
    return fig


def wearers():
    f, h, p, g, cm = (pd.read_csv(R / f"validation/{n}.csv") for n in ("folds", "histogram", "participants", "gap", "confusion"))
    g = g[g.design == FIXED].iloc[0]
    fig, (a, b, c) = row(3, [1.1, 1, 1.05], wspace=0.27)
    x = np.r_[f.fold, 6.9]
    val, test = 100 * np.r_[f.fusion5_val, g.original_val], 100 * np.r_[f.fusion5_f1, g.original_test]
    a.vlines(x, val, test, color=GREY, lw=3)
    a.scatter(x, val, fc="white", ec=ORANGE, lw=2.8, s=150, zorder=3, label="Validation")
    a.scatter(x, test, color=TEAL, s=130, zorder=4, label="Test")
    a.axvline(6.05, color=GREY, lw=1.5, ls=(0, (3, 3)))
    for xi, v, t in zip(x, val, test):
        a.annotate(f"{v - t:+.1f}".replace("-", "−"), (xi, (v + t) / 2), (11, 0), textcoords="offset points", va="center", fontsize=18)
    a.set(xlim=(0.5, 7.85), ylim=(69, 96), xticks=x, xticklabels=[*f.fold.astype(str), "Original\nsplit"], ylabel="Macro F1 (%)")
    a.set_xlabel("Outer fold", x=0.36, labelpad=-17)
    a.legend(ncols=2, **ABOVE)
    d, q = h[h.design == FIXED], p[p.design == FIXED].iloc[0]
    b.axvspan(100 * q.q1, 100 * q.q3, color="#dfeeea", lw=0)
    b.bar(100 * d.low + 2.5, d.people, width=4.4, color=TEAL)
    b.axvline(100 * q["median"], color=INK, lw=2.4, ls=(0, (4, 2)))
    b.set(xlim=(20, 100), ylim=(0, 16.5), yticks=range(0, 17, 4), xlabel="Participant macro F1 (%)", ylabel="Participants")
    b.text(0, 1.045, f"Median {q['median']:.1%}, IQR {100 * q.q1:.1f}–{q.q3:.1%}", fontsize=18, transform=b.transAxes)
    names = list(ACTIVITY)
    m = cm[cm.design == FIXED].pivot(index="true", columns="predicted", values="windows").loc[names, names].to_numpy()
    short = ["Walk", "Jog", "Stairs", "Sit", "Stand"]
    heat(c, 100 * m / m.sum(1, keepdims=True), short, short, "{:.0f}", size=18)
    c.set(xlabel="Predicted (% of true windows)", ylabel="True activity")
    letters((a, b, c), "d", (0.05, 0.04, 0.052))
    return fig


def gyroscope():
    E = R / "extensions"
    g = pd.read_csv(E / "gyroscope.csv").query("precision == 'INT8'")
    act, f, t = (pd.read_csv(E / f"gyroscope_{n}.csv") for n in ("activities", "folds", "tradeoff"))
    fig, (a, b, c) = row(3, [1, 1.15, 1.05], wspace=0.25)
    err = lambda d: [100 * (d.delta - d.ci_low), 100 * (d.ci_high - d.delta)]
    a.axhline(0, color=INK, lw=1.5)
    for i, rate in enumerate(g.rate_hz):
        a.scatter(i + 0.2 + np.linspace(-0.08, 0.08, 5), 100 * f[f.rate_hz == rate].delta, s=50, color=GREY, lw=0, label=None if i else "Each fold")
    a.errorbar(np.arange(4) - 0.08, 100 * g.delta, yerr=err(g), fmt="o", ms=13, color=TEAL, label="Pooled, 95% CI", **CAP)
    a.set(xticks=range(4), xticklabels=g.rate_hz, xlabel="Sampling rate (Hz)", ylabel="Gain in F1 (pp)", xlim=(-0.5, 3.5), ylim=(-6, 7))
    a.legend(ncols=2, **ABOVE)
    b.axhline(0, color=INK, lw=1.5)
    for rate, color, mark, dx in ((5, ORANGE, "s", -0.14), (10, TEAL, "o", 0.14)):
        d = act[act.rate_hz == rate]
        b.errorbar(np.arange(5) + dx, 100 * d.delta, yerr=err(d), fmt=mark, color=color, label=f"{rate} Hz", **CAP)
    b.set(xticks=range(5), xticklabels=d.activity, ylabel="Gain in F1 (pp)", ylim=(-10, 13))
    b.legend(ncols=2, **ABOVE)
    place = {("ACC", 2): (14, -7), ("ACC", 5): (-50, 8), ("ACC", 10): (-22, -30), ("ACC", 20): (-20, -28),
             ("FUSION", 2): (14, -4), ("FUSION", 5): (-8, -36), ("FUSION", 10): (-22, 13), ("FUSION", 20): (-30, 12)}
    for sensor in ("ACC", "FUSION"):
        label, color, mark = SENSOR[sensor]
        d = t[t.sensor == sensor]
        c.plot(d.macs / 1000, 100 * d.f1, color=color, marker=mark, label=label)
        for r in d.itertuples():
            c.annotate(f"{r.rate_hz} Hz", (r.macs / 1000, 100 * r.f1), place[sensor, r.rate_hz], textcoords="offset points", fontsize=18, color=color)
    c.set(xlabel="MACs per window (thousands)", ylabel="Macro F1 (%)", xlim=(0, 135), ylim=(68, 87))
    c.legend(loc="lower right")
    letters((a, b, c), "g", (0.05, 0.045, 0.04))
    return fig


def robustness():
    d = pd.read_csv(R / "extensions/robustness.csv").query("precision == 'INT8'")
    d = d[(d.kind != "rotation") | (d.axis == "mean")]
    w = pd.read_csv(R / "extensions/windows.csv").query("precision == 'INT8'")
    fig, axes = row(4, height=3.62, wspace=0.2)
    fig.subplots_adjust(top=0.79, bottom=0.215)
    looks = [("ACC", 5, "-"), ("ACC", 20, (0, (4, 2))), ("FUSION", 5, "-"), ("FUSION", 20, (0, (4, 2)))]
    for ax, (kind, label, unit) in zip(axes, (("rotation", "Rotation (degrees)", 1), ("noise", "Noise SD (% of channel SD)", 100), ("bias", "Offset (% of channel SD)", 100))):
        for k, (sensor, rate, dash) in enumerate(looks):
            name, color, mark = SENSOR[sensor]
            r = d[(d.kind == kind) & (d.sensor == sensor) & (d.rate_hz == rate)].sort_values("level")
            x = np.arange(5) + (k - 1.5) * 0.08
            ax.plot(x, 100 * np.r_[r.clean_f1.iloc[0], r.f1], color=color, ls=dash, marker=mark, mfc="white" if rate == 20 else color, mew=2, ms=9, label=f"{name}, {rate} Hz")
            ax.vlines(x[1:], 100 * r.ci_low, 100 * r.ci_high, color=color, lw=1.8)
        ax.set(xticks=range(5), xticklabels=["0"] + [f"{v * unit:g}" for v in r.level], xlabel=label, ylim=(28, 90))
        ygrid(ax)
    axes[0].set_ylabel("Macro F1 (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), columnspacing=2)
    for sensor, dx in (("ACC", -0.07), ("FUSION", 0.07)):
        _, color, mark = SENSOR[sensor]
        r = w[w.sensor == sensor].sort_values("window_s")
        axes[3].errorbar(np.arange(5) + dx, 100 * r.f1, yerr=[100 * (r.f1 - r.ci_low), 100 * (r.ci_high - r.f1)], color=color, marker=mark, **CAP)
    axes[3].set(xticks=range(5), xticklabels=r.window_s, xlabel="Window length (s), 5 Hz", ylim=(70, 90))
    ygrid(axes[3])
    letters(axes, "j", (0.05, 0.04, 0.04, 0.04), 0.84)
    return fig


def motif():
    """Header ornament: one schematic trace sampled at four rates."""
    fig = plt.figure(figsize=(7.4, 3.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    t = np.linspace(0, 3, 400)
    for i, rate in enumerate((20, 10, 5, 2)):
        ax.plot(t, 0.8 * wave(t) - 2.1 * i, color="#3a5a66", lw=2.4)
        s = np.arange(0, 3 + 1e-9, 1 / rate)
        ax.scatter(s, 0.8 * wave(s) - 2.1 * i, s=38 if rate == 20 else 75, color="#83d8c5", lw=0, zorder=3)
        ax.text(-0.12, -2.1 * i, f"{rate} Hz", color="#a5bfc4", fontsize=19, ha="right", va="center")
    ax.set(xlim=(-0.6, 3.05), ylim=(-7.3, 1.1))
    return fig


ALL = dict(motif=motif, design=design, sampling=sampling, wearers=wearers, gyroscope=gyroscope, robustness=robustness)


def draw(folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    with plt.rc_context(BIG):
        for name, make in ALL.items():
            fig = make()
            out[name] = (folder / f"{name}.png", fig.get_size_inches())
            fig.savefig(out[name][0], dpi=300, transparent=name in ("motif", "design"))
            plt.close(fig)
    return out

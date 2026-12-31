"""Poster panels, drawn at printed size (A1) with the same code as the study figures."""

from figures import panels as P
from figures.schematic import strip, wave
from figures.style import ACTIVITY, STYLE, heat, plt

import numpy as np

R, FIXED = P.R, P.FIXED
WIDTH = 21.39
K = 2.6  # print scale relative to a journal figure
BIG = STYLE | {k: STYLE[k] * K for k in STYLE if k.endswith(("width", "markersize", "major.size")) and not isinstance(STYLE[k], str)}
BIG |= {"font.size": 20, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18, "lines.markersize": 7.6}


def row(n, ratios=None, height=3.42, wspace=0.27):
    fig, axes = plt.subplots(1, n, figsize=(WIDTH, height), gridspec_kw=dict(width_ratios=ratios))
    fig.subplots_adjust(left=0.05, right=0.995, bottom=0.23, top=0.85, wspace=wspace)
    return fig, axes


def letters(axes, first, dx, y=0.915):
    """Bold letters at one height, clear of the axis titles."""
    for i, ax in enumerate(axes):
        ax.figure.text(max(0, ax.get_position().x0 - dx[i]), y, chr(ord(first) + i), fontsize=24, weight="bold")


def design():
    fig = plt.figure(figsize=(WIDTH, 3.2))
    strip(fig.add_axes([0, 0.01, 1, 0.98]), base=20, folds=True)
    return fig


def sampling():
    fig, (a, b, c) = row(3, wspace=0.3)
    P.rates(a, P.table("validation/designs").query("precision == 'INT8'"), "oof_f1", direct=False)
    a.set(ylabel="Macro F1 (%)", ylim=(56, 89))
    P.cost(b)
    box = b.get_position()
    b.set_position([box.x0 + 0.035, box.y0 - 0.14, box.width - 0.035, box.height + 0.2])
    P.phone(c)
    c.set(yticks=[84, 87, 90], ylim=(82, 92.5))
    letters((a, b, c), "a", (0.05, 0.07, 0.047))
    return fig


def wearers():
    fig, (a, b, c) = row(3, [1.1, 1, 1.05])
    P.folds(a)
    P.people(b)
    b.texts[-1].set_text(b.texts[-1].get_text().replace(" (dashed)", "").replace(" (shaded)", ""))
    names, cm = list(ACTIVITY), P.table("validation/confusion")
    m = cm[cm.design == FIXED].pivot(index="true", columns="predicted", values="windows").loc[names, names].to_numpy()
    short = ["Walk", "Jog", "Stairs", "Sit", "Stand"]
    heat(c, 100 * m / m.sum(1, keepdims=True), short, short, "{:.0f}", size=18)
    c.set(xlabel="Predicted (% of true windows)", ylabel="True activity")
    letters((a, b, c), "d", (0.05, 0.04, 0.052))
    return fig


def gyroscope():
    fig, (a, b, c) = row(3, [1, 1.15, 1.05], wspace=0.25)
    P.gain(a)
    P.gain_by_activity(b)
    P.tradeoff(c)
    a.set_ylabel("Gain in F1 (pp)")
    letters((a, b, c), "g", (0.05, 0.045, 0.04))
    return fig


def robustness():
    """The legend sits beside the section title, so this panel row starts higher on the page."""
    fig, axes = row(4, height=3.9, wspace=0.2)
    fig.subplots_adjust(top=0.79, bottom=0.2)
    for ax, kind in zip(axes, ("rotation", "noise", "bias")):
        P.disturb(ax, kind)
    P.windows(axes[3])
    axes[0].set_ylabel("Macro F1 (%)")
    fig.legend(handles=P.disturb_key(), ncols=4, loc="upper right", bbox_to_anchor=(1.0, 1.03), columnspacing=0.7, handlelength=1.7, handletextpad=0.3, fontsize=16.5)
    letters(axes, "j", (0.05, 0.04, 0.04, 0.04), 0.795)
    return fig


def motif():
    """Header picture: one schematic trace sampled at four rates."""
    fig = plt.figure(figsize=(9.2, 3.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    t = np.linspace(0, 4, 500)
    for i, rate in enumerate((20, 10, 5, 2)):
        ax.plot(t, 0.8 * wave(t) - 2.1 * i, color="#3d5f6d", lw=2.4)
        s = np.arange(0, 4 + 1e-9, 1 / rate)
        ax.scatter(s, 0.8 * wave(s) - 2.1 * i, s=38 if rate == 20 else 80, color="#83d8c5", lw=0, zorder=3)
        ax.text(-0.12, -2.1 * i, f"{rate} Hz", color="#a9c0c8", fontsize=19, ha="right", va="center")
    ax.set(xlim=(-0.62, 4.05), ylim=(-7.3, 1.1))
    return fig


ALL = dict(motif=motif, design=design, sampling=sampling, wearers=wearers, gyroscope=gyroscope, robustness=robustness)


def draw(folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    with plt.rc_context(BIG):
        for name, make in ALL.items():
            fig = make()
            out[name] = (folder / f"{name}.png", fig.get_size_inches())
            fig.savefig(out[name][0], dpi=300, transparent=name in ("motif", "design", "robustness"))
            plt.close(fig)
    return out

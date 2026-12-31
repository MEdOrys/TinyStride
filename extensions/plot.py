"""Figures for the gyroscope and robustness studies, from released tables only."""

from figures import panels as P
from figures.style import STYLE, letter, plt
from validation.protocol import ROOT


def gyroscope():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.16, top=0.81, wspace=0.44)
    P.gain(axes[0])
    P.gain_by_activity(axes[1])
    P.tradeoff(axes[2])
    axes[2].set_ylabel("Pooled macro F1, INT8 (%)")
    titles = ("Gain by sampling rate", "Gain by activity", "Accuracy against computation")
    for ax, name, dx, title in zip(axes, "abc", (-0.2, -0.31, -0.2), titles):
        letter(ax, name, dx, 1.14, title)
    return fig


def robustness():
    fig = plt.figure(figsize=(7.0, 4.5))
    top = fig.add_gridspec(1, 3, left=0.065, right=0.99, bottom=0.5, top=0.875, wspace=0.24)
    a, b, c = (fig.add_subplot(cell) for cell in top)
    P.disturb(a, "rotation")
    P.disturb(b, "noise")
    P.windows(c)
    a.set_ylabel("Pooled macro F1, INT8 (%)")
    fig.legend(handles=P.disturb_key(), ncols=4, loc="upper left", bbox_to_anchor=(0.052, 1.005), columnspacing=1.8, handlelength=2.4)
    for ax, name, title in zip((a, b, c), "abc", ("Watch angle", "Sensor noise", "Window length, retrained")):
        letter(ax, name, -0.15, 1.08, title)
    d = fig.add_axes([0.165, 0.055, 0.825, 0.245])
    P.losses(d)
    letter(d, "d", -0.185, 1.29, "Change in macro F1 (pp) under every disturbance")
    return fig


def plot():
    with plt.rc_context(STYLE):
        figs = {"gyroscope": gyroscope(), "robustness": robustness()}
        for name, fig in figs.items():
            fig.savefig(ROOT / f"docs/assets/{name}.png", dpi=400)
    return figs


if __name__ == "__main__":
    plot()

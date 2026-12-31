"""Figures for the gyroscope and robustness studies, from released tables only."""

from figures import panels as P
from figures.style import STYLE, letter, plt
from validation.protocol import ROOT


def gyroscope():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw=dict(width_ratios=[1, 1.2, 1.05]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.16, top=0.83, wspace=0.34)
    P.gain(axes[0])
    P.gain_by_activity(axes[1])
    P.tradeoff(axes[2])
    axes[2].set_ylabel("Pooled macro F1, INT8 (%)")
    axes[1].tick_params(axis="x", labelsize=6.8)
    for ax, name in zip(axes, "abc"):
        letter(ax, name, -0.22, 1.13)
    return fig


def robustness():
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.095, top=0.88, wspace=0.26, hspace=0.5)
    for ax, kind in zip(axes.flat, P.DISTURB):
        P.disturb(ax, kind)
    P.windows(axes[1, 2])
    for ax in axes[:, 0]:
        ax.set_ylabel("Pooled macro F1, INT8 (%)")
    fig.legend(handles=P.disturb_key(), ncols=4, loc="upper left", bbox_to_anchor=(0.055, 1.0), columnspacing=1.8, handlelength=2.4)
    for ax, name in zip(axes.flat, "abcdef"):
        letter(ax, name, -0.17, 1.07)
    return fig


def plot():
    with plt.rc_context(STYLE):
        figs = {"gyroscope": gyroscope(), "robustness": robustness()}
        for name, fig in figs.items():
            fig.savefig(ROOT / f"docs/assets/{name}.png", dpi=400)
    return figs


if __name__ == "__main__":
    plot()

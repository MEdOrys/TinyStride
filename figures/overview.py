"""README figure of study 1, in light and dark, from the released summary table.

python -m figures.overview
"""

import pandas as pd
from .gallery import ROOT
from .panels import cost, rates
from .style import SENSOR, STYLE, letter, plt

THEMES = {
    "overview.png": dict(paper="white", ink="#1f2a44", rule="#e4e8f0", grey="#cfd7e5", FUSION="#3c5488", ACC="#e64b35", GYRO="#2f9ebe"),
    "overview-dark.png": dict(paper="#0d1117", ink="#e8edf6", rule="#262f42", grey="#33405f", FUSION="#93a9e0", ACC="#ff8a73", GYRO="#67cbe2"),
}


def draw(c):
    data = pd.read_csv(ROOT / "results/summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.75), facecolor=c["paper"], gridspec_kw=dict(width_ratios=[1.25, 1]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.15, top=0.87, wspace=0.62)
    for ax in (a, b):
        ax.set_facecolor(c["paper"])
    look = {k: (name, c[k], mark) for k, (name, _, mark) in SENSOR.items()}
    a.set_ylim(51, 93)
    rates(a, data[data.precision == "FP32"], "test_f1", look=look)
    a.grid(axis="y", color=c["rule"], lw=0.5)
    a.set_ylabel("Test macro F1 (%)")
    cost(b, c["ink"], c["grey"], c["FUSION"])
    letter(a, "a", -0.135, 1.07, "Recognition by sampling rate")
    letter(b, "b", -0.11, 1.07, "Cost of the reference and the selected design")
    return fig


def main():
    for name, c in THEMES.items():
        ink = {k: c["ink"] for k in ("text.color", "axes.labelcolor", "axes.edgecolor", "xtick.color", "ytick.color")}
        with plt.rc_context(STYLE | ink):
            fig = draw(c)
            fig.savefig(ROOT / "docs/assets" / name, dpi=400, facecolor=c["paper"])
            plt.close(fig)


if __name__ == "__main__":
    main()

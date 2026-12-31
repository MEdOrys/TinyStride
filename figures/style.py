"""One visual language for every figure: small sans type, thin rules, no boxes, bold lower-case letters.

Navy, vermilion and cyan always name a sensor input. They are based on the Nature Publishing Group
series of the ggsci package. Cyan is deepened so that marks stay visible on white. Activities have their own colours.
Validation is an open mark and test a filled one. A gain is filled when its 95% interval excludes zero.
Intervals are wide translucent bars, so several can overlap and stay readable.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from pathlib import Path

# Arial, or the bundled Liberation Sans, which has the same letter widths.
for font in (Path(__file__).resolve().parent / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(font)

INK, NAVY, RED, CYAN, GREY = "#1f2a44", "#3c5488", "#e64b35", "#2f9ebe", "#8e99ae"
RULE, PALE = "#e4e8f0", "#eef2f8"
SENSOR = {
    "FUSION": ("Both sensors", NAVY, "o"),
    "ACC": ("Accelerometer", RED, "s"),
    "GYRO": ("Gyroscope", CYAN, "^"),
}
ACTIVITY = {
    "Walking": ("#00a087", "o"),
    "Jogging": ("#d6922b", "s"),
    "Stairs": (INK, "^"),
    "Sitting": ("#9a6fb0", "D"),
    "Standing": ("#7e6148", "v"),
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.cal": "Liberation Sans",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.5,
    "axes.titlelocation": "left",
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.2,
    "lines.solid_capstyle": "round",
    "lines.markersize": 4,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
}
ABOVE = dict(loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.2)


def scale():
    """Size of the current figure type relative to a journal figure. Posters pass a larger font size."""
    return plt.rcParams["font.size"] / STYLE["font.size"]


def letter(ax, text, dx=-0.16, dy=1.1, title=None):
    """Bold panel letter, with an optional plain title that names what is shown."""
    size = plt.rcParams["font.size"]
    ax.text(dx, dy, text, fontsize=size + 1.5, weight="bold", transform=ax.transAxes)
    if title:
        ax.annotate(title, (dx, dy), (1.75 * size, 0), xycoords="axes fraction", textcoords="offset points", fontsize=size + 0.5)


def ygrid(ax):
    """Light rules replace the vertical axis line."""
    ax.grid(axis="y", color=RULE, lw=0.5 * scale())
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def xgrid(ax):
    """The same for panels with horizontal values."""
    ax.grid(axis="x", color=RULE, lw=0.5 * scale())
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def luminance(color):
    r, g, b = (v / 12.92 if v <= 0.04 else ((v + 0.055) / 1.055) ** 2.4 for v in matplotlib.colors.to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def reads_white(color):
    """Whether white is clearer than ink on this colour."""
    return luminance(color) < 0.229


def legible(color, paper="white"):
    """The same hue, darkened on white paper until text reaches a contrast of 4.5 to 1."""
    c = np.array(matplotlib.colors.to_rgb(color))
    while luminance(paper) > 0.5 and (luminance(paper) + 0.05) / (luminance(c) + 0.05) < 4.5:
        c = c * 0.97
    return tuple(c)


def heat(ax, m, rows, cols, fmt="{:.0f}", cmap=None, vmin=0, vmax=100, size=None):
    """A labelled matrix. Each number takes whichever of ink and white reads better on its cell."""
    cmap = cmap or matplotlib.colors.LinearSegmentedColormap.from_list("navy", [(0, "#f5f7fb"), (0.45, "#aab9da"), (0.52, "#8799c6"), (0.56, "#5f75a8"), (0.75, NAVY), (1, "#1b2947")])
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(len(m)):
        for j in range(len(m[0])):
            dark = reads_white(cmap(im.norm(m[i][j])))
            ax.text(j, i, fmt.format(m[i][j]), ha="center", va="center", color="white" if dark else INK,
                    fontsize=size or plt.rcParams["xtick.labelsize"])
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)), yticklabels=rows)
    ax.set_xticks(np.arange(1, len(cols)) - 0.5, minor=True)
    ax.set_yticks(np.arange(1, len(rows)) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=0.8 * scale())
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0)
    return im

"""One visual language for every figure: small sans type, thin rules, no boxes, bold lower-case letters."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, TEAL, ORANGE, INDIGO, GREY = "#1b2a33", "#00786b", "#b4501e", "#4a5a8c", "#8a979e"
OCHRE, RULE = "#b08a2e", "#e3e9eb"
SENSOR = {
    "FUSION": ("Both sensors", TEAL, "o"),
    "ACC": ("Accelerometer", ORANGE, "s"),
    "GYRO": ("Gyroscope", INDIGO, "^"),
}
ACTIVITY = {
    "Walking": (TEAL, "o"),
    "Jogging": (ORANGE, "s"),
    "Stairs": (INDIGO, "^"),
    "Sitting": (OCHRE, "D"),
    "Standing": ("#6c757b", "v"),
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
    "lines.linewidth": 1.1,
    "lines.markersize": 4,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
}
ABOVE = dict(loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.2)


def letter(ax, text, dx=-0.16, dy=1.1):
    ax.text(dx, dy, text, fontsize=plt.rcParams["font.size"] + 1.5, weight="bold", transform=ax.transAxes)


def ygrid(ax):
    ax.grid(axis="y", color=RULE, lw=0.5)


def heat(ax, m, rows, cols, fmt="{:.0f}", cmap=None, vmin=0, vmax=100, size=None, cut=0.42):
    """A labelled matrix. Text switches to white on dark cells."""
    cmap = cmap or matplotlib.colors.LinearSegmentedColormap.from_list("teal", ["#f4f8f7", "#8cc4ba", TEAL, "#073f3c"])
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(len(m)):
        for j in range(len(m[0])):
            dark = im.norm(m[i][j]) > cut
            ax.text(j, i, fmt.format(m[i][j]), ha="center", va="center", color="white" if dark else INK,
                    fontsize=size or plt.rcParams["xtick.labelsize"])
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)), yticklabels=rows)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return im

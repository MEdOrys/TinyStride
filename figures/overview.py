"""README figure of study 1, in light and dark, from the released summary table.

python -m figures.overview
"""

import pandas as pd
from .gallery import ROOT, rate_axis
from .style import ABOVE, STYLE, letter, plt

THEMES = {
    "overview.png": dict(paper="white", ink="#1b2a33", rule="#e3e9eb", grey="#8a979e", FUSION="#00786b", ACC="#b4501e", GYRO="#4a5a8c"),
    "overview-dark.png": dict(paper="#0d1117", ink="#e6eff0", rule="#26323a", grey="#6f828c", FUSION="#4cc3b1", ACC="#f2915f", GYRO="#9aaae0"),
}


def draw(c):
    data = pd.read_csv(ROOT / "results/summary.csv")
    ref = data.query("sensor == 'FUSION' and precision == 'FP32' and rate_hz == 20").iloc[0]
    pick = data[data.selected].iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), facecolor=c["paper"], gridspec_kw=dict(width_ratios=[1.12, 1]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.15, top=0.83, wspace=0.42)
    for ax in (a, b):
        ax.set_facecolor(c["paper"])
    for sensor, label, mark in (("FUSION", "Both sensors", "o"), ("ACC", "Accelerometer", "s"), ("GYRO", "Gyroscope", "^")):
        d = data[(data.sensor == sensor) & (data.precision == "FP32")].sort_values("rate_hz")
        a.plot(d.rate_hz, 100 * d.test_f1, color=c[sensor], marker=mark, label=label)
    rate_axis(a, [2, 5, 10, 20])
    a.grid(axis="y", color=c["rule"], lw=0.5)
    a.set(ylabel="Test macro F1 (%)", ylim=(59, 85))
    a.legend(ncols=3, **ABOVE)
    letter(a, "a", -0.14, 1.14)
    letter(b, "b", -0.36, 1.14)
    y = 0
    ticks = []
    for key, title in (("macs", "MACs per window"), ("size_bytes", "Model file (bytes)")):
        b.text(0, y - 0.72, title, weight="bold")
        b.text(1.22, y - 0.72, f"−{1 - pick[key] / ref[key]:.1%}", color=c["FUSION"], weight="bold", ha="right")
        for r, color in ((ref, c["grey"]), (pick, c["FUSION"])):
            b.barh(y, r[key] / ref[key], 0.62, color=color)
            b.text(r[key] / ref[key] + 0.02, y, f"{r[key]:,.0f}", va="center", fontsize=7)
            ticks.append((y, f"{r.rate_hz} Hz {r.precision}"))
            y += 0.9
        y += 1.1
    b.set(xlim=(0, 1.22), ylim=(y - 1.45, -1.1), xticks=[], yticks=[t[0] for t in ticks], yticklabels=[t[1] for t in ticks])
    b.spines[:].set_visible(False)
    b.tick_params(length=0)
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

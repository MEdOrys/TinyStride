"""Draw the ten figures of study 1 from released tables. Two of them need the raw recordings.

python -m figures.gallery
"""

import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullLocator
from scipy.signal import welch
from src import preprocessing as pp
from .panels import interval, key, name_ends, phone, point, rate_axis, rates as rate_panel, sure
from .schematic import strip
from .style import ABOVE, ACTIVITY, GREY, INK, PALE, RULE, SENSOR, STYLE, NAVY, heat, legible, letter, plt, xgrid, ygrid

ROOT = Path(__file__).resolve().parents[1]
AXES = {"acc": ("#8e1f12", "#e64b35", "#f4ab9c"), "gyro": ("#124f63", "#2f9ebe", "#97d3e3")}


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=400)
    plt.close(fig)


def workflow(out):
    fig = plt.figure(figsize=(7.0, 2.1))
    strip(fig.add_axes([0.01, 0.02, 0.98, 0.95]))
    save(fig, out, "fig1_framework")


def example(segments, names, train):
    """First training participant with a usable recording of every activity."""
    for s in train:
        got = {}
        for subj, lab, seg in segments:
            if subj == s and len(seg) >= 400 and lab not in got:
                got[lab] = seg
        if len(got) == len(names):
            return got
    raise ValueError("no participant has every activity")


def signals(got, names, out):
    fig, axs = plt.subplots(len(names), 2, figsize=(7.0, 5.0), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.08, top=0.9, wspace=0.13, hspace=0.2)
    t = np.arange(200) / 20
    for j, (kind, title) in enumerate((("acc", "Acceleration (m/s²)"), ("gyro", "Angular velocity (rad/s)"))):
        for i, n in enumerate(names):
            ax = axs[i, j]
            ax.axhline(0, color=RULE, lw=0.6, zorder=0)
            for c, (axis, color) in enumerate(zip("xyz", AXES[kind])):
                ax.plot(t, got[i][100:300, 3 * j + c], lw=0.95, color=color, label=axis)
            ax.set_xlim(0, 10)
            if i < len(names) - 1:
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", length=0)
        top = axs[0, j]
        top.text(0, 1.2, title, transform=top.transAxes, weight="bold")
        top.legend(loc="lower right", bbox_to_anchor=(1.0, 1.08), ncols=3, borderaxespad=0, handlelength=1.4)
        axs[-1, j].set_xlabel("Time (s)")
        letter(top, "ab"[j], -0.1, 1.2)
    for i, n in enumerate(names):
        axs[i, 0].text(-0.31, 0.5, n, transform=axs[i, 0].transAxes, va="center")
    save(fig, out, "fig2_raw_signals")


def spectrum(segments, names, train, out):
    """Acceleration-magnitude spectrum: mean over training participants, by activity."""
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.145, top=0.78)
    for i, n in enumerate(names):
        per = {}
        for s, lab, seg in segments:
            if lab == i and s in train and len(seg) >= 200:
                f, p = welch(np.linalg.norm(seg[:, :3], axis=1), 20, nperseg=200)
                per.setdefault(s, []).append(p)
        color, mark = ACTIVITY[n]
        ax.semilogy(f[1:], np.mean([np.mean(v, 0) for v in per.values()], 0)[1:], color=color, marker=mark, markevery=(4 * i, 24), ms=3.8, mec="white", mew=0.4, label=n)
    for r in (10, 5, 2):
        ax.axvline(r / 2, color=GREY, lw=0.7, ls=(0, (3, 3)), zorder=0)
        ax.text(r / 2, 1.015, f"{r} Hz", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color="#56637d")
    ax.text(10, 1.015, "Nyquist limits (dashed)", transform=ax.get_xaxis_transform(), ha="right", fontsize=7, color="#56637d")
    ax.set(xlabel="Frequency (Hz)", ylabel="Power density ((m/s²)²/Hz)", xlim=(0, 10))
    ax.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.07), ncols=3)
    save(fig, out, "fig3_spectrum")


def baseline(res, out):
    b, m = pd.read_csv(res / "baselines.csv"), pd.read_csv(res / "metrics.csv")
    cnn = m[(m.sensor == "FUSION") & (m.rate_hz == m.rate_hz.max()) & (m.precision == "FP32")].assign(model="1D CNN")
    d = pd.concat([b, cnn])
    order = {"Logistic Regression": "Logistic regression", "Random Forest": "Random forest", "MLP": "MLP", "1D CNN": "1D CNN"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.97, bottom=0.2, top=0.87, wspace=0.12)
    for i, n in enumerate(order):
        g = d[d.model == n]
        c = NAVY if n == "1D CNN" else GREY
        axs[0].scatter(100 * g.test_macro_f1, i + np.linspace(-0.13, 0.13, len(g)), s=14, color=c, lw=0)
        axs[0].plot([100 * g.test_macro_f1.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.1)
        kib = g.size_bytes.mean() / 1024
        axs[1].plot([1, kib], [i, i], color=c, lw=1)
        axs[1].scatter(kib, i, s=26, color=c, lw=0, zorder=3)
        axs[1].annotate(f"{kib:,.0f}" if kib >= 10 else f"{kib:.1f}", (kib, i), (6, 0), textcoords="offset points", va="center", fontsize=7)
    axs[0].set(yticks=range(4), yticklabels=order.values(), xlabel="Test macro F1 (%), three seeds and mean", ylim=(3.5, -0.5))
    axs[1].set(xscale="log", xlabel="Saved model size (KiB, log scale)", xlim=(1, 1.4e5))
    axs[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axs[1].xaxis.set_minor_locator(NullLocator())
    axs[0].margins(x=0.08)
    for ax in axs:
        xgrid(ax)
    letter(axs[0], "a", -0.345, 1.05, "Test score")
    letter(axs[1], "b", -0.05, 1.05, "Saved model size")
    save(fig, out, "fig4_baselines")


def rates(s, names, out):
    d = s[(s.sensor == "FUSION") & (s.precision == "FP32")].sort_values("rate_hz")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    fig.subplots_adjust(left=0.07, right=0.885, bottom=0.15, top=0.9, wspace=0.52)
    ends = []
    for n in names:
        color, mark = ACTIVITY[n]
        axs[0].plot(d.rate_hz, 100 * d[f"f1_{n}"], color=color)
        point(axs[0], d.rate_hz, 100 * d[f"f1_{n}"], color, mark)
        ends.append((100 * d[f"f1_{n}"].iloc[-1], n, color))
    rate_axis(axs[0], d.rate_hz)
    ygrid(axs[0])
    axs[0].set_ylabel("Test F1, both sensors (%)")
    name_ends(axs[0], ends)
    rate_panel(axs[1], s[s.precision == "FP32"], "test_f1")
    axs[1].set_ylabel("Test macro F1 (%)")
    for ax, l, title in zip(axs, "ab", ("By activity, both sensors", "By sensor input, all activities")):
        letter(ax, l, -0.17, 1.06, title)
    save(fig, out, "fig5_sampling_rate")


def heatmap(s, out):
    p = 100 * s[s.precision == "FP32"].pivot(index="sensor", columns="rate_hz", values="test_f1").loc[list(SENSOR)]
    fig, ax = plt.subplots(figsize=(3.5, 1.85))
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.2, top=0.87)
    heat(ax, p.to_numpy(), [SENSOR[k][0] for k in p.index], list(p), "{:.1f}", vmin=55, vmax=90)
    ax.set_xlabel("Sampling rate (Hz)")
    ax.set_title("Test macro F1 (%), FP32", pad=5)
    save(fig, out, "fig6_sensor_heatmap")


def quant(s, contrasts, out):
    c = contrasts[contrasts.contrast == "INT8 vs FP32"].copy()
    c["key"] = [ast.literal_eval(a) for a in c.a]
    c["order"] = [list(SENSOR).index(k[0]) * 100 + k[1] for k in c.key]
    c = c.sort_values("order")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.14, top=0.85, wspace=0.55)
    g = s.groupby("precision")[["size_bytes", "weight_bytes"]].mean().loc[["FP32", "FP16", "INT8"]] / 1024
    rest = g.size_bytes - g.weight_bytes
    axs[0].bar(range(3), g.weight_bytes, 0.58, color=NAVY, label="Weights")
    axs[0].bar(range(3), rest, 0.58, bottom=g.weight_bytes, color="#cfd7e5", label="Rest of file")
    for i, (w, t) in enumerate(zip(g.weight_bytes, g.size_bytes)):
        axs[0].text(i, w / 2, f"{w:.1f}", ha="center", va="center", color="white", fontsize=7)
        axs[0].text(i, t + 0.3, f"{t:.1f}", ha="center", fontsize=7)
    axs[0].set(xticks=range(3), xticklabels=g.index, ylabel="Storage (KiB)", ylim=(0, 17))
    ygrid(axs[0])
    axs[0].legend(ncols=2, **ABOVE)
    n = len(c) // 3  # rates per sensor
    y = np.arange(len(c)) + np.repeat(np.arange(3), n) * 0.7
    for yi, r in zip(y, c.itertuples()):
        lab, col, mk = SENSOR[r.key[0]]
        interval(axs[1], yi, 100 * r.ci_low, 100 * r.ci_high, col, vertical=False)
        point(axs[1], 100 * r.f1_difference, yi, col, mk, filled=sure(r))
    for k, (lab, col, _) in enumerate(SENSOR.values()):
        axs[1].text(-0.2, y[n * k:n * (k + 1)].mean(), lab, transform=axs[1].get_yaxis_transform(), color=legible(col), weight="bold", ha="right", va="center", fontsize=7)
    axs[1].axvline(0, color=INK, lw=0.6, zorder=0)
    axs[1].set(yticks=y, yticklabels=[f"{k[1]} Hz" for k in c.key], xlabel="Change in macro F1, INT8 minus FP32 (pp)", ylim=(y[-1] + 0.7, -0.7))
    xgrid(axs[1])
    letter(axs[0], "a", -0.16, 1.12, "Storage")
    letter(axs[1], "b", -0.56, 1.12, "Effect of INT8 conversion")
    save(fig, out, "fig7_quantization")


def confusions(m, s, names, out):
    q = s[s.selected].iloc[0] if s.selected.any() else None
    pick = [("FUSION", m.rate_hz.max(), "FP32")] + ([(q.sensor, q.rate_hz, q.precision)] if q is not None else [])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.15, top=0.88, wspace=0.09)
    for ax, (sn, r, p), l in zip(axs, pick, "ab"):
        d = m[(m.sensor == sn) & (m.rate_hz == r) & (m.precision == p)]
        cm = (sum(np.array(json.loads(v)) for v in d.test_confusion) if "test_confusion" in d
              else sum(np.array(json.loads(v)).sum(0) for v in d.test_cms))
        heat(ax, 100 * cm / cm.sum(1, keepdims=True), names, names, "{:.1f}")
        ax.set_xlabel("Predicted activity (% of true windows)")
        ax.set_title(f"{SENSOR[sn][0]}, {r} Hz, {p}", pad=5)
        letter(ax, l, -0.19 if l == "a" else -0.05, 1.06)
    axs[0].set_ylabel("True activity")
    save(fig, out, "fig8_confusion")


def pareto(s, limits, out):
    """The three formats of a design share its MACs. File size barely depends on rate, so it gets its own panel."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.13, top=0.8, wspace=0.07)
    for ax, col, unit in ((a, "macs", 1e3), (b, "size_bytes", 1024)):
        for r in s.sort_values("pareto").itertuples():
            _, color, mark = SENSOR[r.sensor]
            ax.plot(getattr(r, col) / unit, 100 * r.val_f1, marker=mark, ms=5.2, mfc=color, mec=INK if r.pareto else "white", mew=1.1 if r.pareto else 0.4, zorder=4 if r.pareto else 3)
        for r in s[s.selected].itertuples():
            ax.plot(getattr(r, col) / unit, 100 * r.val_f1, marker="o", ms=12, mfc="none", mec=INK, mew=1.4, zorder=5)
        ygrid(ax)
    for sensor, (_, color, _) in SENSOR.items():
        d = s[(s.sensor == sensor) & (s.precision == "INT8")].sort_values("rate_hz")
        a.plot(d.macs / 1e3, 100 * d.val_f1, color=color, lw=0.9, zorder=1)
        if sensor != "ACC":
            for r in d.itertuples():
                last = sensor == "GYRO" and r.macs > 9e4  # clear of the MAC limit
                a.annotate(f"{r.rate_hz} Hz", (r.macs / 1e3, 100 * r.val_f1), (6, -3) if last else (0, 8), textcoords="offset points", ha="left" if last else "center", fontsize=7, color=legible(color))
    rate_axis(a, [10, 20, 50, 100], "MACs per window (thousands)")
    top = 100
    a.set(ylabel="Validation macro F1 (%)", xlim=(9, 150), ylim=(60, top))
    ref = s[(s.sensor == "FUSION") & (s.rate_hz == s.rate_hz.max()) & (s.precision == "FP32")].val_f1
    floor, lim = 100 * (ref.iloc[0] - limits["max_f1_drop"]), limits["max_macs"] / 1e3
    a.add_patch(Rectangle((9, floor), lim - 9, top - floor, color=PALE, lw=0, zorder=0))
    a.axvline(lim, color=GREY, ls=(0, (3, 3)), lw=0.8, zorder=0)
    for ax in (a, b):
        ax.axhline(floor, color=GREY, ls=(0, (3, 3)), lw=0.8, zorder=0)
    size = s.groupby("precision").size_bytes.agg(["min", "max"]).mean(axis=1) / 1024
    for p, x in size.items():
        b.text(x, 1.02, p, transform=b.get_xaxis_transform(), ha="center", fontsize=7, color="#56637d")
    b.set(xlabel=f"Model file (KiB). The limit is {limits['max_size_kb']:g} KiB", xlim=(8, 16), xticks=range(8, 17, 2))
    H = [key(c, m, label=n) for n, c, m in SENSOR.values()]
    H += [plt.Line2D([], [], marker="o", ls="", ms=5.2, mfc="none", mec=INK, mew=1.1, label="Nondominated"), plt.Line2D([], [], marker="o", ls="", ms=9, mfc="none", mec=INK, mew=1.4, label="Selected"),
          plt.Line2D([], [], color=GREY, ls=(0, (3, 3)), lw=0.8, label="Limits")]
    fig.legend(handles=H, loc="upper left", ncols=6, columnspacing=1.3, bbox_to_anchor=(0.055, 1.0))
    letter(a, "a", -0.1, 1.09, "Score against computation")
    letter(b, "b", -0.04, 1.09, "Score against file size")
    save(fig, out, "fig9_pareto")


def replication(res, out):
    u = 100 * pd.read_csv(res / "uci_har.csv").groupby(["precision", "rate_hz"]).test_macro_f1.agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.16, top=0.88)
    phone(ax, u)
    ax.set_ylabel("UCI HAR macro F1 (%)")
    save(fig, out, "fig10_uci_har")



def main(cfg_path=ROOT / "configs/experiments.yaml", raw=ROOT / "data/raw", results=ROOT / "results"):
    cfg, res = yaml.safe_load(Path(cfg_path).read_text()), Path(results)
    out = res / "figures"
    out.mkdir(exist_ok=True)
    names = list(cfg["data"]["activities"].values())
    s, m = pd.read_csv(res / "summary.csv"), pd.read_csv(res / "metrics.csv")
    with plt.rc_context(STYLE):
        workflow(out)
        baseline(res, out)
        rates(s, names, out)
        heatmap(s, out)
        quant(s, pd.read_csv(res / "contrasts.csv"), out)
        confusions(m, s, names, out)
        pareto(s, cfg["constraints"], out)
        if (res / "uci_har.csv").exists():
            replication(res, out)
        raw = next((p for p in Path(raw).rglob("raw") if (p / "watch").is_dir()), None)
        if raw is None or not (res / "split.json").exists():
            print("Raw recordings not found: figures 2 and 3 were left as they are.")
            return
        segments, _ = pp.load_wisdm(raw, cfg)
        train = json.loads((res / "split.json").read_text())["train"]
        signals(example(segments, names, train), names, out)
        spectrum(segments, names, train, out)


if __name__ == "__main__":
    main()

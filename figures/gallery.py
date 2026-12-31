"""Draw the ten figures of study 1 from released tables. Two of them need the raw recordings.

python -m figures.gallery
"""

import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.signal import welch
from src import preprocessing as pp
from .schematic import strip
from .style import ABOVE, ACTIVITY, GREY, INDIGO, INK, ORANGE, RULE, SENSOR, STYLE, TEAL, heat, letter, plt, ygrid

ROOT = Path(__file__).resolve().parents[1]
MARK = {"FP32": "o", "FP16": "s", "INT8": "^"}


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=400)
    plt.close(fig)


def rate_axis(ax, rates, label="Sampling rate (Hz)"):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sorted(rates)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(label)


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
    fig, axs = plt.subplots(len(names), 2, figsize=(7.0, 5.2), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.085, top=0.9, wspace=0.16, hspace=0.28)
    t = np.arange(200) / 20
    for i, n in enumerate(names):
        for j in range(2):
            ax = axs[i, j]
            for c, (axis, color, ls) in enumerate(zip("xyz", (TEAL, ORANGE, INDIGO), ("-", (0, (4, 1.2)), (0, (1.2, 1))))):
                ax.plot(t, got[i][100:300, 3 * j + c], ls=ls, lw=0.9, color=color, label=axis)
            ax.set_xlim(0, 10)
        axs[i, 0].text(-0.27, 0.5, n, weight="bold", transform=axs[i, 0].transAxes, rotation=90, va="center", ha="center")
    axs[2, 0].set_ylabel("Acceleration (m/s²)")
    axs[2, 1].set_ylabel("Angular velocity (rad/s)")
    for ax in axs[-1]:
        ax.set_xlabel("Time (s)")
    letter(axs[0, 0], "a", -0.13, 1.25)
    letter(axs[0, 1], "b", -0.1, 1.25)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper right", ncols=3, bbox_to_anchor=(0.99, 0.985), title=None)
    save(fig, out, "fig2_raw_signals")


def spectrum(segments, names, train, out):
    """Acceleration-magnitude spectrum: mean over training participants, by activity."""
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.15, top=0.83)
    for i, n in enumerate(names):
        per = {}
        for s, lab, seg in segments:
            if lab == i and s in train and len(seg) >= 200:
                f, p = welch(np.linalg.norm(seg[:, :3], axis=1), 20, nperseg=200)
                per.setdefault(s, []).append(p)
        color, mark = ACTIVITY[n]
        ax.semilogy(f[1:], np.mean([np.mean(v, 0) for v in per.values()], 0)[1:], color=color, marker=mark, markevery=(4 * i, 24), ms=3.5, label=n)
    for r in (10, 5, 2):
        ax.axvline(r / 2, color=GREY, lw=0.6, ls=(0, (3, 3)), zorder=0)
        ax.text(r / 2 + 0.1, 0.985, f"{r} Hz", transform=ax.get_xaxis_transform(), va="top", fontsize=7, color="#4a6170")
    ax.set(xlabel="Frequency (Hz)", ylabel="Power density ((m/s²)²/Hz)", xlim=(0, 10))
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.0), ncols=3)
    save(fig, out, "fig3_spectrum")


def baseline(res, out):
    b, m = pd.read_csv(res / "baselines.csv"), pd.read_csv(res / "metrics.csv")
    cnn = m[(m.sensor == "FUSION") & (m.rate_hz == m.rate_hz.max()) & (m.precision == "FP32")].assign(model="1D CNN")
    d = pd.concat([b, cnn])
    order = {"Logistic Regression": "Logistic regression", "Random Forest": "Random forest", "MLP": "MLP", "1D CNN": "1D CNN"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 1.95), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.97, bottom=0.21, top=0.9, wspace=0.12)
    for i, n in enumerate(order):
        g = d[d.model == n]
        c = TEAL if n == "1D CNN" else GREY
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
    axs[0].grid(axis="x", color=RULE, lw=0.5)
    letter(axs[0], "a", -0.345, 1.02)
    letter(axs[1], "b", -0.05, 1.02)
    save(fig, out, "fig4_baselines")


def rates(s, names, out):
    d = s[(s.sensor == "FUSION") & (s.precision == "FP32")].sort_values("rate_hz")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.15, top=0.82, wspace=0.2)
    for n in names:
        color, mark = ACTIVITY[n]
        axs[0].plot(d.rate_hz, 100 * d[f"f1_{n}"], marker=mark, color=color, label=n)
    axs[0].set_ylabel("Test F1, both sensors (%)")
    axs[0].legend(ncols=5, **ABOVE | dict(columnspacing=0.8))
    for k, (sn, (lab, col, mk)) in enumerate(SENSOR.items()):
        e = s[(s.sensor == sn) & (s.precision == "FP32")].sort_values("rate_hz")
        y = 100 * e.test_f1
        axs[1].errorbar(e.rate_hz * 1.05 ** (k - 1), y, [y - 100 * e.ci_low, 100 * e.ci_high - y], color=col, marker=mk, capsize=2, elinewidth=0.8, label=lab)
    axs[1].set_ylabel("Test macro F1 (%)")
    axs[1].legend(ncols=3, **ABOVE)
    for ax, l in zip(axs, "ab"):
        rate_axis(ax, d.rate_hz)
        ygrid(ax)
        letter(ax, l, -0.13, 1.16)
    save(fig, out, "fig5_sampling_rate")


def heatmap(s, out):
    p = 100 * s[s.precision == "FP32"].pivot(index="sensor", columns="rate_hz", values="test_f1").loc[list(SENSOR)]
    fig, ax = plt.subplots(figsize=(3.5, 1.75))
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.21, top=0.97)
    heat(ax, p.to_numpy(), [SENSOR[k][0] for k in p.index], list(p), "{:.1f}", vmin=55, vmax=90)
    ax.set_xlabel("Sampling rate (Hz). Cells show test macro F1 (%), FP32")
    save(fig, out, "fig6_sensor_heatmap")


def quant(s, contrasts, out):
    c = contrasts[contrasts.contrast == "INT8 vs FP32"].copy()
    c["key"] = [ast.literal_eval(a) for a in c.a]
    c["order"] = [list(SENSOR).index(k[0]) * 100 + k[1] for k in c.key]
    c = c.sort_values("order")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.14, top=0.87, wspace=0.55)
    g = s.groupby("precision")[["size_bytes", "weight_bytes"]].mean().loc[["FP32", "FP16", "INT8"]] / 1024
    rest = g.size_bytes - g.weight_bytes
    axs[0].bar(range(3), g.weight_bytes, 0.58, color=TEAL, label="Weights")
    axs[0].bar(range(3), rest, 0.58, bottom=g.weight_bytes, color="#c5d0d2", label="Rest of file")
    for i, (w, t) in enumerate(zip(g.weight_bytes, g.size_bytes)):
        axs[0].text(i, w / 2, f"{w:.1f}", ha="center", va="center", color="white", fontsize=7)
        axs[0].text(i, t + 0.3, f"{t:.1f}", ha="center", fontsize=7)
    axs[0].set(xticks=range(3), xticklabels=g.index, ylabel="Storage (KiB)", ylim=(0, 17))
    axs[0].legend(ncols=2, **ABOVE)
    n = len(c) // 3  # rates per sensor
    y = np.arange(len(c)) + np.repeat(np.arange(3), n) * 0.7
    for yi, r in zip(y, c.itertuples()):
        lab, col, mk = SENSOR[r.key[0]]
        axs[1].errorbar(100 * r.f1_difference, yi, xerr=[[100 * (r.f1_difference - r.ci_low)], [100 * (r.ci_high - r.f1_difference)]], fmt=mk, color=col, capsize=2, elinewidth=0.9)
    for k, (lab, col, _) in enumerate(SENSOR.values()):
        axs[1].text(-0.2, y[n * k:n * (k + 1)].mean(), lab, transform=axs[1].get_yaxis_transform(), color=col, weight="bold", ha="right", va="center", fontsize=7)
    axs[1].axvline(0, color=INK, lw=0.6, zorder=0)
    axs[1].set(yticks=y, yticklabels=[f"{k[1]} Hz" for k in c.key], xlabel="Change in macro F1, INT8 minus FP32 (pp)", ylim=(y[-1] + 0.7, -0.7))
    letter(axs[0], "a", -0.16, 1.1)
    letter(axs[1], "b", -0.56, 1.1)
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
    """Size barely depends on rate, so operations get their own panel."""
    shade = dict(zip(sorted(s.rate_hz.unique()), ("#b9d6d1", "#4fa396", "#00665b", "#0b2f33")))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.14, top=0.8, wspace=0.08)
    for ax, col, unit, lim, l in ((axs[0], "macs", 1e3, limits["max_macs"] / 1e3, "a"), (axs[1], "size_bytes", 1024, limits["max_size_kb"], "b")):
        for r in s.itertuples():
            ax.scatter(getattr(r, col) / unit, 100 * r.val_f1, 26, marker=MARK[r.precision], color=shade[r.rate_hz],
                       edgecolor=INK if r.pareto else "white", lw=0.9 if r.pareto else 0.3, zorder=3 if r.pareto else 2)
        for r in s[s.selected].itertuples():
            ax.scatter(getattr(r, col) / unit, 100 * r.val_f1, 130, facecolor="none", edgecolor=ORANGE, lw=1.3, zorder=4)
        ax.axvline(lim, color=GREY, ls=(0, (3, 3)), lw=0.7, zorder=0)
        ygrid(ax)
        letter(ax, l, -0.12 if l == "a" else -0.04, 1.03)
    rate_axis(axs[0], [10, 20, 50, 100], "MACs per window (thousands)")
    axs[0].set_ylabel("Validation macro F1 (%)")
    axs[1].set(xlabel="Model file (KiB)", xlim=(8, 34))
    line = plt.Line2D
    H = [line([], [], marker="o", ls="", color=c, label=f"{r} Hz") for r, c in shade.items()]
    H += [line([], [], marker=v, ls="", color=GREY, label=k) for k, v in MARK.items()]
    H += [line([], [], marker="o", ls="", mfc="none", mec=INK, label="Nondominated"),
          line([], [], marker="o", ls="", ms=8, mfc="none", mec=ORANGE, label="Selected"), line([], [], color=GREY, ls=(0, (3, 3)), lw=0.7, label="Limit")]
    fig.legend(handles=H, loc="upper center", ncols=10, columnspacing=1.1, handletextpad=0.2, bbox_to_anchor=(0.52, 1.0))
    save(fig, out, "fig9_pareto")


def replication(res, out):
    u = 100 * pd.read_csv(res / "uci_har.csv").groupby(["precision", "rate_hz"]).test_macro_f1.agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.16, top=0.88)
    phone(ax, u)
    save(fig, out, "fig10_uci_har")


def phone(ax, u):
    for k, (p, ls, col, mk) in enumerate((("FP32", (0, (4, 2)), GREY, "o"), ("INT8", "-", TEAL, "^"))):
        d = u.loc[p]
        ax.errorbar(d.index * 1.04 ** (2 * k - 1), d["mean"], [d["mean"] - d["min"], d["max"] - d["mean"]], ls=ls, color=col, marker=mk, capsize=2, elinewidth=0.8, label=p)
    rate_axis(ax, u.index.unique("rate_hz"), "Phone sampling rate (Hz)")
    ygrid(ax)
    ax.set_ylabel("UCI HAR macro F1 (%)")
    ax.legend(ncols=2, **ABOVE)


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

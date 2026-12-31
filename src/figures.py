"""Draw every figure from the CSV files in results/ (and raw signals for two of them).

python -m src.figures
"""
import ast
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.signal import welch
from . import preprocessing as pp

ROOT = Path(__file__).parents[1]
CLASS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#555555"]
MARK = ["o", "s", "^", "D", "v"]
SENSOR = {"ACC": ("Accelerometer", "#0072B2", "o"), "GYRO": ("Gyroscope", "#B65A00", "s"),
          "FUSION": ("Both sensors", "#333333", "^")}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png"); plt.close(fig)


def rate_axis(ax, rates):
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(sorted(rates)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Sampling rate (Hz)")


def example(segments, names, train):
    """First training participant with a usable recording of every activity."""
    for s in train:
        got = {}
        for subj, lab, seg in segments:
            if subj == s and len(seg) >= 400 and lab not in got:
                got[lab] = seg
        if len(got) == len(names):
            return s, got
    raise ValueError("no participant has every activity")


def signals(got, names, out):
    fig, axs = plt.subplots(len(names), 2, figsize=(7.2, 6.6), sharex=True, sharey="col", layout="constrained")
    t = np.arange(200) / 20
    for i, n in enumerate(names):
        for j, (unit, what) in enumerate([("m/s²", "Acceleration"), ("rad/s", "Angular velocity")]):
            for c, (axis, ls) in enumerate(zip("xyz", ["-", "--", ":"])):
                axs[i, j].plot(t, got[i][100:300, 3 * j + c], ls, lw=1, color=CLASS[c], label=axis)
            axs[i, j].set_title(n if j == 0 else "", fontsize=8)
            axs[i, j].set_ylabel(unit)
            if i == 0: axs[i, j].annotate(what, (1, 1.05), xycoords="axes fraction", ha="right", fontsize=8)
    for a in axs[-1]: a.set_xlabel("Time (s)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, out, "fig2_raw_signals")


def spectrum(segments, names, train, out):
    """Acceleration-magnitude spectrum: mean over training participants, by activity."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
    for i, n in enumerate(names):
        per = {}
        for s, lab, seg in segments:
            if lab == i and s in train and len(seg) >= 200:
                f, p = welch(np.linalg.norm(seg[:, :3], axis=1), 20, nperseg=200)
                per.setdefault(s, []).append(p)
        ax.semilogy(f[1:], np.mean([np.mean(v, 0) for v in per.values()], 0)[1:], color=CLASS[i],
                    marker=MARK[i], markevery=8, ms=3.5, lw=1.2, label=n)
    for r in (10, 5, 2):
        ax.axvline(r / 2, color="#999999", lw=.8, ls="--", zorder=0)
        ax.text(r / 2, 1.01, f"{r} Hz", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
    ax.set(xlabel="Frequency (Hz); dashed: highest frequency each rate can carry",
           ylabel="Power density ((m/s²)²/Hz)")
    fig.legend(loc="outside lower center", ncols=5, columnspacing=1, handlelength=1.6)
    save(fig, out, "fig3_spectrum")


def baseline(res, out):
    b, m = pd.read_csv(res / "baselines.csv"), pd.read_csv(res / "metrics.csv")
    cnn = m[(m.sensor == "FUSION") & (m.rate_hz == m.rate_hz.max()) & (m.precision == "FP32")].assign(model="1D-CNN")
    d = pd.concat([b, cnn]); order = ["Logistic Regression", "Random Forest", "MLP", "1D-CNN"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True, layout="constrained")
    for i, n in enumerate(order):
        g = d[d.model == n]
        axs[0].plot(g.test_macro_f1, i + np.linspace(-.12, .12, len(g)), "o", ms=4, color="#0072B2")
        axs[1].plot(g.size_bytes.mean() / 1024, i, "D", ms=5, color="#333333")
        axs[1].annotate(f"{g.size_bytes.mean() / 1024:,.0f} KiB", (g.size_bytes.mean() / 1024, i), (0, 6),
                        textcoords="offset points", ha="center", fontsize=7)
    axs[0].set(yticks=range(4), yticklabels=order, xlabel="Test macro F1 (one dot per seed)")
    axs[0].invert_yaxis(); axs[0].grid(axis="x", color="#E5E5E5"); axs[0].margins(.12)
    axs[1].set(xscale="log", xlabel="Saved model size (KiB, log scale)"); axs[1].margins(.15)
    save(fig, out, "fig4_baselines")


def rates(s, names, out):
    d = s[(s.sensor == "FUSION") & (s.precision == "FP32")].sort_values("rate_hz")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, layout="constrained")
    for i, n in enumerate(names):
        axs[0].plot(d.rate_hz, d[f"f1_{n}"], marker=MARK[i], color=CLASS[i], ms=4, lw=1.2, label=n)
    axs[0].set(title="By activity, both sensors", ylabel="Test F1"); axs[0].legend(loc="best")
    for k, (sn, (lab, col, mk)) in enumerate(SENSOR.items()):
        e = s[(s.sensor == sn) & (s.precision == "FP32")].sort_values("rate_hz")
        axs[1].errorbar(e.rate_hz * 1.04 ** (k - 1), e.test_f1, [e.test_f1 - e.ci_low, e.ci_high - e.test_f1],
                        color=col, marker=mk, ms=4, lw=1.2, capsize=2, label=lab)
    axs[1].set_title("Macro average, 95% CI over participants"); axs[1].legend(loc="best")
    for a in axs: rate_axis(a, d.rate_hz); a.grid(axis="y", color="#E5E5E5")
    save(fig, out, "fig5_sampling_rate")


def heat(s, out):
    p = s[s.precision == "FP32"].pivot(index="sensor", columns="rate_hz", values="test_f1")
    p = p.loc[list(SENSOR), sorted(p.columns, reverse=True)]
    fig, ax = plt.subplots(figsize=(4, 2.3), layout="constrained")
    im = ax.imshow(p, cmap="viridis", aspect="auto")
    for (i, j), v in np.ndenumerate(p.to_numpy()):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="black" if im.norm(v) > .55 else "white")
    ax.set(xticks=range(p.shape[1]), xticklabels=[f"{c} Hz" for c in p], yticks=range(3),
           yticklabels=[SENSOR[k][0] for k in p.index])
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    fig.colorbar(im, label="Test macro F1 (FP32)")
    save(fig, out, "fig6_sensor_heatmap")


def quant(s, contrasts, out):
    c = contrasts[contrasts.contrast == "INT8 vs FP32"].copy()
    c["key"] = [ast.literal_eval(a) for a in c.a]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    g = s.groupby("precision")[["size_bytes", "weight_bytes"]].mean().loc[["FP32", "FP16", "INT8"]] / 1024
    for i, (col, lab, h) in enumerate([("weight_bytes", "Weights only", ""), ("size_bytes", "Whole file", "///")]):
        bars = axs[0].bar(np.arange(3) + .4 * i - .2, g[col], .36, hatch=h, label=lab, edgecolor="white",
                          color=["#0072B2", "#8A8A8A"][i])
        axs[0].bar_label(bars, fmt="%.1f", fontsize=7)
    axs[0].set(xticks=range(3), xticklabels=g.index, ylabel="Storage (KiB), mean of 12 inputs"); axs[0].legend(loc="upper right"); axs[0].set_ylim(0, g.max().max()*1.4)
    for i, r in enumerate(c.itertuples()):
        col, mk = SENSOR[r.key[0]][1:]
        axs[1].errorbar(r.f1_difference, i, xerr=[[r.f1_difference - r.ci_low], [r.ci_high - r.f1_difference]],
                        fmt=mk, color=col, ms=4, capsize=2, lw=1)
    axs[1].axvline(0, color="#999999", lw=.8, zorder=0); axs[1].invert_yaxis()
    axs[1].set(yticks=range(len(c)), yticklabels=[f"{SENSOR[k[0]][0]}, {k[1]} Hz" for k in c.key],
               xlabel="F1 change, INT8 minus FP32 (95% CI)")
    save(fig, out, "fig7_quantization")


def confusions(m, s, names, out):
    pick = [("FUSION", m.rate_hz.max(), "FP32", "Reference")]
    if s.selected.any():
        q = s[s.selected].iloc[0]; pick.append((q.sensor, q.rate_hz, q.precision, "Selected"))
    fig, axs = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.3), squeeze=False, layout="constrained")
    for ax, (sn, r, p, lab) in zip(axs[0], pick):
        d = m[(m.sensor == sn) & (m.rate_hz == r) & (m.precision == p)]
        if "test_confusion" in d:
            cm = sum(np.array(json.loads(v)) for v in d.test_confusion)
        else:
            cm = sum(np.array(json.loads(v)).sum(0) for v in d.test_cms)
        cm = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > .55 else "black")
        ax.set(xticks=range(5), yticks=range(5), yticklabels=names if ax is axs[0][0] else [],
               xlabel="Predicted", title=f"{lab}: {SENSOR[sn][0]}, {r} Hz, {p}")
        ax.set_xticklabels(names, rotation=35, ha="right"); ax.spines[:].set_visible(False)
    axs[0][0].set_ylabel("True activity"); fig.colorbar(im, ax=axs, label="Share of true windows", shrink=.8)
    save(fig, out, "fig8_confusion")


def pareto(s, limits, out):
    """Size barely depends on rate, so operations get their own panel."""
    rs = sorted(s.rate_hz.unique()); cmap = dict(zip(rs, plt.cm.viridis(np.linspace(0, .85, len(rs)))))
    mk = {"FP32": "o", "FP16": "s", "INT8": "^"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, layout="constrained")
    for ax, col, unit, lim in [(axs[0], "macs", 1e3, limits["max_macs"] / 1e3),
                               (axs[1], "size_bytes", 1024, limits["max_size_kb"])]:
        for r in s.itertuples():
            ax.scatter(getattr(r, col) / unit, r.val_f1, 34, marker=mk[r.precision], color=cmap[r.rate_hz],
                       edgecolor="black" if r.pareto else "none", lw=1.1, zorder=3 if r.pareto else 2)
        for r in s[s.selected].itertuples():
            ax.scatter(getattr(r, col) / unit, r.val_f1, 170, facecolor="none", edgecolor="#D55E00", lw=1.6)
        ax.axvline(lim, color="#999999", ls="--", lw=.8, zorder=0); ax.grid(axis="y", color="#E5E5E5")
    axs[0].set(xscale="log", xlabel="Operations per inference (thousand MACs)", ylabel="Validation macro F1")
    axs[0].xaxis.set_major_locator(FixedLocator([10, 20, 50, 100])); axs[0].xaxis.set_minor_locator(NullLocator())
    axs[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axs[1].set_xlabel("Model file size (KiB)")
    H = [plt.Line2D([], [], marker="o", ls="", color=cmap[r], label=f"{r} Hz") for r in rs]
    H += [plt.Line2D([], [], marker=v, ls="", color="#777777", label=k) for k, v in mk.items()]
    H += [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="black", label="Pareto-optimal"),
          plt.Line2D([], [], marker="o", ls="", ms=11, mfc="none", mec="#D55E00", label="Selected"),
          plt.Line2D([], [], color="#999999", ls="--", label="Design limit")]
    fig.legend(handles=H, loc="outside lower center", ncols=5)
    save(fig, out, "fig9_pareto")


def replication(res, s, out):
    u = pd.read_csv(res / "uci_har.csv").groupby(["precision", "rate_hz"]).test_macro_f1.agg(["mean", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(4, 2.8), layout="constrained")
    for p, ls, col, mk in [("FP32", "-", "#0072B2", "o"), ("INT8", "--", "#B65A00", "s")]:
        d = u[u.precision == p]
        ax.errorbar(d.rate_hz, d["mean"], [d["mean"] - d["min"], d["max"] - d["mean"]], ls=ls, color=col,
                    marker=mk, ms=4, capsize=2, lw=1.2, label=p)
    rate_axis(ax, u.rate_hz.unique()); ax.legend(); ax.grid(axis="y", color="#E5E5E5")
    ax.set_ylabel("UCI HAR test macro F1 (range of seeds)")
    save(fig, out, "fig10_uci_har")


def main(cfg_path=ROOT / "configs/experiments.yaml", raw=ROOT / "data/raw", results=ROOT / "results"):
    cfg, res = yaml.safe_load(Path(cfg_path).read_text()), Path(results)
    out = res / "figures"; out.mkdir(exist_ok=True)
    names = list(cfg["data"]["activities"].values())
    s, m = pd.read_csv(res / "summary.csv"), pd.read_csv(res / "metrics.csv")
    from run_experiments import find
    segments, _ = pp.load_wisdm(find(raw, "raw"), cfg)
    train = json.loads((res / "split.json").read_text())["train"]
    signals(example(segments, names, train)[1], names, out); spectrum(segments, names, train, out)
    baseline(res, out); rates(s, names, out); heat(s, out)
    quant(s, pd.read_csv(res / "contrasts.csv"), out)
    confusions(m, s, names, out); pareto(s, cfg["constraints"], out)
    if (res / "uci_har.csv").exists():
        replication(res, s, out)


if __name__ == "__main__":
    main()

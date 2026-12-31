"""Overview page. Every number in its text is computed here from the released tables."""

import pandas as pd

from .pages import DOCS, ROOT, render as fill


def minus(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", "−")


def render():
    val, ext = ROOT / "results/validation", ROOT / "results/extensions"
    read = lambda path: pd.read_csv(path, keep_default_na=False)
    designs = read(val / "designs.csv")
    folds = read(val / "folds.csv")
    gain, by_fold = read(ext / "gyroscope.csv"), read(ext / "gyroscope_folds.csv")
    robust = read(ext / "robustness.csv").query("precision == 'INT8'")
    pair = read(val / "paired.csv").iloc[0]

    pick = lambda s, r, p: designs.query("sensor == @s and rate_hz == @r and precision == @p").iloc[0]
    ref, low = pick("FUSION", 20, "FP32"), pick("FUSION", 5, "INT8")
    gap = 100 * (folds.fusion5_val - folds.fusion5_f1)
    g = gain.query("precision == 'INT8'").set_index("rate_hz")
    turn = robust.query("kind == 'rotation' and axis == 'mean'")
    cost = lambda d: -100 * d.change
    at30 = cost(turn.query("level == 30"))
    lost = cost(robust.query("kind == 'missing' and level == 0.2"))
    data = {
        "designs": designs.query("precision == 'INT8'")[["sensor", "rate_hz", "precision", "oof_f1", "ci_low", "ci_high", "macs", "bytes_max"]].to_dict("records"),
        "reference": {"f1": ref.oof_f1, "macs": int(ref.macs)},
        "folds": folds[["fusion5_val", "fusion5_f1", "test_people"]].to_dict("records"),
        "gain": gain.query("precision == 'INT8'")[["rate_hz", "precision", "delta", "ci_low", "ci_high"]].to_dict("records"),
        "gain_folds": by_fold.to_dict("records"),
        "rotation": turn[["sensor", "rate_hz", "level", "clean_f1", "f1", "ci_low", "ci_high", "change"]].to_dict("records"),
    }
    return fill(
        "index", data,
        low_f1=f"{low.oof_f1:.2%}", ref_f1=f"{ref.oof_f1:.2%}", mac_cut=f"{1 - low.macs / ref.macs:.1%}",
        delta=minus(100 * pair.delta), delta_low=minus(100 * pair.ci_low), delta_high=minus(100 * pair.ci_high),
        gap_low=minus(gap.min()), gap_high=minus(gap.max()), gap_mean=minus(gap.mean()),
        gain10=minus(100 * g.delta[10]), gain10_low=minus(100 * g.ci_low[10]), gain10_high=minus(100 * g.ci_high[10]),
        gain5=minus(100 * g.delta[5]), gain5_low=minus(100 * g.ci_low[5]), gain5_high=minus(100 * g.ci_high[5]),
        turn_low=f"{at30.min():.1f}", turn_high=f"{at30.max():.1f}", lost=f"{lost.max():.2f}",
    )


if __name__ == "__main__":
    (DOCS / "index.html").write_text(render())

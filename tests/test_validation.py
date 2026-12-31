import numpy as np
from validation.protocol import folds, TASKS
from validation.summary import bootstrap, individual
from src.evaluation import bootstrap_f1


def test_groups():
    g = np.repeat(np.arange(51), np.arange(1, 52))
    outer = list(folds(g))
    assert len(outer) == 5
    assert sorted(np.concatenate([s["test"] for s in outer])) == list(range(51))
    for s in outer:
        assert len(s["val"]) == 8
        assert sorted(np.concatenate(list(s.values()))) == list(range(51))
    assert len(set(TASKS)) == 180


def test_paired_resampling():
    cm = np.random.default_rng(4).integers(0, 10, (3, 8, 5, 5))
    np.testing.assert_allclose(bootstrap(cm), bootstrap_f1(cm, 2000, 0))
    cm[:] = 0
    cm[:, :, 0, 0] = 3
    np.testing.assert_allclose(individual(cm), 1)


def test_published_validation():
    import pandas as pd
    from validation.protocol import OUT, ROOT, SEEDS
    from validation.evaluate import select, KEY
    from validation.web import render
    from src.models import cnn_macs

    core = pd.read_csv(OUT / "core_runs.csv")
    folds_df = pd.read_csv(OUT / "folds.csv", keep_default_na=False)
    assert core.digest.nunique() == len(core) == 540
    assert not core.duplicated(["fold", "seed"] + KEY).any()
    assert set(core.seed) == set(SEEDS)
    assert (core.train_n + core.val_n + core.test_n == 17329).all()
    assert folds_df.test_people.sum() == 51 and folds_df.test_n.sum() == 17329
    assert len(folds_df) == 5
    for r in folds_df.itertuples():
        df = core[core.fold == r.fold]
        assert len(df) == 108
        assert (df.groupby(KEY).size() == 3).all()
        choice = select(df[["fold", "val_f1", "macs", "size_bytes"] + KEY])
        assert choice["eligible"] == r.eligible
        if choice["eligible"]:
            assert (
                r.design
                == f"{choice['sensor']} {choice['rate_hz']} Hz {choice['precision']}"
            )
            runs = df[(df[KEY] == [choice[k] for k in KEY]).all(axis=1)]
            np.testing.assert_allclose(
                [float(r.val_f1), float(r.test_f1), float(r.gap)],
                [
                    runs.val_f1.mean(),
                    runs.test_f1.mean(),
                    runs.val_f1.mean() - runs.test_f1.mean(),
                ],
                atol=1e-8,
            )
    designs = pd.read_csv(OUT / "designs.csv")
    assert len(designs) == 36
    for r in designs.itertuples():
        assert r.macs == cnn_macs(r.rate_hz * 5, 6 if r.sensor == "FUSION" else 3, 5)
        assert 0 <= r.ci_low <= r.oof_f1 <= r.ci_high <= 1
    hist = pd.read_csv(OUT / "histogram.csv")
    assert (hist.groupby("design").people.sum() == 51).all()
    pairs = pd.read_csv(OUT / "paired.csv")
    assert (pairs.better_people + pairs.worse_people + pairs.tied_people == 51).all()
    gap = pd.read_csv(OUT / "gap.csv")
    summary = pd.read_csv(ROOT / "results/summary.csv")
    chosen = summary[summary.selected].iloc[0]
    fixed = gap[gap.design == "FUSION 5 Hz INT8"].iloc[0]
    np.testing.assert_allclose(
        fixed.original_gap, chosen.val_f1 - chosen.test_f1, atol=1e-8
    )
    np.testing.assert_allclose(gap.oof_gap, gap.oof_val_group - gap.oof_test_group, atol=1e-8)
    assert ((gap.random_low < 0) & (gap.random_high > 0)).all()
    assert render() == (ROOT / "docs/validation.html").read_text()

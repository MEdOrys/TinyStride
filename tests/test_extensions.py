import numpy as np
import pandas as pd
from extensions.perturb import perturb, rotation
from extensions.protocol import CONDITIONS, DESIGNS, LEVELS, OUT, WINDOWS
from validation.protocol import ROOT


def fake():
    rng = np.random.default_rng(3)
    return [(p, 0, rng.normal(size=(400, 6))) for p in (1, 1, 2)]


def test_perturbations():
    segs, one = fake(), np.ones(6)
    for axis in "xyz":
        r = rotation(axis, 30)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        out = perturb(segs, "rotation", 30, axis, one, 42)
        for (_, _, a), (_, _, b) in zip(segs, out):
            for s in (slice(0, 3), slice(3, 6)):
                np.testing.assert_allclose(np.linalg.norm(a[:, s], axis=1), np.linalg.norm(b[:, s], axis=1))
    a = perturb(segs, "bias", 0.2, "", one, 42)
    shift = [x[2] - s[2] for x, s in zip(a, segs)]
    np.testing.assert_allclose(np.abs(np.concatenate(shift)), 0.2)
    np.testing.assert_allclose(shift[0][0], shift[1][0])  # one offset per person
    for kind, levels in LEVELS.items():
        x, y = (perturb(segs, kind, levels[0], "x" if kind == "rotation" else "", one, 7) for _ in "ab")
        assert all(np.array_equal(p[2], q[2]) and p[2].shape == (400, 6) for p, q in zip(x, y))
    m = perturb(segs, "missing", 0.2, "", one, 42)
    changed = np.mean([(p[2] != q[2]).any(1).mean() for p, q in zip(m, segs)])
    assert 0.15 < changed < 0.25


def test_published_extensions():
    from extensions.web import render

    g = pd.read_csv(OUT / "gyroscope.csv")
    assert len(g) == 12 and (g.people_better + g.people_worse <= 51).all()
    designs = pd.read_csv(ROOT / "results/validation/designs.csv").set_index(["sensor", "rate_hz", "precision"]).oof_f1
    np.testing.assert_allclose(g.delta, g.fusion_f1 - g.acc_f1, atol=1e-8)
    for r in g.itertuples():
        np.testing.assert_allclose([r.acc_f1, r.fusion_f1], [designs[s, r.rate_hz, r.precision] for s in ("ACC", "FUSION")], atol=1e-8)
        assert r.ci_low <= r.delta <= r.ci_high
    d = pd.read_csv(OUT / "robustness.csv")
    assert len(d) == (len(CONDITIONS) - 1 + 4) * len(DESIGNS)
    np.testing.assert_allclose(d.change, d.f1 - d.clean_f1, atol=1e-8)
    for r in d.itertuples():
        np.testing.assert_allclose(r.clean_f1, designs[r.sensor, r.rate_hz, r.precision], atol=1e-8)
    w = pd.read_csv(OUT / "windows.csv")
    assert len(w) == 4 * (len(WINDOWS) + 1)
    for r in w[w.window_s == 5].itertuples():
        np.testing.assert_allclose(r.f1, designs[r.sensor, 5, r.precision], atol=1e-8)
    assert render() == (ROOT / "docs/extensions.html").read_text()

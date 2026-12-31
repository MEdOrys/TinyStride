"""Cross-check the paper's selection rule, summary tables and offline explorer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.pareto import choose, pareto_mask

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def test_summary_and_seed_coverage():
    m = pd.read_csv(R / "metrics.csv")
    keys = ["sensor", "rate_hz", "precision"]
    groups = m.groupby(keys)
    s = pd.read_csv(R / "summary.csv").set_index(keys).sort_index()
    assert len(groups) == len(s) == 36
    assert all(sorted(group.seed) == [42, 123, 2027] for _, group in groups)
    for col, metric in [("val_f1", "val_macro_f1"), ("test_f1", "test_macro_f1"),
                        ("test_accuracy", "test_accuracy"), ("size_bytes", "size_bytes"),
                        ("macs", "macs")]:
        np.testing.assert_allclose(s[col], groups[metric].mean())
    np.testing.assert_allclose(s.test_f1_sd, groups.test_macro_f1.std())
    np.testing.assert_array_equal(s.pareto, pareto_mask(s[["size_bytes", "macs"]].values, s.val_f1))


def test_limits_without_test_metrics():
    s = pd.read_csv(R / "summary.csv")
    limits = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())["constraints"]
    eligible, _, best = choose(s, limits)
    assert eligible.sum() == 9
    assert tuple(s.loc[best, ["sensor", "rate_hz", "precision"]]) == ("FUSION", 5, "INT8")
    assert choose(s, dict(limits, max_macs=0))[2] is None
    np.testing.assert_array_equal(s.feasible, eligible)


def test_embedded_explorer_data():
    html = (ROOT / "docs/explorer.html").read_text()
    embedded = json.loads(html.split("const data=", 1)[1].split(";", 1)[0])
    pd.testing.assert_frame_equal(pd.DataFrame(embedded), pd.read_csv(R / "summary.csv"),
                                  check_dtype=False, atol=1e-12)


def test_pages_match_their_sources():
    from scripts import explorer, home
    assert explorer.render() == (ROOT / "docs/explorer.html").read_text()
    assert home.render() == (ROOT / "docs/index.html").read_text()


def test_schematic_macs_match_the_network():
    from src.models import cnn_macs
    assert 25 * 5 * 6 * 16 + 12 * 3 * 16 * 32 + 32 * 16 + 16 * 5 == cnn_macs(25, 6, 5) == 31024


def test_local_links_resolve():
    import re
    for page in (ROOT / "docs").glob("*.html"):
        for link in re.findall(r'(?:src|href)="([^"]+)"|url\((assets[^)]+)\)', page.read_text()):
            link = (link[0] or link[1]).split("#")[0]
            if link and not link.startswith(("http", "data:")):
                assert (page.parent / link).exists(), (page.name, link)
    for page in ["README.md", *(str(p.relative_to(ROOT)) for d in ("docs", "validation", "extensions", "data", "firmware") for p in (ROOT / d).glob("*.md"))]:
        text = (ROOT / page).read_text()
        for a, b in re.findall(r'\]\(([^)\s]+)\)|(?:src|href|srcset)="([^"]+)"', text):
            link = (a or b).split("#")[0]
            if link and not link.startswith("http"):
                assert ((ROOT / page).parent / link).resolve().exists(), (page, link)

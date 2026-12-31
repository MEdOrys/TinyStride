"""Build the design explorer from the same table as the technical report."""

import pandas as pd

from .pages import DOCS, ROOT, render as fill


def render():
    summary = pd.read_csv(ROOT / "results/summary.csv")
    assert len(summary) == 36 and summary.selected.sum() == 1
    return fill("explorer", summary.to_json(orient="records", double_precision=15))


if __name__ == "__main__":
    (DOCS / "explorer.html").write_text(render())

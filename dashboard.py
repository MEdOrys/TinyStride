"""Build a standalone, offline design explorer from the same CSV as the paper."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
summary = pd.read_csv(root / "results/summary.csv")
assert len(summary) == 36 and summary.selected.sum() == 1
template = (root / "docs/explorer.html.in").read_text()
html = template.replace("__SUMMARY__", summary.to_json(orient="records", double_precision=15))
for destination in ("TinyStride.html", "docs/index.html"):
    (root / destination).write_text(html)

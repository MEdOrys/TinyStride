"""Render the interactive validation page from aggregate results only."""

import pandas as pd

from scripts.pages import render as fill
from .protocol import OUT, ROOT

TABLES = ("folds", "participants", "histogram", "activities", "confusion", "paired", "designs", "gap")


def render():
    return fill("validation", {k: pd.read_csv(OUT / f"{k}.csv", keep_default_na=False).to_dict("records") for k in TABLES})


if __name__ == "__main__":
    (ROOT / "docs/validation.html").write_text(render())

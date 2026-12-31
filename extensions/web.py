"""Render the interactive sensors and robustness page from aggregate results only."""

import pandas as pd

from scripts.pages import render as fill
from validation.protocol import ROOT
from .protocol import OUT

TABLES = ("gyroscope", "gyroscope_folds", "gyroscope_activities", "gyroscope_tradeoff", "robustness", "windows")


def render():
    return fill("extensions", {k: pd.read_csv(OUT / f"{k}.csv").to_dict("records") for k in TABLES})


if __name__ == "__main__":
    (ROOT / "docs/extensions.html").write_text(render())

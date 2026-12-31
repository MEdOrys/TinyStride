"""Render the interactive extensions page from aggregate results only."""

import json
import pandas as pd
from validation.protocol import ROOT
from .protocol import OUT

TABLES = ("gyroscope", "gyroscope_tradeoff", "robustness", "windows")


def render():
    data = {k: pd.read_csv(OUT / f"{k}.csv").to_dict("records") for k in TABLES}
    template = (ROOT / "docs/templates/extensions.html.in").read_text()
    return template.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    (ROOT / "docs/extensions.html").write_text(render())

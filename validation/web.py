"""Render the interactive validation supplement from aggregate results only."""

import json
import pandas as pd
from .protocol import OUT, ROOT

TABLES = ("folds", "participants", "histogram", "activities", "paired", "designs", "gap")


def render():
    data = {
        key: pd.read_csv(OUT / f"{key}.csv", keep_default_na=False).to_dict("records")
        for key in TABLES
    }
    template = (ROOT / "docs/templates/validation.html.in").read_text()
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return template.replace("__DATA__", payload)


if __name__ == "__main__":
    (ROOT / "docs/validation.html").write_text(render())

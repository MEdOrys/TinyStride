"""Assemble the pages in docs/ from one stylesheet, one chart library and the released tables.

python -m scripts.pages
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
URL = "https://medorys.github.io/TinyStride/"
REPO = "https://github.com/MEdOrys/TinyStride"
ICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' "
    "fill='%231b2947'/%3E%3Cpath d='M5 19c3-11 6-11 9-2s6 9 13-6' fill='none' stroke='%238fd6e6' stroke-width='3' stroke-linecap='round'/%3E%3C/svg%3E"
)
PAGES = {
    "index": ("Overview", "How little data does a wrist classifier need?",
              "Sampling rate, sensors and precision for wrist activity recognition, tested on 51 people."),
    "explorer": ("Design explorer", "Design explorer", "Compare 36 wrist activity classifiers under a compute budget."),
    "validation": ("Five-fold validation", "Five-fold validation", "Five-fold participant validation of wrist activity classifiers on 51 held-out wearers."),
    "extensions": ("Sensors and robustness", "Sensors and robustness", "What a gyroscope adds to wrist activity recognition and what disturbs the models."),
}


def head(page):
    _, title, about = PAGES[page]
    address = URL + ("" if page == "index" else f"{page}.html")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TinyStride | {title}</title>
<meta name="description" content="{about}">
<meta property="og:title" content="TinyStride | {title}"><meta property="og:description" content="{about}"><meta property="og:type" content="website">
<meta property="og:url" content="{address}"><meta property="og:image" content="{URL}assets/social.png"><meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="{ICON}">
<style>
{(DOCS / "templates/base.css").read_text()}"""


def top(page):
    links = "".join(
        f'<a href="{key}.html"{" aria-current=" + chr(34) + "page" + chr(34) if key == page else ""}>{label}</a>' for key, (label, *_) in PAGES.items()
    )
    return (
        f'</style></head><body>\n<a class="skip" href="#main">Skip to content</a>\n'
        f'<header class="top"><div class="wrap"><a class="brand" href="index.html">TinyStride</a>'
        f'<nav aria-label="Site">{links}<a href="{REPO}">GitHub</a></nav></div></header>'
    )


def foot():
    return f"""<footer class="foot"><div class="wrap"><b>TinyStride</b><div>
<p class="links"><a href="{REPO}">Code</a><a href="{REPO}/tree/main/results">Result tables</a><a href="{REPO}/blob/main/report/TinyStride_Technical_Report.pdf">Technical report</a><a href="{REPO}/blob/main/poster/TinyStride_Yilin_Wang.pdf">Poster</a></p>
<p>Data: G. Weiss (2019), <a href="https://doi.org/10.24432/C5HK59">WISDM Smartphone and Smartwatch Activity and Biometrics Dataset</a>, UCI Machine Learning Repository, CC BY 4.0.</p>
<p>These pages hold aggregate results only. MACs are multiply–accumulates in convolution and dense layers. Device energy was not measured.</p></div></div></footer>"""


def render(page, data, **words):
    """Fill one template. Words replace {{name}} so that figures in the text come from the tables."""
    html = (DOCS / f"templates/{page}.html.in").read_text()
    for key, value in words.items():
        assert "{{" + key + "}}" in html, key
        html = html.replace("{{" + key + "}}", str(value))
    assert "{{" not in html, page
    parts = {
        "__HEAD__": head(page),
        "__TOP__": top(page),
        "__FOOT__": foot(),
        "__CHARTS__": (DOCS / "templates/charts.js").read_text(),
        "__DATA__": data if isinstance(data, str) else json.dumps(data, allow_nan=False, separators=(",", ":")),
    }
    for key, value in parts.items():
        assert html.count(key) == 1, (page, key)
        html = html.replace(key, value)
    return html


def main():
    from extensions.web import render as extensions
    from validation.web import render as validation
    from .explorer import render as explorer
    from .home import render as home

    for page, make in {"index": home, "explorer": explorer, "validation": validation, "extensions": extensions}.items():
        (DOCS / f"{page}.html").write_text(make())


if __name__ == "__main__":
    main()

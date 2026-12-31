"""Render the README banner and the social preview from the released summary table.

Needs Playwright and Chrome or Chromium: python docs/banner.py [path/to/chrome]
"""
import base64
import sys
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
data = pd.read_csv(root / "results/summary.csv")
ref = data.query("sensor == 'FUSION' and precision == 'FP32' and rate_hz == 20").iloc[0]
pick = data[data.selected].iloc[0]
font = base64.b64encode((root / "docs/fonts/archivo.woff2").read_bytes()).decode()
CSS = """@font-face{font-family:Archivo;src:url(data:font/woff2;base64,%s);font-weight:400 700;font-stretch:100%% 125%%}
*{box-sizing:border-box;margin:0}body{font-family:Archivo;color:#e8f2f2;background:transparent;font-variant-numeric:tabular-nums}
#card{width:1280px;background:#0d2f3a;padding:52px 60px}h1{font-stretch:116%%;font-weight:600;letter-spacing:-.03em;line-height:1}
p{color:#a5bfc4}.design{margin-top:34px}.label{display:flex;justify-content:space-between;font-size:25px;margin-bottom:11px;color:#a5bfc4}.label b{font-weight:600;color:#e8f2f2}
.pick .label b{color:#83d8c5}svg{display:block;width:100%%}rect{fill:#28505c}.ref .lit{fill:#8fa9b0}.pick .lit{fill:#83d8c5}""" % font


def grid(row, height):
    """Six sensor channels by 100 reference time steps; lit cells enter the model."""
    every = 20 // int(row.rate_hz)
    cells = "".join(f'<rect class="{"lit" if t % every == 0 else ""}" x="{t*10}" y="{c*20+2}" width="6" height="16"/>'
                    for c in range(6) for t in range(100))
    return f'<svg viewBox="0 0 996 120" preserveAspectRatio="none" style="height:{height}px">{cells}</svg>'


def design(row, kind, name, height):
    return (f'<div class="design {kind}"><div class="label"><span><b>{name}</b>&ensp;{row.rate_hz} Hz {row.precision}</span>'
            f'<span><b>{row.macs:,.0f}</b> MACs&ensp;<b>{row.test_f1:.3f}</b> test macro F1</span></div>{grid(row, height)}</div>')


def page(title, size, style, height):
    return (f'<style>{CSS}</style><div id="card" style="{style}"><h1 style="font-size:{size}px">{title}</h1>'
            f'{design(ref, "ref", "Reference", height)}{design(pick, "pick", "Selected", height)}</div>')


SCOPE = '</h1><p style="font-size:25px;margin-top:14px">Original single-split study, eight test participants</p>'
outputs = {
    "banner.png": (page("TinyStride", 84, "border-radius:14px", 84).replace("</h1>", SCOPE), 2),
    "social-preview.png": (page("TinyStride", 84, "height:640px;padding-top:58px", 124).replace(
        "</h1>", '</h1><p style="font-size:30px;margin-top:16px">Wrist activity recognition under a compute budget</p>'), 1),
}
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
    for name, (html, scale) in outputs.items():
        tab = browser.new_page(viewport={"width": 1280, "height": 640}, device_scale_factor=scale)
        tab.set_content(html)
        tab.evaluate("document.fonts.ready")
        tab.locator("#card").screenshot(path=root / "docs" / name, omit_background=True)
    browser.close()

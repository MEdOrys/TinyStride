"""Draw the README banner and the social preview. The traces are a schematic, not recorded data."""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1] / "docs/assets"
THEMES = {
    "light": dict(bg="#fcfcf9", rule="#c9d6d4", ink="#142f40", soft="#4d6472", teal="#00786b", wave="#b9cccb"),
    "dark": dict(bg="#0f1e27", rule="#2b434e", ink="#eef4f3", soft="#a7bac2", teal="#4cc3b1", wave="#38545f"),
}
SERIF = "Georgia, 'Times New Roman', serif"
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def signal(t):
    """A gait-like sum of harmonics, for illustration only."""
    return 0.62 * np.sin(2 * np.pi * 0.9 * t) + 0.3 * np.sin(2 * np.pi * 1.8 * t + 0.7) + 0.1 * np.sin(2 * np.pi * 3.6 * t)


def banner(theme, height=340):
    c = THEMES[theme]
    x0, width, seconds = 760, 420, 3.0
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {height}" role="img" '
        'aria-label="TinyStride. Resource-efficient wrist activity recognition.">',
        f'<rect width="1280" height="{height}" rx="10" fill="{c["bg"]}"/>',
        f'<g transform="translate(0 {(height - 340) / 2:g})">',
        f'<text x="64" y="72" font-family="{SANS}" font-size="14" font-weight="600" letter-spacing="2.6" fill="{c["teal"]}">WEARABLE SENSING  ·  TINYML</text>',
        f'<text x="60" y="150" font-family="{SERIF}" font-size="76" font-weight="600" letter-spacing="-1.5" fill="{c["ink"]}">TinyStride</text>',
        f'<text x="64" y="198" font-family="{SERIF}" font-size="25" fill="{c["ink"]}">How little data does a wrist classifier need?</text>',
        f'<line x1="64" y1="230" x2="640" y2="230" stroke="{c["rule"]}"/>',
    ]
    for i, (big, small) in enumerate((("51", "participants"), ("36", "designs"), ("5", "held-out folds"), ("4", "sampling rates"))):
        x = 64 + 148 * i
        out.append(f'<text x="{x}" y="272" font-family="{SERIF}" font-size="31" font-weight="600" fill="{c["teal"]}">{big}</text>')
        out.append(f'<text x="{x}" y="295" font-family="{SANS}" font-size="14" fill="{c["soft"]}">{small}</text>')
    t = np.linspace(0, seconds, 240)
    for row, rate in enumerate((20, 10, 5, 2)):
        y = 68 + 68 * row
        fx, fy = lambda s: x0 + width * s / seconds, lambda s: y - 24 * signal(s)
        points = " ".join(f"{fx(s):.1f},{fy(s):.1f}" for s in t)
        out.append(f'<polyline points="{points}" fill="none" stroke="{c["wave"]}" stroke-width="1.6"/>')
        for s in np.arange(0, seconds + 1e-9, 1 / rate):
            out.append(f'<circle cx="{fx(s):.1f}" cy="{fy(s):.1f}" r="{2.6 if rate == 20 else 3.4}" fill="{c["teal"]}"/>')
        out.append(f'<text x="{x0 - 22}" y="{y + 5}" text-anchor="end" font-family="{SANS}" font-size="14" fill="{c["soft"]}">{rate} Hz</text>')
    return "\n".join(out + ["</g></svg>\n"])


if __name__ == "__main__":
    for theme in THEMES:
        (HERE / f"banner-{theme}.svg").write_text(banner(theme))

"""Draw the README banner and the social preview. The traces are a schematic, not recorded data.

python -m figures.banner

Type is converted to outlines, so both pictures look the same on every device.
"""

from pathlib import Path

import numpy as np
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as Outline

from .schematic import wave
from .style import plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "docs/assets"
PAPER, SOFT, MINT, LINE = "#eef5f5", "#a9c0c8", "#83d8c5", "#3d5f6d"
DEEP = {"light": "#0f2a38", "dark": "#122e3c"}
FACTS = (("51", "participants"), ("36", "designs"), ("5", "held-out folds"), ("4", "sampling rates"))
FONTS = {k: TTFont(HERE / f"fonts/{v}.ttf") for k, v in dict(serif="SourceSerif4-Display", sans="SourceSans3-Regular", bold="SourceSans3-SemiBold").items()}


class Canvas:
    """The few shapes both pictures need, written as SVG or drawn as PNG."""

    def __init__(self, width, height, paper, radius=0):
        self.size, self.paper, self.radius, self.items = (width, height), paper, radius, []

    def text(self, x, y, words, size, color, font="sans", track=0.0, end=False):
        f = FONTS[font]
        glyphs, cmap, k, moves, at = f.getGlyphSet(), f.getBestCmap(), size / f["head"].unitsPerEm, [], 0
        for ch in words:
            pen = DecomposingRecordingPen(glyphs)
            glyphs[cmap[ord(ch)]].draw(pen)
            moves += [(op, [(at + px, py) for px, py in pts]) for op, pts in pen.value]
            at += glyphs[cmap[ord(ch)]].width + track / k
        left = x - at * k if end else x
        self.items.append(("shape", [(op, [(left + px * k, y - py * k) for px, py in pts]) for op, pts in moves], color))
        return left + at * k

    def line(self, points, color, width):
        self.items.append(("line", points, color, width))

    def dot(self, x, y, r, color):
        self.items.append(("dot", x, y, r, color))

    def svg(self, label):
        w, h = self.size
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{label}">', f'<rect width="{w}" height="{h}" rx="{self.radius}" fill="{self.paper}"/>']
        for kind, *a in self.items:
            if kind == "shape":
                d = "".join({"moveTo": "M", "lineTo": "L", "qCurveTo": "Q", "curveTo": "C", "closePath": "Z"}[op] + " ".join(f"{px:.1f} {py:.1f}" for px, py in pts) for op, pts in quadratics(a[0]))
                out.append(f'<path fill="{a[1]}" d="{d}"/>')
            elif kind == "line":
                out.append(f'<polyline fill="none" stroke="{a[1]}" stroke-width="{a[2]}" points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in a[0])}"/>')
            else:
                out.append(f'<circle cx="{a[0]:.1f}" cy="{a[1]:.1f}" r="{a[2]}" fill="{a[3]}"/>')
        return "\n".join(out + ["</svg>\n"])

    def png(self, path):
        w, h = self.size
        fig = plt.figure(figsize=(w / 100, h / 100), facecolor=self.paper)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, w), ylim=(h, 0))
        ax.axis("off")
        code = {"moveTo": [1], "lineTo": [2], "qCurveTo": [3, 3], "curveTo": [4, 4, 4], "closePath": [79]}
        for z, (kind, *a) in enumerate(self.items):
            if kind == "shape":
                v, c = [], []
                for op, pts in quadratics(a[0]):
                    v += pts or [(0, 0)]
                    c += code[op]
                ax.add_patch(PathPatch(Outline(v, c), fc=a[1], lw=0, zorder=z))
            elif kind == "line":
                ax.plot(*zip(*a[0]), color=a[1], lw=a[2] * 0.72, zorder=z)
            else:
                ax.add_patch(Circle(a[:2], a[2], fc=a[3], lw=0, zorder=z))
        fig.savefig(path, dpi=100, facecolor=self.paper)
        plt.close(fig)


def quadratics(moves):
    """Split TrueType curves, whose on-curve points are implied, into single quadratic segments."""
    for op, pts in moves:
        if op != "qCurveTo" or len(pts) == 2:
            yield op, pts
            continue
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            yield op, [a, b if i == len(pts) - 2 else ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)]


def traces(c, x, width, y, row, seconds, size, dots):
    """One schematic signal read at four sampling rates."""
    t = np.linspace(0, seconds, 500)
    for i, rate in enumerate((20, 10, 5, 2)):
        base = y + row * i
        fx, fy = lambda s: x + width * s / seconds, lambda s: base - 0.4 * row * wave(s)
        c.text(x - size, base + size * 0.35, f"{rate} Hz", size, SOFT, end=True)
        c.line([(fx(s), fy(s)) for s in t], LINE, 2)
        for s in np.arange(0, seconds + 1e-9, 1 / rate):
            c.dot(fx(s), fy(s), dots * (0.72 if rate == 20 else 1), MINT)


def facts(c, x, y, step, size):
    for i, (big, small) in enumerate(FACTS):
        c.text(x + step * i, y, big, size * 2, MINT, "serif")
        c.text(x + step * i, y + size * 1.5, small, size, SOFT)


def banner(theme):
    c = Canvas(1280, 380, DEEP[theme], 8)
    c.text(63, 54, "Wearable sensing · TinyML", 18, MINT, "bold")
    c.text(60, 142, "TinyStride", 92, PAPER, "serif", -1.4)
    c.text(63, 192, "How little data does a wrist classifier need?", 30, PAPER, "serif")
    facts(c, 63, 290, 142, 18)
    traces(c, 790, 430, 76, 76, 3, 18, 4.6)
    return c


def social():
    c = Canvas(1280, 640, DEEP["light"])
    c.text(80, 88, "TinyStride", 42, MINT, "serif")
    c.text(1200, 86, "Wearable sensing · TinyML", 26, SOFT, end=True)
    c.text(76, 186, "How little data does", 88, PAPER, "serif", -1.4)
    c.text(76, 282, "a wrist classifier need?", 88, PAPER, "serif", -1.4)
    traces(c, 164, 1036, 342, 44, 6, 22, 4.4)
    facts(c, 80, 568, 300, 25)
    return c


def main():
    label = "TinyStride. How little data does a wrist classifier need?"
    for theme in DEEP:
        (OUT / f"banner-{theme}.svg").write_text(banner(theme).svg(label))
    social().png(OUT / "social.png")


if __name__ == "__main__":
    main()

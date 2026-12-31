"""Build the A1 research poster as an editable PowerPoint file from released results.

python -m pip install python-pptx segno
python -m poster.build
soffice --headless --convert-to pdf --outdir poster poster/TinyStride_Yilin_Wang.pptx
pdftoppm -r 90 -singlefile -png poster/TinyStride_Yilin_Wang.pdf poster/TinyStride_Yilin_Wang
"""

import re
import tempfile
from pathlib import Path
import pandas as pd
import segno
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from .panels import FIXED, R, WIDTH, draw

HERE = Path(__file__).resolve().parent
W, H, M = 23.39, 33.11, 1.0
NAVY, INK, SOFT, BLUE, LIT, PALE, RULE = "1B2947", "1F2A44", "56637D", "3C5488", "8FD6E6", "F1F4F9", "1F2A44"
SANS, SERIF = "Arial", "Georgia"


def pp(v, n=2):
    return f"{100 * v:+.{n}f}".replace("-", "−")


def facts():
    """Every number in the text is read from the released tables."""
    V, E = R / "validation", R / "extensions"
    people = pd.read_csv(V / "participants.csv").set_index("design")
    pair, gap = pd.read_csv(V / "paired.csv").iloc[0], pd.read_csv(V / "gap.csv").set_index("design").loc[FIXED]
    folds, s = pd.read_csv(V / "folds.csv"), pd.read_csv(R / "summary.csv")
    g = pd.read_csv(E / "gyroscope.csv").query("precision == 'INT8'").set_index("rate_hz")
    act = pd.read_csv(E / "gyroscope_activities.csv").set_index(["rate_hz", "activity"])
    t = pd.read_csv(E / "gyroscope_tradeoff.csv").set_index(["sensor", "rate_hz"])
    rob, con = pd.read_csv(E / "robustness.csv"), pd.read_csv(E / "robustness_contrasts.csv")
    win = pd.read_csv(E / "windows.csv").query("precision == 'INT8'").set_index(["sensor", "window_s"])
    har = pd.read_csv(R / "uci_har.csv").query("precision == 'INT8'").groupby("rate_hz").test_macro_f1.mean()
    cm = pd.read_csv(V / "confusion.csv")
    cm = cm[cm.design == FIXED].pivot(index="true", columns="predicted", values="windows")
    cm = cm.div(cm.sum(axis=1), axis=0)
    ref = s.query("sensor == 'FUSION' and precision == 'FP32' and rate_hz == 20").iloc[0]
    turn = lambda a: -100 * rob[(rob.kind == "rotation") & (rob.axis == "mean") & (rob.level == a)].change
    noise = con[(con.question == "rate") & (con.kind == "noise") & (con.level == 0.2)].set_index("group").extra_change
    cost = lambda kind, level: -100 * rob[(rob.kind == kind) & (rob.level == level) & (rob.precision == "INT8")].change
    d = folds.fusion5_val - folds.fusion5_f1
    return dict(
        f5=people.loc[FIXED].oof_f1, f20=people.loc["Reference"].oof_f1, pair=pair, gap=gap, lo=d.min(), hi=d.max(),
        save=1 - s[s.selected].macs.iloc[0] / ref.macs, g=g, act=act, best=t.loc["FUSION", 10], cheap=t.loc["ACC", 5],
        t30=(turn(30).min(), turn(30).max()), t90=(turn(90).min(), turn(90).max()), noise=noise,
        off=(cost("bias", 0.2).min(), cost("bias", 0.2).max()), miss=cost("missing", 0.2).max(),
        int8=-100 * con[con.question == "format"].extra_change.min(), win=win, har=har, cm=cm,
    )


class Poster:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(W), Inches(H)
        self.s = self.p.slides.add_slide(self.p.slide_layouts[6])

    def box(self, x, y, w, h, color, name):
        b = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        b.fill.solid()
        b.fill.fore_color.rgb = RGBColor.from_string(color)
        b.line.fill.background()
        b._element.remove(b._element.find(qn("p:style")))
        b.name = name

    def text(self, x, y, w, h, paragraphs, size=20, color=INK, font=SANS, space=0, name="Text", line=1.06):
        """paragraphs: strings, or lists of (text, bold, color) runs."""
        b = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        b.name = name
        f = b.text_frame
        f.word_wrap = True
        f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
        f.vertical_anchor = MSO_ANCHOR.TOP
        for i, item in enumerate([paragraphs] if isinstance(paragraphs, str) else paragraphs):
            q = f.paragraphs[0] if i == 0 else f.add_paragraph()
            q.line_spacing = line
            q.space_after = Pt(space)
            for run in [(item, False, None)] if isinstance(item, str) else item:
                r = q.add_run()
                r.text = re.sub(r'(\d%?) (Hz|pp|s)\b', '\\1\u00a0\\2', run[0])
                r.font.size, r.font.name, r.font.bold = Pt(size), font, run[1]
                r.font.color.rgb = RGBColor.from_string(run[2] or color)

    def picture(self, path, x, y, w, alt):
        q = self.s.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
        q._element.nvPicPr.cNvPr.set("descr", alt)
        q.name = alt.split(".")[0][:60]


def build():
    k, z = facts(), Poster()
    with tempfile.TemporaryDirectory() as tmp:
        img = draw(Path(tmp))
        qr = Path(tmp) / "qr.png"
        segno.make("https://medorys.github.io/TinyStride/", error="m").save(qr, scale=20, border=0, dark="#" + INK)

        # header
        z.box(0, 0, W, 4.3, NAVY, "Header")
        z.text(M, 0.55, 9, 0.5, "WEARABLE SENSING  ·  TINYML", 20, LIT, name="Field")
        z.text(M, 0.95, 14.2, 2.5, ["How little data does a", "wrist classifier need?"], 70, "FFFFFF", SERIF, name="Title", line=0.98)
        z.text(M, 3.4, 14, 0.8, [[("Yilin Wang", True, "FFFFFF"), ("     Sampling rate, sensors and precision for activity recognition on 51 people", False, "C6D0E3")]], 23, name="Presenter")
        z.picture(img["motif"][0], 13.6, 0.55, 8.79, "Schematic motion trace sampled at 20, 10, 5 and 2 Hz.")

        # headline numbers
        y = 4.6
        stats = [
            (f"−{k['save']:.1%}", "computation per window at 5 Hz INT8, against 20 Hz FP32"),
            (f"{k['f5']:.2%}", f"macro F1 on unseen people at 5 Hz INT8. The reference scored {k['f20']:.2%}"),
            (f"{pp(k['g'].delta[10], 1)} pp", f"macro F1 from a gyroscope at 10 Hz. At 5 Hz: {pp(k['g'].delta[5], 1)} pp, interval includes zero"),
            (f"{k['t30'][0]:.0f} to {k['t30'][1]:.0f} pp", "macro F1 lost when the watch turns by 30° without retraining"),
        ]
        w = (WIDTH - 3 * 0.4) / 4
        for i, (big, small) in enumerate(stats):
            x = M + i * (w + 0.4)
            z.box(x, y, w, 0.03, RULE, "Key number rule")
            z.text(x, y + 0.12, w, 0.85, big, 48, BLUE, SERIF, name="Key number")
            z.text(x, y + 0.98, w, 0.8, small, 19, SOFT, name="Key number note", line=1.0)

        # design strip
        z.box(0, 6.45, W, 3.5, PALE, "Design background")
        z.picture(img["design"][0], M, 6.6, WIDTH, "Study design in five steps from wrist signals to held-out people.")

        # four studies
        thirds, quarters = [M, M + 7.35, M + 14.55], [M, M + 5.5, M + 10.85, M + 16.15]
        rows = [
            ("sampling", "A quarter of the sampling rate scored about the same", thirds, 6.45, [
                f"a, Pooled five-fold macro F1, INT8. At 5 Hz the paired change from 20 Hz FP32 was {pp(k['pair'].delta)} percentage points (pp, 95% CI {pp(k['pair'].ci_low)} to {pp(k['pair'].ci_high)}).",
                "b, Fewer time steps cut multiply–accumulates (MACs). INT8 weights cut file size. Both models use both sensors.",
                f"c, Separate phone study, nine test people. Bars span three seeds. INT8 fell from {k['har'][5]:.1%} at 5 Hz to {k['har'][2]:.1%} at 2 Hz.",
            ]),
            ("wearers", "Scores depended on who was tested", thirds, 6.45, [
                f"d, Validation minus test ranged from {pp(k['lo'], 1)} to {pp(k['hi'], 1)} pp across folds. The +12.0 pp gap of the original split was not a general pattern.",
                "e, Scores of all 51 people at 5 Hz INT8. Each dot is one person. The bar marks the interquartile range and the open point the median.",
                f"f, Main errors at 5 Hz INT8: {k['cm'].loc['Walking', 'Stairs']:.0%} of walking was called stairs and {k['cm'].loc['Sitting', 'Standing']:.0%} of sitting was called standing.",
            ]),
            ("gyroscope", "A gyroscope helped at 10 Hz, not at 5 Hz", thirds, 6.45, [
                f"g, Both sensors minus accelerometer only. At 10 Hz the gain was {pp(k['g'].delta[10])} pp (95% CI {pp(k['g'].ci_low[10])} to {pp(k['g'].ci_high[10])}). Filled points have intervals that exclude zero.",
                f"h, The gain at 10 Hz came mainly from stairs: {pp(k['act'].loc[(10, 'Stairs')].delta, 1)} pp (95% CI {pp(k['act'].loc[(10, 'Stairs')].ci_low, 1)} to {pp(k['act'].loc[(10, 'Stairs')].ci_high, 1)}).",
                f"i, The accelerometer at 5 Hz scored {k['cheap'].f1:.1%} with {1 - 1 / k['best'].mac_ratio:.0%} fewer MACs than the best design ({k['best'].f1:.1%}).",
            ]),
            ("robustness", "Watch angle mattered, lost samples did not", quarters, 4.85, [
                f"j, A 90° turn cost {k['t90'][0]:.0f} to {k['t90'][1]:.0f} pp. Mean of three axes, no retraining.",
                f"k, At 20% noise, 5 Hz models lost {100 * k['noise']['FUSION INT8']:.0f} to {100 * k['noise']['ACC INT8']:.0f} pp less than 20 Hz models.",
                f"l, A 20% offset cost {k['off'][0]:.1f} to {k['off'][1]:.1f} pp. Losing 20% of samples cost at most {k['miss']:.1f} pp.",
                f"m, Retrained networks. One-second windows cost {-100 * k['win'].loc[('FUSION', 1)].change:.1f} to {-100 * k['win'].loc[('ACC', 1)].change:.1f} pp against 5 s.",
            ]),
        ]
        y = 10.2
        for n, (key, title, xs, cw, caps) in enumerate(rows, 1):
            z.text(M, y, WIDTH, 0.55, [[(f"{n}   ", True, BLUE), (title, True, None)]], 31, font=SERIF, name=f"Finding {n}")
            h = img[key][1][1]
            up = 0.45 if key == "robustness" else 0  # its legend sits beside the title
            z.picture(img[key][0], M, y + 0.62 - up, WIDTH, f"Finding {n}. {title}.")
            h -= up
            for x, cap in zip(xs, caps):
                z.text(x, y + 0.63 + h, cw, 0.95, [[(cap[0], True, None), (cap[1:], False, SOFT)]], 18, name=f"Caption {cap[0]}", line=1.0)
            y += 0.66 + h + 1.07

        # foot
        z.box(0, 30.75, W, H - 30.75, NAVY, "Footer")
        y = 31.05
        white, pale = "FFFFFF", "C6D0E3"
        cols = [
            (M, 6.6, "Conclusions", "An accelerometer at 5 Hz with INT8 weights is a good starting point for these five activities. INT8 was nearly as stable as FP32. Add a gyroscope at 10 Hz when stairs matter. Test on many people and several watch angles."),
            (M + 7.2, 6.3, "Limits", "One cohort of 51 people. Lower rates and disturbances were simulated. No equivalence margin was set. Intervals are not adjusted for multiple comparisons. Device energy was not measured."),
            (M + 14.1, 4.75, "Data", "Weiss G. (2019). WISDM. UCI Machine Learning Repository. doi.org/10.24432/C5HK59\nReyes-Ortiz J. et al. (2013). UCI HAR. doi.org/10.24432/C54S4K"),
        ]
        for x, w, title, body in cols:
            z.text(x, y, w, 0.45, [[(title, True, LIT)]], 22, name=title)
            z.text(x, y + 0.44, w, 1.5, body.split("\n"), 18 if title != "Data" else 16, pale, name=f"{title} text", line=1.02)
        z.box(W - M - 1.72, y, 1.72, 1.72, white, "QR background")
        z.picture(qr, W - M - 1.6, y + 0.12, 1.48, "QR code to the interactive results at medorys.github.io/TinyStride.")
    z.p.core_properties.title = "How little data does a wrist classifier need?"
    z.p.core_properties.author = z.p.core_properties.last_modified_by = "Yilin Wang"
    z.p.save(HERE / "TinyStride_Yilin_Wang.pptx")


if __name__ == "__main__":
    build()

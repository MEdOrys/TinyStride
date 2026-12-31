"""Build the cross-validation figure from released, aggregate CSV tables."""

from figures import panels as P
from figures.style import STYLE, letter, plt
from .protocol import ROOT


def draw():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.3))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.085, top=0.91, wspace=0.3, hspace=0.56)
    a, b, c, d = axes.flat
    P.folds(a)
    a.set_ylabel("Macro F1, 5 Hz INT8 (%)")
    P.people(b)
    b.set_xlabel("Participant macro F1, 5 Hz INT8 (%)")
    designs = P.table("validation/designs").query("precision == 'INT8'")
    P.rates(c, designs, "oof_f1", direct=False)
    c.set(ylabel="Pooled macro F1, INT8 (%)", ylim=(56, 90))
    P.activities(d)
    titles = ("Validation and test score by fold", "Every held-out participant", "Sampling rate and sensors", "Score by activity")
    for ax, name, title in zip(axes.flat, "abcd", titles):
        letter(ax, name, -0.15, 1.15, title)
    return fig


def plot():
    with plt.rc_context(STYLE):
        fig = draw()
        fig.savefig(ROOT / "docs/assets/validation.png", dpi=400)
    return fig


if __name__ == "__main__":
    plt.close(plot())

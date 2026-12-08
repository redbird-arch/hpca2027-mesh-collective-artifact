"""Font used by every figure.

The paper figures are set in Tw Cen MT, a proprietary font that cannot be distributed.  When it
is installed it is used; otherwise the free font shipped in ``setup/fonts`` is registered and
used, which changes text widths slightly and nothing else.
"""
from pathlib import Path

PAPER_FONT = "Tw Cen MT"
FREE_FONT_FILE = Path(__file__).resolve().parents[2] / "setup/fonts/LeagueSpartan.ttf"


def font() -> str:
    from matplotlib.font_manager import FontProperties, findfont, fontManager
    try:
        findfont(FontProperties(family=PAPER_FONT), fallback_to_default=False)
        return PAPER_FONT
    except ValueError:
        fontManager.addfont(str(FREE_FONT_FILE))
        return FontProperties(fname=str(FREE_FONT_FILE)).get_name()

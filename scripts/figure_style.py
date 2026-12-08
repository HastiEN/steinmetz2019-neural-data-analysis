"""Use the reference figure's exact embedded Helvetica Neue face in all plots."""
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = ROOT / 'resources' / 'fonts' / 'HelveticaNeueLTStd-Roman.cff'
FONT_FAMILY = 'HelveticaNeueLTStd-Roman2'


def apply_reference_font():
    if not FONT_PATH.exists():
        raise FileNotFoundError('Bundled reference font missing: restore resources/fonts/HelveticaNeueLTStd-Roman.cff from the verified submission ZIP. No historical font-preparation script is required.')
    # FreeType reads the original Type 1 CFF directly. Register the face manually
    # because addfont expects an SFNT name table, which raw CFF does not contain.
    font_manager.fontManager.ttflist[:] = [
        f for f in font_manager.fontManager.ttflist if f.name != FONT_FAMILY]
    font_manager.fontManager.ttflist.insert(0, font_manager.FontEntry(
        fname=str(FONT_PATH), name=FONT_FAMILY, style='normal',
        variant='normal', weight=400, stretch='normal'))
    font_manager.fontManager._findfont_cached.cache_clear()
    mpl.rcParams.update({
        'font.family': FONT_FAMILY,
        'font.sans-serif': [FONT_FAMILY],
        'font.style': 'normal', 'font.weight': 'normal',
        'axes.titleweight': 'normal', 'axes.labelweight': 'normal',
        'axes.unicode_minus': True,
        # Embed the actual outlines in PDF; raw CFF is not a TrueType font.
        'pdf.fonttype': 3,
    })
    actual = Path(font_manager.findfont(font_manager.FontProperties(family=[FONT_FAMILY]),
                                       fallback_to_default=False))
    assert actual.resolve() == FONT_PATH.resolve(), 'Reference font was substituted'

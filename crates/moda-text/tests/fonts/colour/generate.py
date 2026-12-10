"""Original geometric COLRv0 fixtures. Regenerate with uv run --with fonttools generate.py."""
from pathlib import Path

from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen


def rectangle(left, right, top):
    pen = TTGlyphPen(None)
    if top:
        pen.moveTo((left, 0))
        pen.lineTo((left, top))
        pen.lineTo((right, top))
        pen.lineTo((right, 0))
        pen.closePath()
    return pen.glyph()


for name, advance, right, color in [
    ("Wide", 1000, 800, (1, 0, 0, 1)),
    ("Narrow", 500, 300, (0, 0, 1, 1)),
]:
    font = FontBuilder(1000, isTTF=True)
    glyphs = [".notdef", "symbol", "layer", "indicator", "flag", "tag", "end", "joined", "short"]
    font.setupGlyphOrder(glyphs)
    font.setupCharacterMap({
        0x2705: "symbol", 0x1F7E5: "symbol", 0x1F1FD: "indicator",
        0x1F3F4: "flag", 0xE0078: "tag", 0xE007F: "end",
    })
    ink = {g: rectangle(0, 0, 0) for g in glyphs}
    ink["layer"] = rectangle(100, right, 600)
    ink["short"] = rectangle(100, right, 300)
    font.setupGlyf(ink)
    font.setupHorizontalMetrics({g: (advance, 100 if g in ("layer", "short") else 0) for g in glyphs})
    font.setupHorizontalHeader(ascent=800, descent=-200)
    # Same family and style on purpose. A family-name lookup cannot distinguish these files.
    font.setupNameTable({"familyName": "Colour Probe", "styleName": "Regular", "psName": "ColourProbe" + name})
    font.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
    font.setupPost()
    features = """
        feature liga {
            sub indicator indicator by joined;
            sub flag tag end by joined;
        } liga;
        feature kern { pos symbol symbol -125; } kern;
    """
    if name == "Narrow":
        features = features.replace("sub flag tag end by joined;", "")
    addOpenTypeFeaturesFromString(font.font, features)
    font.font["COLR"] = buildCOLR({g: [(layer, 0)] for g, layer in [
        ("symbol", "layer"), ("flag", "layer"), ("joined", "short")
    ]}, version=0)
    font.font["CPAL"] = buildCPAL([[color]])
    font.font["head"].created = font.font["head"].modified = 3800000000
    font.save(Path(__file__).with_name(name + ".ttf"))

# Self-contained geometric COLRv0 probe covering single, ZWJ, modifier, flag,
# keycap, and VS16 sequences so GPU canvas emoji tests do not rely on host OS fonts.
emoji = FontBuilder(1000, isTTF=True)
emoji_glyphs = [
    ".notdef", "layer", "accent",
    "smile", "man", "woman", "girl", "boy", "zwj", "family",
    "thumb", "tone", "thumb_tone",
    "ri_u", "ri_s", "flag_us",
    "digit1", "keycap", "vs16", "keycap_one",
    "copyright", "copyright_emoji",
]
emoji.setupGlyphOrder(emoji_glyphs)
emoji.setupCharacterMap({
    0x1F642: "smile",
    0x1F468: "man", 0x1F469: "woman", 0x1F467: "girl", 0x1F466: "boy", 0x200D: "zwj",
    0x1F44D: "thumb", 0x1F3FD: "tone",
    0x1F1FA: "ri_u", 0x1F1F8: "ri_s",
    0x0031: "digit1", 0x20E3: "keycap", 0xFE0F: "vs16",
    0x00A9: "copyright",
})
emoji_ink = {g: rectangle(0, 0, 0) for g in emoji_glyphs}
emoji_ink["layer"] = rectangle(100, 900, 700)
emoji_ink["accent"] = rectangle(100, 500, 400)
emoji.setupGlyf(emoji_ink)
emoji.setupHorizontalMetrics({g: (1000, 100 if g in ("layer", "accent") else 0) for g in emoji_glyphs})
emoji.setupHorizontalHeader(ascent=800, descent=-200)
emoji.setupNameTable({"familyName": "Colour Emoji Probe", "styleName": "Regular", "psName": "ColourEmojiProbe"})
emoji.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
emoji.setupPost()
addOpenTypeFeaturesFromString(emoji.font, """
    feature liga {
        sub man zwj woman zwj girl zwj boy by family;
        sub man woman girl boy by family;
        sub thumb tone by thumb_tone;
        sub ri_u ri_s by flag_us;
        sub digit1 vs16 keycap by keycap_one;
        sub digit1 keycap by keycap_one;
        sub copyright vs16 by copyright_emoji;
    } liga;
""")
emoji.font["COLR"] = buildCOLR({
    "smile": [("layer", 0)],
    "family": [("layer", 1)],
    "thumb_tone": [("layer", 2)],
    "flag_us": [("layer", 3), ("accent", 4)],
    "keycap_one": [("layer", 5)],
    "copyright": [("layer", 6)],
    "copyright_emoji": [("layer", 6)],
}, version=0)
emoji.font["CPAL"] = buildCPAL([[
    (0.85, 0.55, 0.15, 1.0),
    (0.25, 0.55, 0.80, 1.0),
    (0.75, 0.50, 0.30, 1.0),
    (0.80, 0.20, 0.25, 1.0),
    (0.20, 0.35, 0.75, 1.0),
    (0.20, 0.65, 0.45, 1.0),
    (0.45, 0.45, 0.55, 1.0),
]])
emoji.font["head"].created = emoji.font["head"].modified = 3800000000
emoji.save(Path(__file__).with_name("Emoji.ttf"))

"""Caption looks for the 1080x1920 clip, written as ASS subtitles (libass burns them in).

A caption style is a small dict the page sends:

    {"template": "classic" | "highlight" | "box" | "pop" | "minimal" | "bold",
     "position": "bottom" | "middle" | "top",
     "words": 1-4,            words on screen at once
     "size": 70-130,          percent of the template's own size
     "color": "#ffd23f"}      accent for highlight and bold

Hindi (Devanagari) text gets a font that has its letters: Arial has none, Nirmala UI ships with Windows.
"""
from __future__ import annotations

import re
from pathlib import Path

TEMPLATES = {
    #            font size, bold, upper, outline, shadow, box, default words
    "classic":   {"size": 88, "bold": True, "upper": True, "outline": 6, "shadow": 0, "box": False, "words": 3},
    "highlight": {"size": 86, "bold": True, "upper": True, "outline": 6, "shadow": 0, "box": False, "words": 3},
    "box":       {"size": 70, "bold": True, "upper": False, "outline": 18, "shadow": 0, "box": True, "words": 4},
    "pop":       {"size": 104, "bold": True, "upper": True, "outline": 8, "shadow": 3, "box": False, "words": 1},
    "minimal":   {"size": 62, "bold": False, "upper": False, "outline": 3, "shadow": 2, "box": False, "words": 4},
    "bold":      {"size": 112, "bold": True, "upper": True, "outline": 9, "shadow": 5, "box": False, "words": 2},
}
# Where the middle of the caption sits, in % of the video height from the top. The page's Top / Middle /
# Bottom buttons are presets; its Height slider can pick any value in HEIGHT_RANGE.
POSITIONS = {"top": 15, "middle": 50, "bottom": 80}
HEIGHT_RANGE = (8, 92)
DEFAULT = {"template": "classic", "position": "bottom", "words": 3, "size": 100, "color": "#ffd23f"}
LATIN_FONT = "Arial"
DEVANAGARI_FONT = "Nirmala UI"
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
HAS_LETTER = re.compile(r"[^\W_]|[ऀ-ॿ]")  # a letter or digit in any script (matras included)


def clean_style(style) -> dict:
    style = style if isinstance(style, dict) else {}
    t = style.get("template") if style.get("template") in TEMPLATES else DEFAULT["template"]
    out = {"template": t,
           "position": style.get("position") if style.get("position") in POSITIONS else DEFAULT["position"]}
    try:
        out["words"] = min(4, max(1, int(style.get("words") or TEMPLATES[t]["words"])))
    except (TypeError, ValueError):
        out["words"] = TEMPLATES[t]["words"]
    try:
        out["size"] = min(130, max(70, int(style.get("size") or 100)))
    except (TypeError, ValueError):
        out["size"] = 100
    try:
        out["height"] = min(HEIGHT_RANGE[1], max(HEIGHT_RANGE[0], round(float(style.get("height")))))
    except (TypeError, ValueError):
        out["height"] = POSITIONS[out["position"]]
    color = str(style.get("color") or DEFAULT["color"])
    out["color"] = color.lower() if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else DEFAULT["color"]
    return out


def ass_color(hex_rgb: str, alpha: int = 0) -> str:
    """#rrggbb -> &HAABBGGRR (ASS stores blue first)."""
    r, g, b = hex_rgb[1:3], hex_rgb[3:5], hex_rgb[5:7]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def tag_color(hex_rgb: str) -> str:
    """#rrggbb -> &HBBGGRR& for an inline colour override."""
    return f"&H{hex_rgb[5:7]}{hex_rgb[3:5]}{hex_rgb[1:3]}&".upper()


def ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def clean_text(text: str, upper: bool = True) -> str:
    text = re.sub(r"[{}\\\r\n]", "", text).strip()
    return text.upper() if upper else text


def header(style: dict, devanagari: bool) -> str:
    st = clean_style(style)
    t = TEMPLATES[st["template"]]
    size = round(t["size"] * st["size"] / 100)
    font = DEVANAGARI_FONT if devanagari else LATIN_FONT
    primary = ass_color(st["color"]) if st["template"] == "bold" else "&H00FFFFFF"
    if t["box"]:
        border, outline_c, back = 3, "&H38101010", "&H38101010"   # an opaque dark box behind the words
    else:
        border, outline_c, back = 1, "&H00000000", "&H80000000"
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},{primary},&H00FFFFFF,{outline_c},{back},{-1 if t['bold'] else 0},0,0,0,100,100,0,0,{border},{t['outline']},{t['shadow']},5,70,70,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


# ---------------------------------------------------------------- watermark
# A watermark is a PNG laid over every clip by FFmpeg, under the captions:
#
#     {"kind": "logo" | "text",
#      "image": "<16 hex>.png",  uploaded through /api/logo. For text the page draws the words into
#                                this PNG at their final size, so the preview matches the clip exactly.
#      "x": 0-100, "y": 0-100,   0 = against the left / top edge, 100 = against the right / bottom edge
#      "size": 5-40,             logo width in % of the video width (text images are used as drawn)
#      "opacity": 10-100}        percent
MARK_DEFAULT = {"x": 100, "y": 0, "size": 16, "opacity": 80}
MARK_MARGIN = 0.04  # the mark keeps this fraction of the frame clear of the edges
IMAGE_ID = re.compile(r"[0-9a-f]{16}\.png")


def clean_watermark(mark) -> dict | None:
    """The watermark to draw, or None for no watermark."""
    if not isinstance(mark, dict) or mark.get("kind") not in ("text", "logo"):
        return None
    image = str(mark.get("image") or "")
    if not IMAGE_ID.fullmatch(image):
        return None
    out = {"kind": mark["kind"], "image": image}
    for k, lo, hi in (("x", 0, 100), ("y", 0, 100), ("size", 5, 40), ("opacity", 10, 100)):
        try:
            out[k] = min(hi, max(lo, round(float(mark.get(k)))))
        except (TypeError, ValueError):
            out[k] = MARK_DEFAULT[k]
    return out


def make_ass(words: list[dict], start: float, end: float, path: Path, style: dict | None = None) -> int:
    """Write the clip's captions; times relative to the clip start. Returns the number of events."""
    st = clean_style(style)
    t = TEMPLATES[st["template"]]
    # punctuation-only tokens ("-", "--") are not words: never shown alone or highlighted
    inside = [w for w in words if start <= w["s"] < end and HAS_LETTER.search(w["w"])]
    deva = any(DEVANAGARI.search(w["w"]) for w in inside)
    upper = t["upper"] and not deva
    n = st["words"]
    groups = [inside[i:i + n] for i in range(0, len(inside), n)]
    accent = tag_color(st["color"])
    place = r"{\an5\pos(540,%d)}" % round(1920 * st["height"] / 100)  # centre of the caption at this height
    lines = []
    for i, g in enumerate(groups):
        texts = [clean_text(w["w"], upper) for w in g]
        if not any(texts):
            continue
        g_s = g[0]["s"] - start
        g_e = max(g[-1]["e"], g[0]["s"] + 0.4) - start
        if i + 1 < len(groups):
            g_e = min(g_e, groups[i + 1][0]["s"] - start)
        g_e = min(g_e, end - start)
        if g_e <= g_s:
            continue
        if st["template"] == "highlight" and len(g) > 1:
            # one event per word: the spoken word in the accent colour, the rest white
            for k, w in enumerate(g):
                ws = max(g_s, w["s"] - start)
                we = g_e if k + 1 == len(g) else min(g_e, g[k + 1]["s"] - start)
                if we <= ws:
                    continue
                parts = [("{\\c" + accent + "}" + x + "{\\c&HFFFFFF&}") if j == k else x for j, x in enumerate(texts)]
                lines.append(f"Dialogue: 0,{ass_time(ws)},{ass_time(we)},Cap,,0,0,0,,{place}{' '.join(p for p in parts if p)}")
            continue
        text = " ".join(x for x in texts if x)
        if st["template"] == "pop":
            text = "{\\fscx70\\fscy70\\t(0,110,\\fscx106\\fscy106)\\t(110,180,\\fscx100\\fscy100)}" + text
        elif st["template"] == "highlight":
            text = "{\\c" + accent + "}" + text
        lines.append(f"Dialogue: 0,{ass_time(g_s)},{ass_time(g_e)},Cap,,0,0,0,,{place}{text}")
    path.write_text(header(st, deva) + "\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)

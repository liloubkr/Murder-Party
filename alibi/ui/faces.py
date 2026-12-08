"""Drawn suspect portraits: one face per character, one expression per state of mind.

A face is a small SVG built from the character's `Look` (skin, hair, outfit...) and an
expression: calm, irritated, angry, silent (arms crossed, eyes shut), lying (eyes dart,
crooked smile, sweat) or caught (wide eyes, open mouth). The animations (blinking, darting
eyes, sweat running down) are SMIL inside the SVG, so they also play when the face is used
as an `<img>` or a CSS background. Without a `Look`, one is derived from the character's id
so that every character keeps the same face.
"""

import hashlib
from typing import Literal

from alibi.scenarios.schema import Look

Expression = Literal["calm", "irritated", "angry", "silent", "lying", "caught"]
EXPRESSIONS: tuple[Expression, ...] = ("calm", "irritated", "angry", "silent", "lying", "caught")

INK = "#1f1a17"
SKIN = {
    "light": "#f3dcc4",
    "fair": "#e6c19c",
    "tan": "#c99a6e",
    "brown": "#9a6a45",
    "dark": "#6b4630",
}
HAIR = {
    "black": "#1d1a18",
    "brown": "#4a3020",
    "auburn": "#7a3a1e",
    "blonde": "#c9a25a",
    "grey": "#8c8a86",
    "white": "#d9d6cf",
}
OUTFIT = {
    "navy": "#243651",
    "burgundy": "#5c1f2a",
    "green": "#2f4a36",
    "grey": "#4a4f57",
    "black": "#1b1d22",
    "brown": "#5a3d28",
    "plum": "#4a2f4f",
    "teal": "#1f4a4f",
    "trench": "#7a6648",
}
# Light behind the head; red when the suspect loses their temper or is caught.
BACKDROP = {"angry": "#4a2320", "caught": "#5a2420"}
BACKDROP_DEFAULT = "#3a4458"

# Hair drawn behind the head (long styles, bun) and in front of it (fringe, cap of hair).
HAIR_BACK = {
    "long": "M19 26 C17 11 47 11 45 26 L47 46 C43 44 42 40 41 36 L23 36 C22 40 21 44 17 46 Z",
    "bob": "M19.5 26 C18 12 46 12 44.5 26 L45 37 C42 38 41 37 41 35 L23 35 C23 37 22 38 19 37 Z",
    "bun": "M27 13 A5 5 0 1 1 37 13 A5 5 0 1 1 27 13 Z",
}
HAIR_FRONT = {
    "short": "M21 25 C20 14 44 14 43 25 C41 19 23 19 21 25 Z",
    "slick": "M21 24 C21 13 43 13 43 24 C38 17 28 16 21 24 Z",
    "bob": "M21 24 C22 15 42 15 43 24 C38 20 26 20 21 24 Z",
    "long": "M21 25 C21 14 43 13 43 25 C39 18 30 17 26 22 C24 24 22 25 21 25 Z",
    "bun": "M21 24 C21 15 43 15 43 24 C39 19 25 19 21 24 Z",
    "bald": "M20.5 27 C20 23 21.5 21 23 21.5 L23 28 Z M43.5 27 C44 23 42.5 21 41 21.5 L41 28 Z",
    "curly": (
        "M20 25 C19 18 22 15 25 16 C26 13 30 12 32 13.5 C34 12 38 13 39 16 C42 15 45 18 44 25 "
        "C41 20 23 20 20 25 Z"
    ),
}
HATS = {
    "fedora": (
        '<ellipse cx="32" cy="19" rx="15" ry="2.6" fill="{ink}"/>'
        '<path d="M22.5 19 C22 9 42 9 41.5 19 Z" fill="{ink}"/>'
        '<rect x="22.6" y="15.6" width="18.8" height="2" fill="#5a2a22"/>'
    ),
    "cap": (
        '<path d="M21 20 C21 11.5 43 11.5 43 20 Z" fill="{ink}"/>'
        '<path d="M20 20 L44 20 Q42 23 32 23 Q22 23 20 20 Z" fill="#0d0f12"/>'
        '<circle cx="32" cy="16" r="1.3" fill="#e2a848"/>'
    ),
    "beret": (
        '<ellipse cx="30" cy="15.5" rx="12.5" ry="4.5" fill="{ink}" '
        'transform="rotate(-8 30 15.5)"/>'
        '<rect x="29.4" y="9.6" width="1.6" height="2.4" fill="{ink}"/>'
    ),
}
MOUSTACHE = "M28 32.3 Q32 30.6 36 32.3 Q34 33.7 32 32.8 Q30 33.7 28 32.3 Z"
JAW = (
    "M21.5 28 C21.5 37 26 40.5 32 40.5 C38 40.5 42.5 37 42.5 28 "
    "C41 33 38.5 36.6 32 36.6 C25.5 36.6 23 33 21.5 28 Z"
)


def _blink(eye_ry: float, delay: float) -> str:
    return (
        f'<animate attributeName="ry" values="{eye_ry};{eye_ry};0.15;{eye_ry}" '
        f'keyTimes="0;0.93;0.96;1" dur="4.6s" begin="{delay:.1f}s" repeatCount="indefinite"/>'
    )


def _eyes(expression: Expression, delay: float) -> str:
    """Eyes for the expression; calm, irritated and angry eyes blink now and then."""
    if expression == "silent":
        return (
            f'<path d="M25.8 27.4 Q27.5 28.6 29.2 27.4 M34.8 27.4 Q36.5 28.6 38.2 27.4" '
            f'stroke="{INK}" stroke-width="0.9" fill="none" stroke-linecap="round"/>'
        )
    if expression in ("lying", "caught"):
        big = expression == "caught"
        rx, ry, pupil = (2.4, 2.4, 0.8) if big else (2.1, 1.5, 1.0)
        dart = (
            ""
            if big
            else '<animateTransform attributeName="transform" type="translate" '
            'values="1.1 0;1.1 0;-1.1 0;-1.1 0;1.1 0" keyTimes="0;0.4;0.5;0.9;1" dur="2.4s" '
            'repeatCount="indefinite"/>'
        )
        whites = "".join(
            f'<ellipse cx="{x}" cy="27" rx="{rx}" ry="{ry}" fill="#f6f1e6" stroke="{INK}" '
            f'stroke-width="0.4"/>'
            for x in (27.5, 36.5)
        )
        pupils = "".join(
            f'<circle cx="{x}" cy="27" r="{pupil}" fill="{INK}"/>' for x in (27.5, 36.5)
        )
        return f"{whites}<g>{pupils}{dart}</g>"
    ry = {"calm": 1.7, "irritated": 1.1, "angry": 1.2}[expression]
    return "".join(
        f'<ellipse cx="{x}" cy="27" rx="1.4" ry="{ry}" fill="{INK}">{_blink(ry, delay)}</ellipse>'
        for x in (27.5, 36.5)
    )


BROWS: dict[Expression, str] = {
    "calm": "M24.5 22.5 Q27.5 21.3 30.5 22.5 M33.5 22.5 Q36.5 21.3 39.5 22.5",
    "irritated": "M24.5 21.6 L30.5 23.2 M33.5 23.2 L39.5 21.6",
    "angry": "M24 20.6 L30.6 24 M33.4 24 L40 20.6",
    "silent": "M24.5 23.2 L30.5 23.2 M33.5 23.2 L39.5 23.2",
    "lying": "M24.5 20.8 Q27.5 19.4 30.5 20.8 M33.5 22.6 L39.5 22.6",
    "caught": "M24.5 20.4 Q27.5 18.2 30.5 20.4 M33.5 20.4 Q36.5 18.2 39.5 20.4",
}
MOUTHS: dict[Expression, str] = {
    "calm": f'<path d="M29 34 Q32 35.6 35 34" stroke="{INK}" stroke-width="0.9" fill="none"/>',
    "irritated": f'<path d="M29.5 34.6 L34.5 34.4" stroke="{INK}" stroke-width="1" fill="none"/>',
    "angry": (
        f'<path d="M28.5 33.6 Q32 32.6 35.5 33.6 L35 35.9 Q32 35 29 35.9 Z" fill="#f6f1e6" '
        f'stroke="{INK}" stroke-width="0.7"/>'
        f'<path d="M29 34.7 L35 34.7" stroke="{INK}" stroke-width="0.4"/>'
    ),
    "silent": f'<path d="M30 34.6 L34 34.6" stroke="{INK}" stroke-width="1.4" fill="none"/>',
    "lying": (
        f'<path d="M29 34.4 Q33 35.6 35.6 33.2" stroke="{INK}" stroke-width="0.9" fill="none"/>'
    ),
    "caught": f'<ellipse cx="32" cy="35" rx="1.6" ry="2" fill="{INK}"/>',
}


def _sweat(x: float, delay: float) -> str:
    return (
        f'<path d="M{x} 19 q-2 3.2 0 4.4 q2 -1.2 0 -4.4 Z" fill="#9fd0ea" opacity="0.9">'
        f'<animateTransform attributeName="transform" type="translate" values="0 0;0 5" '
        f'dur="1.8s" begin="{delay}s" repeatCount="indefinite"/>'
        f'<animate attributeName="opacity" values="0.9;0.9;0" keyTimes="0;0.7;1" dur="1.8s" '
        f'begin="{delay}s" repeatCount="indefinite"/></path>'
    )


def _extras(expression: Expression) -> str:
    """Flushed cheeks and an anger mark, sweat drops, or crossed arms."""
    if expression == "angry":
        return (
            '<ellipse cx="24.5" cy="31" rx="2.2" ry="1.2" fill="#d0443a" opacity="0.45"/>'
            '<ellipse cx="39.5" cy="31" rx="2.2" ry="1.2" fill="#d0443a" opacity="0.45"/>'
            '<path d="M44 14 l2 2 M48 14 l-2 2 M44 18 l2 -2 M48 18 l-2 -2" stroke="#e05a4e" '
            'stroke-width="1.2" stroke-linecap="round"/>'
        )
    if expression == "lying":
        return _sweat(42.5, 0)
    if expression == "caught":
        return _sweat(42.5, 0) + _sweat(21.5, 0.9)
    return ""


def _arms(outfit: str, skin: str) -> str:
    """Arms folded across the chest: the suspect will not talk."""
    arm = 'stroke="#000" stroke-opacity="0.4" stroke-width="0.6"'
    return (
        f'<path d="M52 66 Q45 49 18 51.5 L17.5 57.5 Q38 56 45 66 Z" fill="{outfit}" {arm}/>'
        f'<path d="M12 66 Q19 49 46 51.5 L46.5 57.5 Q26 56 19 66 Z" fill="{outfit}" {arm}/>'
        f'<circle cx="17.5" cy="54.5" r="3.2" fill="{skin}"/>'
        f'<circle cx="46.5" cy="54.5" r="3.2" fill="{skin}"/>'
    )


def default_look(key: str) -> Look:
    """A stable look for a character the scenario does not describe."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    skins = ("light", "fair", "tan", "brown", "dark")
    hairs = ("short", "slick", "curly", "bob", "long", "bun")
    colours = ("black", "brown", "auburn", "blonde", "grey")
    outfits = ("navy", "burgundy", "green", "grey", "plum", "teal")
    return Look(
        skin=skins[digest[0] % len(skins)],
        hair=hairs[digest[1] % len(hairs)],
        hair_colour=colours[digest[2] % len(colours)],
        outfit=outfits[digest[3] % len(outfits)],
    )


def face_svg(key: str, look: Look | None = None, expression: Expression = "calm") -> str:
    """SVG portrait of the character `key` with the given expression."""
    look = look or default_look(key)
    skin, hair, outfit = SKIN[look.skin], HAIR[look.hair_colour], OUTFIT[look.outfit]
    # Characters do not blink in step: the delay depends on the id.
    delay = hashlib.sha256(key.encode("utf-8")).digest()[0] % 40 / 10
    backdrop = BACKDROP.get(expression, BACKDROP_DEFAULT)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">',
        '<defs><radialGradient id="light" cx="0.5" cy="0.25" r="0.8">'
        f'<stop offset="0" stop-color="{backdrop}"/><stop offset="1" stop-color="#11151c"/>'
        "</radialGradient></defs>",
        '<clipPath id="frame"><circle cx="32" cy="32" r="32"/></clipPath>',
        '<circle cx="32" cy="32" r="32" fill="url(#light)"/>',
        # Close-up: the face fills the frame, the shoulders run off its edge.
        '<g clip-path="url(#frame)">'
        '<g transform="translate(32 30) scale(1.22) translate(-32 -27)">',
    ]
    # A hat hides a bun, not hair falling to the shoulders.
    if look.hair in HAIR_BACK and not (look.hair == "bun" and look.hat != "none"):
        parts.append(f'<path d="{HAIR_BACK[look.hair]}" fill="{hair}"/>')
    parts += [
        f'<path d="M10 64 C10 48 20 43 32 43 C44 43 54 48 54 64 Z" fill="{outfit}"/>',
        '<path d="M27 43.6 L32 51 L37 43.6 Z" fill="#e8e0d0"/>',
        f'<rect x="28" y="35" width="8" height="9" fill="{skin}"/>',
        '<rect x="28" y="35" width="8" height="9" fill="#000" opacity="0.15"/>',
        f'<circle cx="21" cy="28" r="2" fill="{skin}"/>',
        f'<circle cx="43" cy="28" r="2" fill="{skin}"/>',
        f'<ellipse cx="32" cy="27" rx="11" ry="12.5" fill="{skin}"/>',
    ]
    if expression == "caught":
        parts.append('<ellipse cx="32" cy="27" rx="11" ry="12.5" fill="#9fc2e0" opacity="0.18"/>')
    if look.facial_hair == "stubble":
        parts.append(f'<path d="{JAW}" fill="{hair}" opacity="0.28"/>')
    elif look.facial_hair == "beard":
        parts.append(f'<path d="{JAW}" fill="{hair}"/>')
    if look.older:
        parts.append(
            '<path d="M27 17.6 Q32 16.8 37 17.6 M28 19.2 Q32 18.6 36 19.2 '
            'M24.6 31 Q25.4 33 26.8 34 M39.4 31 Q38.6 33 37.2 34" '
            'stroke="#000" stroke-opacity="0.25" stroke-width="0.6" fill="none"/>'
        )
    parts += [
        _eyes(expression, delay),
        f'<path d="{BROWS[expression]}" stroke="{hair if look.hair != "bald" else INK}" '
        'stroke-width="1.3" fill="none" stroke-linecap="round"/>',
        f'<path d="M32 28 L31 31.4 L32.6 31.6" stroke="{INK}" stroke-opacity="0.55" '
        'stroke-width="0.7" fill="none"/>',
    ]
    if look.facial_hair in ("moustache", "beard"):
        parts.append(f'<path d="{MOUSTACHE}" fill="{hair}"/>')
    parts.append(MOUTHS[expression])
    if look.glasses:
        parts.append(
            f'<g stroke="{INK}" stroke-width="0.8" fill="#fff" fill-opacity="0.08">'
            '<circle cx="27.5" cy="27" r="3.2"/><circle cx="36.5" cy="27" r="3.2"/>'
            '<path d="M30.7 27 L33.3 27" fill="none"/></g>'
        )
    if look.hat == "none" or look.hair == "bald":
        parts.append(f'<path d="{HAIR_FRONT[look.hair]}" fill="{hair}"/>')
    if look.hat != "none":
        parts.append(HATS[look.hat].format(ink=INK))
    parts.append(_extras(expression))
    parts.append("</g>")
    # Drawn outside the close-up, which would push the folded arms out of the frame.
    if expression == "silent":
        parts.append(_arms(outfit, skin))
    parts.append("</g></svg>")
    return "".join(parts)

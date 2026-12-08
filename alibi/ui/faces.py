"""Drawn suspect portraits: one face per character, one expression per state of mind.

A face is a small SVG built from the character's `Look` (skin, hair, outfit...) and an
expression: calm, irritated, angry, silent (arms crossed, eyes shut), lying (eyes dart,
crooked smile, sweat) or caught (wide eyes, open mouth). The face is lit like a film-noir
still: shadow on one side, a warm rim of lamp light on the other. The animations (blinking,
darting eyes, sweat running down) are SMIL inside the SVG, so they also play when the face
is used as an `<img>` or a CSS background. Without a `Look`, one is derived from the
character's id so that every character keeps the same face.
"""

import hashlib
from typing import Literal

from alibi.scenarios.schema import Look

Expression = Literal["calm", "irritated", "angry", "silent", "lying", "caught"]
EXPRESSIONS: tuple[Expression, ...] = ("calm", "irritated", "angry", "silent", "lying", "caught")

INK = "#1f1a17"
LIPS = "#5a2e26"
LAMP = "#e2a848"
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
    "auburn": "#8a3f1e",
    "blonde": "#d1a95e",
    "grey": "#8c8a86",
    "white": "#dedad2",
}
# Light hair colours need darker brows to read at small sizes.
BROW = {"blonde": "#8a6a33", "white": "#9a968f", "grey": "#5e5c58"}
IRIS = ("#5a3a22", "#7a5a2a", "#3f6a8a", "#4a6a3a", "#5e646c")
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

# The head is an ellipse centred on (32, 27), 11 wide and 12.5 high: its top is at y=14.5.
# Front hair reaches y=11 so that it always covers the crown.
HAIR_BACK = {
    "long": (
        "M20 22 C18 12 46 12 44 22 L46.5 47 C42 46 40.5 42 40 37 L24 37 C23.5 42 22 46 17.5 47 Z"
    ),
    "bob": (
        "M19.6 24 C18 12 46 12 44.4 24 L45.4 38.5 C42 39.4 40.5 38 40.4 35 L23.6 35 "
        "C23.5 38 22 39.4 18.6 38.5 Z"
    ),
    "bun": "M26.5 10.5 a5.5 5.5 0 1 1 11 0 a5.5 5.5 0 1 1 -11 0 Z",
}
HAIR_FRONT = {
    "short": (
        "M20.6 27 C19 15 26 11.4 32 11.4 C38 11.4 45 15 43.4 27 C42.6 22.4 41.2 19.6 38.4 18.6 "
        "C34.2 20 28.6 20 25.4 18.6 C22.8 19.8 21.4 23 20.6 27 Z"
    ),
    "slick": (
        "M20.6 26 C19.6 14 26 11 32.6 11 C39 11 44.6 14.6 43.4 26 C42.8 21 41 18 37 17 "
        "C32 16.4 27 17 24 18.6 C22 20 21 23 20.6 26 Z"
    ),
    "curly": (
        "M20 28 C17.4 25 18.6 20.6 21 19.6 C19.6 15.6 23.4 12.4 26.4 13.6 C27.6 10.6 31.6 9.8 "
        "33.6 11.6 C36 9.8 40 11 40.6 14 C43.6 13.6 46 17.6 43.6 20.4 C46 22 45.6 26 44 28 "
        "C43 24 41.6 21.4 39.4 20.4 C36.6 21.6 33.6 20.8 32 19.6 C30.4 20.8 27.4 21.6 24.6 20.4 "
        "C22.4 21.4 21 24 20 28 Z"
    ),
    "bob": (
        "M20 30 C18 14 26 11 32 11 C38 11 46 14 44 30 C43 25 42.6 22 41.6 21 L22.4 21 "
        "C21.4 22 21 25 20 30 Z"
    ),
    "long": (
        "M20.6 29 C18.6 14 26 11 32 11 C39 11 45.4 14 43.4 29 C42.6 23 41.6 20.6 40 19.6 "
        "C35 21.6 29 20 26 17.6 C24 20 22 23.6 20.6 29 Z"
    ),
    "bun": (
        "M20.8 25 C20 14.6 26 11.6 32 11.6 C38 11.6 44 14.6 43.2 25 C42 20 40 17.6 36 17.2 "
        "C33 17 31 17 28 17.2 C24 17.6 22 20 20.8 25 Z"
    ),
    "bald": (
        "M20.4 28 C20 24 21 21.4 22.8 20.8 L23.2 28.4 Z "
        "M43.6 28 C44 24 43 21.4 41.2 20.8 L40.8 28.4 Z"
    ),
}
# A strand of light across the hair, from the lamp.
HAIR_SHINE = {
    "short": "M24.5 15.6 Q30 12.6 36 13.6",
    "slick": "M24 16 Q29 12.8 37 13.4",
    "curly": "M25 14.6 Q30 12.4 35 13.2",
    "bob": "M23.8 16 Q30 12.4 37 13.6",
    "long": "M23.8 16.4 Q29 12.6 36 13.2",
    "bun": "M24.4 15.8 Q30 13 36 13.8",
}
HATS = {
    "fedora": (
        '<ellipse cx="32" cy="19" rx="15.5" ry="2.8" fill="{ink}"/>'
        '<path d="M22.4 19 C21.6 8.4 42.4 8.4 41.6 19 Z" fill="{ink}"/>'
        '<path d="M27 10.6 Q32 12.6 37 10.6" stroke="#000" stroke-opacity="0.5" fill="none"/>'
        '<rect x="22.5" y="15.4" width="19" height="2.2" fill="#5a2a22"/>'
    ),
    "cap": (
        '<path d="M20.6 20 C20.6 11 43.4 11 43.4 20 Z" fill="{ink}"/>'
        '<path d="M19.6 20 L44.4 20 Q42 23.6 32 23.6 Q22 23.6 19.6 20 Z" fill="#0d0f12"/>'
        '<circle cx="32" cy="15.6" r="1.4" fill="#e2a848"/>'
    ),
    "beret": (
        '<ellipse cx="30" cy="15" rx="13" ry="4.8" fill="{ink}" transform="rotate(-8 30 15)"/>'
        '<rect x="29.2" y="8.8" width="1.6" height="2.6" fill="{ink}"/>'
    ),
}
MOUSTACHE = "M27.8 32.2 Q32 30.4 36.2 32.2 Q34.2 33.8 32 32.8 Q29.8 33.8 27.8 32.2 Z"
JAW = (
    "M21.4 28 C21.4 37.2 26 40.8 32 40.8 C38 40.8 42.6 37.2 42.6 28 "
    "C41 33 38.6 36.6 32 36.6 C25.4 36.6 23 33 21.4 28 Z"
)
EYES = (27.5, 36.5)


def _lid_line(width: float, y: float, lift: float) -> str:
    return (
        f'<path d="M{-width} {y} Q0 {y - lift} {width} {y}" stroke="{INK}" stroke-width="0.7" '
        'fill="none" stroke-linecap="round"/>'
    )


def _eye(cx: float, expression: Expression, iris: str, skin: str, delay: float) -> str:
    """One eye drawn around (0, 0) and placed at (cx, 27); calm-ish eyes blink."""
    if expression == "silent":
        shut = (
            f'<path d="M-2.2 0 Q0 1.3 2.2 0" stroke="{INK}" stroke-width="0.8" fill="none" '
            'stroke-linecap="round"/>'
        )
        return f'<g transform="translate({cx} 27)">{shut}</g>'
    big = expression == "caught"
    rx, ry = (2.6, 2.4) if big else (2.3, 1.6)
    iris_r = 0.95 if big else 1.25
    pupil = (
        f'<circle r="{iris_r}" fill="{iris}"/><circle r="{iris_r * 0.5:.2f}" fill="{INK}"/>'
        '<circle cx="0.45" cy="-0.45" r="0.35" fill="#fff"/>'
    )
    if expression == "lying":
        pupil = (
            f"<g>{pupil}"
            '<animateTransform attributeName="transform" type="translate" '
            'values="1 0;1 0;-1 0;-1 0;1 0" keyTimes="0;0.4;0.5;0.9;1" dur="2.4s" '
            'repeatCount="indefinite"/></g>'
        )
    inner = 1 if cx < 32 else -1  # the side of the eye towards the nose is lower when angry
    if expression == "irritated":
        lid = f'<rect x="-2.7" y="-2" width="5.4" height="1.5" fill="{skin}"/>' + _lid_line(
            2.3, -0.4, 0.4
        )
    elif expression == "angry":
        lid = (
            f'<path d="M-2.7 -2 L2.7 -2 L2.7 {-1.2 + inner:.1f} L-2.7 {-1.2 - inner:.1f} Z" '
            f'fill="{skin}"/>'
        )
    else:
        lid = _lid_line(rx, -0.2, 2.6 if big else 1.9)
    clip = f"eye{cx:.0f}"
    eye = (
        f'<ellipse rx="{rx}" ry="{ry}" fill="#f6f1e6"/>'
        f'<clipPath id="{clip}"><ellipse rx="{rx}" ry="{ry}"/></clipPath>'
        f'<g clip-path="url(#{clip})">{pupil}</g>{lid}'
    )
    blink = ""
    if expression in ("calm", "irritated", "angry"):
        blink = (
            '<animateTransform attributeName="transform" type="scale" values="1 1;1 1;1 0.1;1 1" '
            f'keyTimes="0;0.93;0.96;1" dur="4.6s" begin="{delay:.1f}s" repeatCount="indefinite"/>'
        )
    return f'<g transform="translate({cx} 27)"><g>{eye}{blink}</g></g>'


BROWS: dict[Expression, str] = {
    "calm": "M24.4 22.6 Q27.4 21 30.6 22.2 M33.4 22.2 Q36.6 21 39.6 22.6",
    "irritated": "M24.4 21.4 Q27.6 21.8 30.6 23.2 M33.4 23.2 Q36.4 21.8 39.6 21.4",
    "angry": "M24 20.4 Q27.6 21.6 30.8 24.2 M33.2 24.2 Q36.4 21.6 40 20.4",
    "silent": "M24.4 23 Q27.4 22.6 30.6 23.2 M33.4 23.2 Q36.6 22.6 39.6 23",
    "lying": "M24.4 20.6 Q27.4 18.8 30.6 20.4 M33.4 22.4 Q36.6 21.8 39.6 22.6",
    "caught": "M24.4 20.2 Q27.4 17.8 30.6 19.8 M33.4 19.8 Q36.6 17.8 39.6 20.2",
}
MOUTHS: dict[Expression, str] = {
    "calm": (
        f'<path d="M29 33.8 Q32 35.6 35 33.8" stroke="{LIPS}" stroke-width="1" fill="none" '
        'stroke-linecap="round"/>'
    ),
    "irritated": (
        f'<path d="M29.4 34.6 Q32 34.2 34.6 34.4" stroke="{LIPS}" stroke-width="1.1" '
        'fill="none" stroke-linecap="round"/>'
    ),
    "angry": (
        f'<path d="M28.4 33.4 Q32 32.4 35.6 33.4 L35 36 Q32 35.2 29 36 Z" fill="#f6f1e6" '
        f'stroke="{LIPS}" stroke-width="0.8" stroke-linejoin="round"/>'
        f'<path d="M28.8 34.7 L35.2 34.7" stroke="{LIPS}" stroke-width="0.4"/>'
    ),
    "silent": (
        f'<path d="M30 34.6 L34 34.6" stroke="{LIPS}" stroke-width="1.5" fill="none" '
        'stroke-linecap="round"/>'
    ),
    "lying": (
        f'<path d="M29 34.4 Q33 35.6 35.6 33" stroke="{LIPS}" stroke-width="1" fill="none" '
        'stroke-linecap="round"/>'
    ),
    "caught": f'<ellipse cx="32" cy="35" rx="1.6" ry="2.1" fill="{LIPS}"/>',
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
    """Anger mark, or sweat drops."""
    if expression == "angry":
        return (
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


def _body(outfit: str, skin: str) -> str:
    """Neck, jacket with lapels over a shirt, shoulder caught by the lamp."""
    return (
        f'<rect x="28" y="34" width="8" height="11" fill="{skin}"/>'
        '<ellipse cx="32" cy="39.8" rx="6" ry="2.4" fill="#000" opacity="0.2"/>'
        f'<path d="M8 64 C8 49 18 44.4 32 44.4 C46 44.4 56 49 56 64 Z" fill="{outfit}"/>'
        '<path d="M27.4 44.4 L32 53 L36.6 44.4 Z" fill="#e8e0d0"/>'
        '<path d="M27.4 44.4 L32 53 L29.4 57.4 L23.4 46.2 Z M36.6 44.4 L32 53 L34.6 57.4 '
        'L40.6 46.2 Z" fill="#000" opacity="0.25"/>'
        f'<path d="M10.5 60 C11.5 51 18.5 46.6 26 45.4" stroke="{LAMP}" stroke-opacity="0.35" '
        'stroke-width="1.2" fill="none"/>'
    )


def _head(skin: str) -> str:
    """Ears and face."""
    return (
        f'<ellipse cx="21" cy="28" rx="1.9" ry="2.7" fill="{skin}"/>'
        f'<ellipse cx="43" cy="28" rx="1.9" ry="2.7" fill="{skin}"/>'
        '<ellipse cx="43" cy="28" rx="0.9" ry="1.5" fill="#000" opacity="0.15"/>'
        f'<ellipse cx="32" cy="27" rx="11" ry="12.5" fill="{skin}"/>'
    )


def _lighting(expression: Expression) -> str:
    """Film-noir light on the face: shadow on the right, lamp rim on the left, cheeks, nose."""
    blush = 0.45 if expression == "angry" else 0.12
    pale = (
        '<ellipse cx="32" cy="27" rx="11" ry="12.5" fill="#9fc2e0" opacity="0.18"/>'
        if expression == "caught"
        else ""
    )
    return (
        f"{pale}"
        '<ellipse cx="32" cy="27" rx="11" ry="12.5" fill="url(#shade)"/>'
        f'<path d="M23.4 18 A11 12.5 0 0 0 23 36" stroke="{LAMP}" stroke-opacity="0.55" '
        'stroke-width="0.9" fill="none"/>'
        f'<ellipse cx="24.8" cy="31.2" rx="2.2" ry="1.2" fill="#d0443a" opacity="{blush}"/>'
        f'<ellipse cx="39.2" cy="31.2" rx="2.2" ry="1.2" fill="#d0443a" opacity="{blush}"/>'
        '<path d="M32.4 27.6 L33.2 31 Q32.4 31.8 31.2 31.4" stroke="#000" stroke-opacity="0.3" '
        'stroke-width="0.7" fill="none" stroke-linecap="round"/>'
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
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    iris = IRIS[digest[4] % len(IRIS)]
    # Characters do not blink in step: the delay depends on the id.
    delay = digest[0] % 40 / 10
    backdrop = BACKDROP.get(expression, BACKDROP_DEFAULT)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">',
        '<defs><radialGradient id="light" cx="0.35" cy="0.2" r="0.85">'
        f'<stop offset="0" stop-color="{backdrop}"/><stop offset="1" stop-color="#11151c"/>'
        "</radialGradient>"
        '<linearGradient id="shade" x1="0" x2="1"><stop offset="0.45" stop-color="#000" '
        'stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity="0.32"/>'
        "</linearGradient>"
        '<clipPath id="frame"><circle cx="32" cy="32" r="32"/></clipPath>'
        # Under a hat only the hair below its brim shows.
        '<clipPath id="underhat"><rect x="0" y="18.6" width="64" height="50"/></clipPath>'
        "</defs>",
        '<circle cx="32" cy="32" r="32" fill="url(#light)"/>',
        # Close-up: the face fills the frame, the shoulders run off its edge.
        '<g clip-path="url(#frame)">'
        '<g transform="translate(32 30) scale(1.22) translate(-32 -27)">',
    ]
    # A hat hides a bun, not hair falling to the shoulders.
    if look.hair in HAIR_BACK and not (look.hair == "bun" and look.hat != "none"):
        parts.append(f'<path d="{HAIR_BACK[look.hair]}" fill="{hair}"/>')
        parts.append(f'<path d="{HAIR_BACK[look.hair]}" fill="#000" opacity="0.25"/>')
    parts += [_body(outfit, skin), _head(skin)]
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
    parts.append(_lighting(expression))
    parts += [_eye(cx, expression, iris, skin, delay) for cx in EYES]
    parts.append(
        f'<path d="{BROWS[expression]}" stroke="{BROW.get(look.hair_colour, hair)}" '
        'stroke-width="1.5" fill="none" stroke-linecap="round"/>'
    )
    if look.facial_hair in ("moustache", "beard"):
        parts.append(f'<path d="{MOUSTACHE}" fill="{hair}"/>')
    parts.append(MOUTHS[expression])
    if look.glasses:
        parts.append(
            f'<g stroke="{INK}" stroke-width="0.8" fill="#fff" fill-opacity="0.08">'
            '<circle cx="27.5" cy="27" r="3.4"/><circle cx="36.5" cy="27" r="3.4"/>'
            '<path d="M30.9 27 L33.1 27" fill="none"/></g>'
        )
    under_hat = ' clip-path="url(#underhat)"' if look.hat != "none" else ""
    parts.append(f'<path d="{HAIR_FRONT[look.hair]}" fill="{hair}"{under_hat}/>')
    if look.hair in HAIR_SHINE and not under_hat:
        parts.append(
            f'<path d="{HAIR_SHINE[look.hair]}" stroke="#fff" stroke-opacity="0.22" '
            'stroke-width="1.4" fill="none" stroke-linecap="round"/>'
        )
    elif look.hair == "bald":
        parts.append('<ellipse cx="28" cy="17.4" rx="3.4" ry="1.4" fill="#fff" opacity="0.25"/>')
    if look.hat != "none":
        parts.append(HATS[look.hat].format(ink=INK))
    parts.append(_extras(expression))
    parts.append("</g>")
    # Drawn outside the close-up, which would push the folded arms out of the frame.
    if expression == "silent":
        parts.append(_arms(outfit, skin))
    parts.append("</g></svg>")
    return "".join(parts)

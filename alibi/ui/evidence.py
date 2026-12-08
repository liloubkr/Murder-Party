"""Animated pictures played when a clue is found, one per kind of clue.

Each picture is a small SVG animated with SMIL, so it plays inside an `<img>`: a chalk
outline is drawn for a body, a blade catches the light, a poison bottle bubbles, a paper
unfolds, coins fall, a photograph develops, a padlock springs open, a magnifying glass
sweeps over a print or an object.
"""

from alibi.scenarios.schema import ClueKind

AMBER = "#e2a848"
PAPER = "#ebe3d2"
INK = "#1f1a17"

MAGNIFIER = (
    '<g><circle cx="0" cy="0" r="16" fill="#9fd0ea" fill-opacity="0.15" stroke="{amber}" '
    'stroke-width="4"/><path d="M11 11 L26 26" stroke="{amber}" stroke-width="6" '
    'stroke-linecap="round"/>'
    '<animateTransform attributeName="transform" type="translate" '
    'values="{path}" dur="2.4s" fill="freeze"/></g>'
)


def _magnifier(path: str) -> str:
    return MAGNIFIER.format(amber=AMBER, path=path)


ART: dict[ClueKind, str] = {
    "body": (
        f'<path d="M60 18 a9 9 0 1 1 -0.1 0 M60 36 L60 70 M60 44 L36 58 M60 44 L86 34 '
        f'M60 70 L42 100 M60 70 L80 98" stroke="{PAPER}" stroke-width="3.5" fill="none" '
        'stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="320" '
        'stroke-dashoffset="320">'
        '<animate attributeName="stroke-dashoffset" from="320" to="0" dur="2s" fill="freeze"/>'
        "</path>"
    ),
    "weapon": (
        '<g transform="rotate(-35 60 60)">'
        f'<path d="M58 14 L62 14 L66 74 L54 74 Z" fill="#c9ccd2"/>'
        f'<rect x="46" y="74" width="28" height="6" rx="2" fill="{AMBER}"/>'
        '<rect x="55" y="80" width="10" height="26" rx="3" fill="#5a3d28"/>'
        '<rect x="40" y="10" width="8" height="70" fill="#fff" opacity="0.7">'
        '<animate attributeName="x" values="40;76" dur="0.9s" begin="0.4s" fill="freeze"/>'
        '<animate attributeName="opacity" values="0;0.8;0" dur="0.9s" begin="0.4s" '
        'fill="freeze"/></rect></g>'
    ),
    "poison": (
        f'<path d="M50 16 H70 V38 L84 60 V100 H36 V60 L50 38 Z" fill="#2f4a36" '
        f'stroke="{PAPER}" stroke-width="2.5"/>'
        '<path d="M38 70 H82 V98 H38 Z" fill="#7bd36a" opacity="0.75"/>'
        f'<circle cx="60" cy="56" r="7" fill="{PAPER}"/>'
        f'<path d="M56 55 h2 M62 55 h2 M57 60 h6" stroke="{INK}" stroke-width="1.5"/>'
        + "".join(
            f'<circle cx="{x}" cy="96" r="{r}" fill="#c8f5b8">'
            f'<animate attributeName="cy" values="96;66" dur="1.4s" begin="{b}s" '
            'repeatCount="indefinite"/>'
            f'<animate attributeName="opacity" values="1;0" dur="1.4s" begin="{b}s" '
            'repeatCount="indefinite"/></circle>'
            for x, r, b in ((50, 3, 0), (62, 2.5, 0.5), (72, 3.5, 0.9))
        )
    ),
    "document": (
        '<g transform="translate(60 60)"><g>'
        f'<rect x="-30" y="-40" width="60" height="80" fill="{PAPER}"/>'
        + "".join(
            f'<path d="M-22 {y} H22" stroke="{INK}" stroke-width="2" stroke-dasharray="44" '
            f'stroke-dashoffset="44"><animate attributeName="stroke-dashoffset" from="44" '
            f'to="0" dur="0.4s" begin="{b}s" fill="freeze"/></path>'
            for y, b in ((-26, 0.7), (-14, 0.95), (-2, 1.2), (10, 1.45), (22, 1.7))
        )
        + '<animateTransform attributeName="transform" type="scale" values="1 0.05;1 1" '
        'dur="0.6s" fill="freeze"/></g></g>'
    ),
    "money": "".join(
        f'<g><ellipse cx="60" cy="{y}" rx="24" ry="7" fill="{AMBER}" stroke="#8a5e1c" '
        f'stroke-width="2"/><animateTransform attributeName="transform" type="translate" '
        f'values="0 -110;0 0;0 -6;0 0" keyTimes="0;0.6;0.8;1" dur="0.7s" begin="{b}s" '
        'fill="freeze"/></g>'
        for y, b in ((98, 0), (88, 0.3), (78, 0.6), (68, 0.9), (58, 1.2))
    ),
    "photo": (
        f'<rect x="26" y="18" width="68" height="84" fill="{PAPER}"/>'
        '<rect x="32" y="24" width="56" height="56" fill="#fff">'
        '<animate attributeName="fill" values="#ffffff;#3a4458" dur="2s" fill="freeze"/></rect>'
        '<g opacity="0"><circle cx="60" cy="46" r="10" fill="#1d1a18"/>'
        '<path d="M42 80 C42 64 78 64 78 80 Z" fill="#1d1a18"/>'
        '<animate attributeName="opacity" values="0;1" dur="2s" fill="freeze"/></g>'
    ),
    "lock": (
        '<g><path d="M44 54 V40 a16 16 0 0 1 32 0 V54" stroke="#c9ccd2" stroke-width="8" '
        'fill="none"/><animateTransform attributeName="transform" type="translate" '
        'values="0 0;0 0;0 -14" keyTimes="0;0.5;1" dur="1.2s" fill="freeze"/></g>'
        f'<rect x="36" y="54" width="48" height="44" rx="6" fill="{AMBER}"/>'
        f'<circle cx="60" cy="72" r="5" fill="{INK}"/><rect x="58" y="74" width="4" height="12" '
        f'fill="{INK}"/>'
    ),
    "trace": (
        "".join(
            f'<path d="M60 {60 - r} a{r} {r * 1.25} 0 1 1 -0.1 0" stroke="{PAPER}" '
            'stroke-width="2.5" fill="none"/>'
            for r in (6, 12, 18, 24, 30)
        )
        + _magnifier("-30 -30;150 90;60 60")
    ),
    "object": (
        f'<rect x="34" y="50" width="52" height="40" rx="4" fill="#5a3d28" stroke="{PAPER}" '
        'stroke-width="2"/>'
        f'<rect x="34" y="50" width="52" height="10" fill="{AMBER}" opacity="0.7"/>'
        + _magnifier("150 20;-20 80;60 66")
    ),
}


def clue_art(kind: ClueKind) -> str:
    """SVG animation for a clue of this kind, on a dark round backdrop."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">'
        '<defs><radialGradient id="glow" cx="0.5" cy="0.45" r="0.6">'
        '<stop offset="0" stop-color="#3a3020"/><stop offset="1" stop-color="#11151c"/>'
        '</radialGradient><clipPath id="frame"><circle cx="60" cy="60" r="60"/></clipPath>'
        "</defs>"
        '<circle cx="60" cy="60" r="60" fill="url(#glow)"/>'
        f'<g clip-path="url(#frame)">{ART[kind]}</g></svg>'
    )

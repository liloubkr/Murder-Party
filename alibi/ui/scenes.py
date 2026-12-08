"""Night-scene banners for the case folders: one small inline SVG per kind of setting.

The setting is picked from the scenario's themes, so a new scenario gets a banner without
any asset; an unknown setting falls back to a street lamp in the rain.
"""

SKY = (
    '<defs><linearGradient id="sky-{key}" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#1c2433"/><stop offset="1" stop-color="#0b0e13"/>'
    "</linearGradient></defs>"
    '<rect width="320" height="110" fill="url(#sky-{key})"/>'
)
MOON = (
    '<circle cx="262" cy="30" r="15" fill="#e2a848" opacity="0.9"/>'
    '<circle cx="268" cy="26" r="13" fill="#1a2130"/>'
)

SILHOUETTE = "#05070a"
LIGHT = "#e2a848"

MANOR = (
    f'<path d="M40 110 V62 L70 40 L100 62 V52 H112 V70 L130 58 L190 58 L230 30 L270 58 V110 Z"'
    f' fill="{SILHOUETTE}"/>'
    f'<rect x="200" y="20" width="8" height="34" fill="{SILHOUETTE}"/>'
    f'<rect x="60" y="72" width="8" height="12" fill="{LIGHT}"/>'
    f'<rect x="150" y="74" width="8" height="12" fill="{LIGHT}" opacity="0.6"/>'
    f'<rect x="226" y="70" width="8" height="12" fill="{LIGHT}"/>'
    f'<rect x="0" y="104" width="320" height="6" fill="{SILHOUETTE}"/>'
)
TRAIN = (
    f'<rect x="0" y="96" width="320" height="4" fill="#2a3242"/>'
    f'<path d="M24 92 V66 H70 V54 H84 V66 H96 V92 Z" fill="{SILHOUETTE}"/>'
    f'<rect x="100" y="62" width="96" height="30" rx="3" fill="{SILHOUETTE}"/>'
    f'<rect x="200" y="62" width="96" height="30" rx="3" fill="{SILHOUETTE}"/>'
    + "".join(
        f'<rect x="{x}" y="70" width="12" height="9" fill="{LIGHT}" opacity="{o}"/>'
        for x, o in ((110, 0.9), (132, 0.5), (154, 0.9), (176, 0.3), (210, 0.9), (254, 0.7))
    )
    + '<path d="M76 52 C70 40 84 34 78 22" stroke="#3a4252" stroke-width="5" fill="none"'
    ' stroke-linecap="round"/>'
)
LIGHTHOUSE = (
    f'<path d="M150 0 L60 34 L60 46 Z" fill="{LIGHT}" opacity="0.18"/>'
    f'<path d="M140 104 L148 44 H164 L172 104 Z" fill="{SILHOUETTE}"/>'
    f'<rect x="146" y="34" width="20" height="10" fill="{LIGHT}"/>'
    f'<path d="M144 34 L156 24 L168 34 Z" fill="{SILHOUETTE}"/>'
    f'<path d="M0 100 Q40 92 80 100 T160 100 T240 100 T320 100 V110 H0 Z" fill="#141b27"/>'
    f'<path d="M100 104 Q130 94 156 100 Q190 92 230 104 V110 H100 Z" fill="{SILHOUETTE}"/>'
)
THEATRE = (
    f'<path d="M0 0 H320 V14 Q240 30 160 14 Q80 30 0 14 Z" fill="#5c1a17"/>'
    f'<path d="M0 0 H34 Q26 60 40 110 H0 Z" fill="#7a221d"/>'
    f'<path d="M320 0 H286 Q294 60 280 110 H320 Z" fill="#7a221d"/>'
    f'<path d="M160 10 L118 104 H202 Z" fill="{LIGHT}" opacity="0.16"/>'
    f'<rect x="40" y="100" width="240" height="10" fill="{SILHOUETTE}"/>'
    f'<circle cx="160" cy="80" r="9" fill="{SILHOUETTE}"/>'
    f'<path d="M146 100 Q160 82 174 100 Z" fill="{SILHOUETTE}"/>'
)
STREET = (
    f'<rect x="0" y="100" width="320" height="10" fill="{SILHOUETTE}"/>'
    f'<rect x="156" y="36" width="5" height="66" fill="{SILHOUETTE}"/>'
    f'<path d="M150 36 H168 L164 26 H154 Z" fill="{SILHOUETTE}"/>'
    f'<path d="M158 38 L124 100 H194 Z" fill="{LIGHT}" opacity="0.15"/>'
    + "".join(
        f'<line x1="{x}" y1="{y}" x2="{x - 4}" y2="{y + 10}" stroke="#3a4252" stroke-width="1"/>'
        for x, y in ((40, 20), (80, 50), (110, 14), (210, 40), (240, 70), (290, 24), (60, 80))
    )
)
# Art per setting; indoor settings get no moon.
SETTINGS = {
    "manor": MOON + MANOR,
    "train": MOON + TRAIN,
    "lighthouse": MOON + LIGHTHOUSE,
    "island": MOON + LIGHTHOUSE,
    "theatre": THEATRE,
}


def scene_banner(key: str, themes: list[str]) -> str:
    """Inline SVG banner for a case; `key` keeps gradient ids unique on the page."""
    art = next((SETTINGS[theme] for theme in themes if theme in SETTINGS), MOON + STREET)
    return (
        f'<svg class="alibi-scene" viewBox="0 0 320 110" preserveAspectRatio="xMidYMid slice"'
        f' xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{SKY.format(key=key)}{art}</svg>'
    )

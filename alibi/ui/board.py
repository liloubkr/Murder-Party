"""Evidence board: a cork board drawn as SVG, suspects pinned at the top, clues below.

A red string joins a clue to a suspect when the notebook links them: the suspect gave the
clue away (thin string) or was caught lying by it (thick string). Only notebook entries are
used, so the board shows what the player has learned and nothing more.
"""

import hashlib
import textwrap
from collections.abc import Sequence
from html import escape
from typing import Literal

from pydantic import BaseModel

from alibi.engine.state import Notebook

WIDTH, HEIGHT = 960, 560
PHOTO_W, PHOTO_H, PHOTO_Y = 130, 150, 40
NOTE_W, NOTE_H, NOTE_Y = 150, 100, 360
NOTE_COLOURS = ("#f7e7a1", "#f3d9b1", "#e8efc0", "#f6d3c9")
LinkKind = Literal["source", "lie"]


class Pin(BaseModel):
    """Something pinned on the board: a suspect (with a picture URI) or a clue."""

    id: str
    label: str
    picture: str = ""


class Link(BaseModel):
    """A string between a clue and a suspect."""

    clue_id: str
    suspect_id: str
    kind: LinkKind


def board_links(notebook: Notebook) -> list[Link]:
    """Strings from the notebook: who gave each clue away, and whose lie it broke."""
    links: dict[tuple[str, str], Link] = {}
    for entry in notebook.entries:
        if not (entry.clue_id and entry.suspect_id):
            continue
        key = (entry.clue_id, entry.suspect_id)
        if entry.kind == "contradiction":
            links[key] = Link(clue_id=entry.clue_id, suspect_id=entry.suspect_id, kind="lie")
        elif entry.kind == "clue" and key not in links:
            links[key] = Link(clue_id=entry.clue_id, suspect_id=entry.suspect_id, kind="source")
    return list(links.values())


def _tilt(key: str) -> int:
    """Small stable rotation (-4 to 4 degrees) so that the board looks hand-pinned."""
    return hashlib.sha256(key.encode("utf-8")).digest()[0] % 9 - 4


def _centres(count: int) -> list[float]:
    step = WIDTH / max(count, 1)
    return [step * (i + 0.5) for i in range(count)]


def _lines(text: str, width: int, rows: int) -> list[str]:
    lines = textwrap.wrap(text, width) or [""]
    if len(lines) > rows:
        lines = lines[:rows]
        lines[-1] = lines[-1][: width - 1].rstrip() + "…"
    return lines


def _photo(pin: Pin, x: float) -> str:
    left = x - PHOTO_W / 2
    name = "".join(
        f'<tspan x="{x:.0f}" dy="{0 if i == 0 else 15}">{escape(line)}</tspan>'
        for i, line in enumerate(_lines(pin.label, 16, 2))
    )
    picture = (
        f'<image href="{pin.picture}" x="{left + 15:.0f}" y="{PHOTO_Y + 12}" '
        f'width="{PHOTO_W - 30}" height="{PHOTO_W - 30}"/>'
        if pin.picture
        else ""
    )
    return (
        f'<g transform="rotate({_tilt(pin.id)} {x:.0f} {PHOTO_Y + PHOTO_H / 2:.0f})">'
        f'<rect x="{left:.0f}" y="{PHOTO_Y}" width="{PHOTO_W}" height="{PHOTO_H}" '
        'fill="#fbf6ea" filter="url(#shadow)"/>'
        f"{picture}"
        f'<text x="{x:.0f}" y="{PHOTO_Y + PHOTO_W - 2}" class="name">{name}</text></g>'
    )


def _note(pin: Pin, x: float, index: int) -> str:
    left = x - NOTE_W / 2
    text = "".join(
        f'<tspan x="{x:.0f}" dy="{0 if i == 0 else 17}">{escape(line)}</tspan>'
        for i, line in enumerate(_lines(pin.label, 17, 3))
    )
    colour = NOTE_COLOURS[index % len(NOTE_COLOURS)]
    return (
        f'<g transform="rotate({_tilt(pin.id)} {x:.0f} {NOTE_Y + NOTE_H / 2:.0f})">'
        f'<rect x="{left:.0f}" y="{NOTE_Y}" width="{NOTE_W}" height="{NOTE_H}" '
        f'fill="{colour}" filter="url(#shadow)"/>'
        f'<text x="{x:.0f}" y="{NOTE_Y + 35}" class="clue">{text}</text></g>'
    )


def _pin(x: float, y: float) -> str:
    return (
        f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="#9b2c1f" stroke="#5e1a12"/>'
        f'<circle cx="{x - 2:.0f}" cy="{y - 2:.0f}" r="2" fill="#f1b8ad"/>'
    )


def board_svg(suspects: Sequence[Pin], clues: Sequence[Pin], links: Sequence[Link]) -> str:
    """The whole board as an inline, responsive SVG."""
    suspect_x = dict(zip([s.id for s in suspects], _centres(len(suspects)), strict=True))
    clue_x = dict(zip([c.id for c in clues], _centres(len(clues)), strict=True))
    strings = "".join(
        f'<path d="M{clue_x[link.clue_id]:.0f} {NOTE_Y + 8} '
        f"Q{(clue_x[link.clue_id] + suspect_x[link.suspect_id]) / 2:.0f} "
        f'{(NOTE_Y + PHOTO_Y) / 2 + 60:.0f} {suspect_x[link.suspect_id]:.0f} {PHOTO_Y + 8}" '
        f'class="string {link.kind}"/>'
        for link in links
        if link.clue_id in clue_x and link.suspect_id in suspect_x
    )
    photos = "".join(_photo(pin, suspect_x[pin.id]) for pin in suspects)
    notes = "".join(_note(pin, clue_x[pin.id], i) for i, pin in enumerate(clues))
    pins = "".join(_pin(x, PHOTO_Y + 8) for x in suspect_x.values()) + "".join(
        _pin(x, NOTE_Y + 8) for x in clue_x.values()
    )
    empty = (
        f'<text x="{WIDTH / 2:.0f}" y="{NOTE_Y + 50}" class="clue">No evidence pinned yet.</text>'
        if not clues
        else ""
    )
    return (
        f'<svg class="alibi-board" xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Evidence board">'
        '<defs><pattern id="cork" width="24" height="24" patternUnits="userSpaceOnUse">'
        '<rect width="24" height="24" fill="#b98a5a"/>'
        '<circle cx="5" cy="7" r="1.6" fill="#a87a4c"/>'
        '<circle cx="17" cy="15" r="1.3" fill="#c79a69"/>'
        '<circle cx="11" cy="20" r="1" fill="#9c6f43"/>'
        '</pattern><filter id="shadow"><feDropShadow dx="2" dy="3" stdDeviation="2" '
        'flood-opacity="0.35"/></filter></defs>'
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="10" fill="url(#cork)" '
        'stroke="#7a5432" stroke-width="10"/>'
        f"{strings}{photos}{notes}{empty}{pins}</svg>"
    )

"""HTML fragments of the detective-dossier style (classes defined in `app/style.css`).

Every piece of text is escaped: scenario and player text never becomes markup. Portraits
are a scenario-provided image when one exists, else a drawn face (`alibi.ui.faces`) whose
expression follows the suspect's state of mind.
"""

import base64
from collections.abc import Sequence
from html import escape
from pathlib import Path

from alibi.engine.api import Outcome
from alibi.scenarios.schema import ClueKind, Look
from alibi.storage.db import LeaderboardRow
from alibi.ui.casefile import Event, LieReport, MissedClue
from alibi.ui.evidence import clue_art
from alibi.ui.faces import Expression, face_svg
from alibi.ui.scenes import scene_banner
from alibi.ui.view import LibraryCard, Rank, SuspectNotes

STAMPS: dict[Outcome, tuple[str, str]] = {
    "solved": ("CASE CLOSED", ""),
    "insufficient_evidence": ("NOT ENOUGH EVIDENCE", " cold"),
    "wrong_suspect": ("WRONG SUSPECT", " cold"),
}
# Seconds between words of a reply being typed: fast enough not to make the player wait.
TYPING_PACE = 0.04
OUTCOME_SHORT = {
    "solved": "solved",
    "insufficient_evidence": "weak evidence",
    "wrong_suspect": "wrong suspect",
}
IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def masthead(tagline: str) -> str:
    """Title block of the home screen."""
    return (
        '<div class="alibi-masthead"><div class="name">Alibi</div>'
        f'<div class="tagline">{escape(tagline)}</div></div>'
    )


def how_to_play(steps: Sequence[tuple[str, str]]) -> str:
    """Numbered steps of a case, shown on the home screen before the player signs in."""
    cards = "".join(
        f'<div class="step"><div class="number">{index}</div>'
        f'<div class="title">{escape(title)}</div><div class="text">{escape(text)}</div></div>'
        for index, (title, text) in enumerate(steps, start=1)
    )
    return f'<div class="alibi-steps">{cards}</div>'


def case_teaser(key: str, title: str, themes: list[str], difficulty: str) -> str:
    """A closed case folder: night scene, level and title, before the player signs in."""
    level = escape(difficulty)
    return (
        f'<div class="alibi-folder teaser">{scene_banner(key, themes)}'
        f'<div class="body"><span class="alibi-level {level.lower()}">{level}</span>'
        f'<div class="title">{escape(title)}</div></div></div>'
    )


def case_folder(card: LibraryCard) -> str:
    """One case of the library: a night scene of its setting above the file."""
    solved = f", solved {card.solve_rate:.0%}" if card.solve_rate is not None else ""
    meta = (
        f"about {card.minutes} min &middot; {escape(', '.join(card.themes))}<br>"
        f"{'played' if card.played else 'new case'} &middot; {card.plays} game(s){solved}"
    )
    level = escape(card.difficulty)
    stamp = '<span class="alibi-stamp">RECOMMENDED</span>' if card.recommended else ""
    reasons = ""
    if card.recommended and card.reasons:
        items = "".join(f"<li>{escape(reason)}</li>" for reason in card.reasons)
        reasons = f'<ul class="reasons">{items}</ul>'
    return (
        f'<div class="alibi-folder">{scene_banner(card.scenario_id, card.themes)}{stamp}'
        f'<div class="body"><span class="alibi-level {level.lower()}">{level}</span>'
        f'<div class="title">{escape(card.title)}</div>'
        f'<div class="meta">{meta}</div>{reasons}</div></div>'
    )


def initials(name: str) -> str:
    """Up to two initials, skipping titles such as Mr or Lady."""
    titles = {"mr", "mrs", "miss", "ms", "dr", "sir", "lady", "lord", "madam"}
    words = [w for w in name.replace(".", " ").split() if w.lower() not in titles]
    return "".join(w[0].upper() for w in (words[:1] + words[-1:] if len(words) > 1 else words))


def portrait_uri(
    key: str, image: Path | None = None, look: Look | None = None, expression: Expression = "calm"
) -> str:
    """Data URI of the character's picture: `image` if it exists, else the drawn face."""
    if image is not None and image.is_file() and image.suffix.lower() in IMAGE_TYPES:
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        return f"data:{IMAGE_TYPES[image.suffix.lower()]};base64,{data}"
    svg = base64.b64encode(face_svg(key, look, expression).encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{svg}"


def portrait(
    key: str, image: Path | None = None, look: Look | None = None, expression: Expression = "calm"
) -> str:
    """`<img>` of the character, from `portrait_uri`."""
    uri = portrait_uri(key, image, look, expression)
    return f'<img class="alibi-portrait {expression}" src="{uri}" alt="">'


def chip_style(key: str, image_uri: str, border: str) -> str:
    """CSS putting a portrait inside the button whose Streamlit key is `key`.

    Streamlit buttons only take text and icons; the portrait is drawn as a background
    image of the button found through its key class.
    """
    if not image_uri.startswith("data:image/") or not border.startswith("#"):
        raise ValueError("chip styles take a data URI and a hex colour")
    return (
        f".st-key-{key} button {{ background-image: url('{image_uri}'); "
        f"border-color: {border} !important; }}"
    )


def suspect_badge(name: str, role: str, picture: str, extra: str = "", mood: str = "") -> str:
    """Portrait, name and role above the conversation.

    `extra` is trusted markup (a gauge); `mood` (calm, irritated, angry, silent) colours the
    light around the portrait.
    """
    kind = f" mood-{mood}" if mood else ""
    return (
        f'<div class="alibi-badge{kind}">{picture}'
        f'<div><div class="name">{escape(name)}</div>'
        f'<div class="role">{escape(role)}</div>{extra}</div></div>'
    )


def gauge(label: str, level: float, silent: bool = False) -> str:
    """Temper bar shown under the suspect's name; flagged when the suspect refuses to talk."""
    width = round(max(0.0, min(level, 1.0)) * 100)
    kind = " silent" if silent else ""
    return (
        f'<div class="alibi-gauge{kind}"><div class="bar"><span style="width:{width}%"></span>'
        f'</div><div class="label">Temper: {escape(label)}</div></div>'
    )


def clue_reveal(clues: Sequence[tuple[str, str, ClueKind]]) -> str:
    """Full-screen moment for clues just found: animated picture, name and description.

    Each clue is `(name, description, kind)`. The overlay fades out on its own and never
    blocks a click (`pointer-events: none` in the stylesheet).
    """
    cards = ""
    for name, description, kind in clues:
        art = base64.b64encode(clue_art(kind).encode("utf-8")).decode("ascii")
        cards += (
            f'<div class="card kind-{kind}"><img src="data:image/svg+xml;base64,{art}" alt="">'
            '<div class="label">NEW EVIDENCE</div>'
            f'<div class="name">{escape(name)}</div><div class="text">{escape(description)}</div>'
            "</div>"
        )
    return f'<div class="alibi-reveal-overlay">{cards}</div>'


def bubble(
    text: str,
    speaker: str,
    picture: str,
    mine: bool,
    caught: bool = False,
    new_clues: Sequence[str] = (),
    exhibit: str | None = None,
    confronted: str | None = None,
    tell: str | None = None,
    typed: bool = False,
    slip: bool = False,
) -> str:
    """One chat message: the inspector's on the right, the suspect's on the left.

    Args:
        text: Message text.
        speaker: Name shown above the text.
        picture: Portrait fragment from `portrait`.
        mine: True for the inspector's messages.
        caught: The reply admits a lie: red bubble with a CONTRADICTION stamp.
        new_clues: Names of the clues this reply revealed, shown as tags.
        exhibit: Name of the clue the inspector shows with this message.
        confronted: Another suspect's statement the inspector quotes.
        tell: Stage direction betraying a lie, shown in italics under the reply.
        typed: Reveal the text word by word, as if being typed (the latest reply).
        slip: The angry suspect let a fact slip about someone else: tagged as such.
    """
    side = "right" if mine else "left"
    kind = " caught" if caught else ""
    stamp = '<span class="alibi-stamp">CONTRADICTION</span>' if caught else ""
    tags = "".join(
        f'<div class="alibi-tag">New evidence: {escape(name)}</div>' for name in new_clues
    )
    if exhibit:
        tags += f'<div class="alibi-tag shown">Shows: {escape(exhibit)}</div>'
    if confronted:
        tags += f'<div class="alibi-tag shown">Quotes: {escape(confronted)}</div>'
    if slip:
        tags += '<div class="alibi-tag slip">Let slip in anger</div>'
    if tell:
        tags += f'<div class="alibi-tell">{escape(tell)}</div>'
    body = reveal(text, TYPING_PACE) if typed else escape(text)
    return (
        f'<div class="alibi-row {side}">{picture}<div class="alibi-bubble{kind}">{stamp}'
        f'<div class="speaker">{escape(speaker)}</div>{body}{tags}</div></div>'
    )


def exhibit(name: str, description: str) -> str:
    """A clue as a labelled exhibit card, ready to be shown to a suspect."""
    return (
        f'<div class="alibi-exhibit"><div class="label">EXHIBIT</div>'
        f'<div class="name">{escape(name)}</div><div class="text">{escape(description)}</div></div>'
    )


def thinking(name: str, picture: str) -> str:
    """Placeholder bubble with animated dots while the suspect's reply is generated."""
    return (
        f'<div class="alibi-row left">{picture}<div class="alibi-bubble alibi-thinking">'
        f'<div class="speaker">{escape(name)} is thinking</div>'
        '<span class="dots"><i></i><i></i><i></i></span></div></div>'
    )


def suspect_notes(group: SuspectNotes, picture: str) -> str:
    """One suspect's card in the notebook: portrait, contradictions first, then statements."""
    caught = "".join(
        f'<li class="caught"><span class="alibi-tag">Caught lying</span> {escape(text)}</li>'
        for text in group.contradictions
    )
    said = "".join(f"<li>{escape(text)}</li>" for text in group.statements)
    return (
        f'<div class="alibi-suspect-notes"><div class="head">{picture}<div>'
        f'<div class="name">{escape(group.name)}</div><div class="role">{escape(group.role)}</div>'
        f"</div></div><ul>{caught}{said}</ul></div>"
    )


def note(label: str, text: str = "", contradiction: bool = False) -> str:
    """A notebook line: clue, statement or contradiction."""
    kind = " contradiction" if contradiction else ""
    body = f" {escape(text)}" if text else ""
    return f'<div class="alibi-note{kind}"><span class="label">{escape(label)}</span>{body}</div>'


def lineup_card(name: str, role: str, picture: str, chosen: bool) -> str:
    """A suspect in the accusation line-up; the chosen one is stamped."""
    kind = " chosen" if chosen else ""
    stamp = '<span class="alibi-stamp">ACCUSED</span>' if chosen else ""
    return (
        f'<div class="alibi-lineup{kind}">{stamp}{picture}'
        f'<div class="name">{escape(name)}</div><div class="role">{escape(role)}</div></div>'
    )


def reveal(text: str, pace: float = 0.07) -> str:
    """Text that appears word by word, `pace` seconds apart."""
    words = "".join(
        f'<span style="animation-delay:{index * pace:.2f}s">{escape(word)} </span>'
        for index, word in enumerate(text.split())
    )
    return f'<span class="alibi-reveal">{words}</span>'


def confession(name: str, text: str, picture: str) -> str:
    """The culprit's confession, revealed word by word."""
    return (
        f'<div class="alibi-confession">{picture}<div><div class="speaker">{escape(name)}</div>'
        f"&ldquo;{reveal(text)}&rdquo;</div></div>"
    )


def truth(text: str) -> str:
    """What really happened, typed on the case file."""
    return f'<div class="alibi-truth"><div class="label">THE TRUTH</div>{reveal(text, 0.04)}</div>'


def rank_badge(
    name: str, rank: Rank, rating: float, closed: int | None = None, promoted: bool = False
) -> str:
    """Detective card: rank, rating and progress to the next rank."""
    stamp = '<span class="alibi-stamp">PROMOTED</span>' if promoted else ""
    cases = f" &middot; {closed} case(s) closed" if closed is not None else ""
    if rank.next_title and rank.points_to_next is not None:
        nxt = f"{rank.points_to_next:.0f} points to {escape(rank.next_title)}"
    else:
        nxt = "Highest rank reached"
    return (
        f'<div class="alibi-rank">{stamp}<div class="title">{escape(rank.title)} '
        f'{escape(name)}</div><div class="meta">Rating {rating:.0f}{cases}</div>'
        f'<div class="alibi-gauge"><div class="bar"><span style="width:{rank.progress:.0%}">'
        f'</span></div><div class="label">{nxt}</div></div></div>'
    )


def timeline(events: Sequence[Event]) -> str:
    """The night hour by hour, as a vertical line of times."""
    items = "".join(
        f'<li><span class="time">{escape(e.time)}</span>{escape(e.text)}</li>' for e in events
    )
    return f'<ul class="alibi-timeline">{items}</ul>'


def lie_report(lie: LieReport) -> str:
    """One lie: what the suspect claimed, the truth, the clue that broke it, caught or not."""
    status = "caught" if lie.caught else "missed"
    label = "You caught it" if lie.caught else "You missed it"
    return (
        f'<div class="alibi-lie {status}"><span class="alibi-tag">{label}</span>'
        f"<div><b>{escape(lie.suspect)}</b> claimed: &ldquo;{escape(lie.claim)}&rdquo;</div>"
        f"<div>In truth: &ldquo;{escape(lie.truth)}&rdquo;</div>"
        f'<div class="hint">Broken by: {escape(", ".join(lie.broken_by))}</div></div>'
    )


def missed_clue(clue: MissedClue) -> str:
    """A clue never found, and who could have given it away."""
    who = ", ".join(clue.holders) if clue.holders else "nobody: it was in plain sight"
    return note(f"{clue.name}:", f"{clue.description} (Who knew: {who}.)")


def leaderboard(rows: Sequence[LeaderboardRow], highlight: str = "") -> str:
    """Top scores of a case as a small table; the current player's line stands out."""
    if not rows:
        return '<p class="alibi-fact">No case closed yet. Be the first.</p>'
    lines = "".join(
        f'<tr class="{"me" if row.player == highlight else ""}"><td>{rank}</td>'
        f"<td>{escape(row.player)}</td><td>{row.score}</td>"
        f"<td>{escape(OUTCOME_SHORT.get(row.outcome, row.outcome))}</td>"
        f"<td>{row.questions}</td></tr>"
        for rank, row in enumerate(rows, start=1)
    )
    return (
        '<table class="alibi-leaderboard"><tr><th>#</th><th>Detective</th><th>Score</th>'
        f"<th>Verdict</th><th>Questions</th></tr>{lines}</table>"
    )


def verdict_stamp(outcome: Outcome) -> str:
    """Large rubber stamp for the debrief screen."""
    text, kind = STAMPS[outcome]
    return f'<span class="alibi-stamp big{kind}">{text}</span>'


def typed(text: str) -> str:
    """A briefing fact."""
    return f'<p class="alibi-fact">{escape(text)}</p>'


def case_report(fields: Sequence[tuple[str, str]], facts: Sequence[str]) -> str:
    """The briefing as a typed police report stamped confidential."""
    rows = "".join(
        f'<div class="field"><span class="label">{escape(label)}</span>{escape(value)}</div>'
        for label, value in fields
    )
    body = "".join(f"<p>{escape(fact)}</p>" for fact in facts)
    return (
        '<div class="alibi-report"><span class="alibi-stamp">CONFIDENTIAL</span>'
        f'<div class="fields">{rows}</div><div class="facts">{body}</div></div>'
    )


def mugshot(name: str, role: str, picture: str) -> str:
    """A suspect's photo pinned to the briefing, like a print from the records office."""
    return (
        f'<div class="alibi-mugshot">{picture}<div class="name">{escape(name)}</div>'
        f'<div class="role">{escape(role)}</div></div>'
    )

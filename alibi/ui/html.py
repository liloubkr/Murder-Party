"""HTML fragments of the detective-dossier style (classes defined in `app/style.css`).

Every piece of text is escaped: scenario and player text never becomes markup.
"""

from html import escape

from alibi.engine.api import Outcome
from alibi.ui.view import LibraryCard

STAMPS: dict[Outcome, tuple[str, str]] = {
    "solved": ("CASE CLOSED", ""),
    "insufficient_evidence": ("NOT ENOUGH EVIDENCE", " cold"),
    "wrong_suspect": ("WRONG SUSPECT", " cold"),
}


def masthead(tagline: str) -> str:
    """Title block of the home screen."""
    return (
        '<div class="alibi-masthead"><div class="name">Alibi</div>'
        f'<div class="tagline">{escape(tagline)}</div></div>'
    )


def case_folder(card: LibraryCard) -> str:
    """One case of the library as a kraft folder, stamped when recommended."""
    solved = f", solved {card.solve_rate:.0%}" if card.solve_rate is not None else ""
    meta = (
        f"{card.difficulty} &middot; about {card.minutes} min &middot; "
        f"{escape(', '.join(card.themes))}<br>"
        f"{'played' if card.played else 'new case'} &middot; {card.plays} game(s){solved}"
    )
    stamp = '<span class="alibi-stamp">RECOMMENDED</span>' if card.recommended else ""
    reasons = ""
    if card.recommended and card.reasons:
        items = "".join(f"<li>{escape(reason)}</li>" for reason in card.reasons)
        reasons = f'<ul class="reasons">{items}</ul>'
    return (
        f'<div class="alibi-folder">{stamp}<div class="title">{escape(card.title)}</div>'
        f'<div class="meta">{meta}</div>{reasons}</div>'
    )


def initials(name: str) -> str:
    """Up to two initials, skipping titles such as Mr or Lady."""
    titles = {"mr", "mrs", "miss", "ms", "dr", "sir", "lady", "lord", "madam"}
    words = [w for w in name.replace(".", " ").split() if w.lower() not in titles]
    return "".join(w[0].upper() for w in (words[:1] + words[-1:] if len(words) > 1 else words))


def suspect_badge(name: str, role: str) -> str:
    """Portrait medallion with initials, name and role."""
    return (
        f'<div class="alibi-badge"><div class="portrait">{escape(initials(name))}</div>'
        f'<div><div class="name">{escape(name)}</div>'
        f'<div class="role">{escape(role)}</div></div></div>'
    )


def note(label: str, text: str = "", contradiction: bool = False) -> str:
    """A pinned notebook note: clue, statement or contradiction."""
    kind = " contradiction" if contradiction else ""
    body = f" {escape(text)}" if text else ""
    return f'<div class="alibi-note{kind}"><span class="label">{escape(label)}</span>{body}</div>'


def verdict_stamp(outcome: Outcome) -> str:
    """Large rubber stamp for the debrief screen."""
    text, kind = STAMPS[outcome]
    return f'<span class="alibi-stamp big{kind}">{text}</span>'


def typed(text: str) -> str:
    """Text set in the typewriter font."""
    return f'<span class="alibi-typed">{escape(text)}</span>'

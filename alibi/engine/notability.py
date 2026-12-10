"""Which suspect claims deserve a line in the player's notebook.

The ledger keeps every claim for consistency; the notebook keeps only what helps the
player cross-check stories. A claim is notable when it contains a time, names another
person of the case (a suspect or the victim), or mentions a clue the player has already
found: the facts another statement or a piece of evidence can contradict. Answering an
investigative question is not enough (playtest, #187): "I loved my father" or "I was
upset" filled the notebook without helping anyone.

Canonical answers are always notable: they are the key information written by the author.
"""

import re

from alibi.nlu.text import content_words
from alibi.scenarios.schema import Scenario, Suspect

_TIME = re.compile(r"\b\d{1,2}[:h.]\d{2}\b|\b\d{1,2}\s?(am|pm)\b|o'clock", re.IGNORECASE)
# Titles are shared by many names and would make every "Lord ..." claim notable.
_TITLES = frozenset({"lord", "lady", "sir", "miss", "mrs", "mr", "dr", "madam", "master"})


def notable_claims(
    claims: list[str],
    scenario: Scenario,
    suspect: Suspect,
    held_clues: set[str],
) -> list[str]:
    """Return the claims of `suspect` worth a notebook line, in their original order."""
    names = _other_names(scenario, suspect)
    clue_words = set().union(*(content_words(scenario.clue(c).name) for c in held_clues))
    return [
        claim
        for claim in claims
        if _TIME.search(claim) or content_words(claim) & (names | clue_words)
    ]


def own_name_words(scenario: Scenario, suspect: Suspect) -> set[str]:
    """Words of the suspect's name that name nobody else of the case.

    A surname shared with the victim ("Clara Blackwood", "Sir Edmund Blackwood") would make
    every line about the victim look like a line about the suspect, so it is left out.
    """
    others = [s.name for s in scenario.suspects if s.id != suspect.id] + [scenario.case.victim]
    shared = set().union(*(content_words(name) for name in others))
    return content_words(suspect.name) - _TITLES - shared


def _other_names(scenario: Scenario, suspect: Suspect) -> set[str]:
    people = [s.name for s in scenario.suspects if s.id != suspect.id] + [scenario.case.victim]
    return set().union(*(content_words(name) for name in people)) - _TITLES

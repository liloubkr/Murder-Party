"""Which suspect claims deserve a line in the player's notebook.

The ledger keeps every claim for consistency; the notebook keeps only what helps the
player cross-check stories. A claim is notable when:

- it answers an investigative question (whereabouts, relationship, motive, object, other
  people), as predicted by the intent classifier with enough confidence;
- or it contains a time, names another person of the case (a suspect or the victim), or
  mentions a clue the player has already found.

Canonical answers are always notable: they are the key information written by the author.
"""

import re

from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import INVESTIGATIVE_INTENTS
from alibi.nlu.text import content_words
from alibi.scenarios.schema import Scenario, Suspect

_TIME = re.compile(r"\b\d{1,2}[:h.]\d{2}\b|\b\d{1,2}\s?(am|pm)\b|o'clock", re.IGNORECASE)
# Titles are shared by many names and would make every "Lord ..." claim notable.
_TITLES = frozenset({"lord", "lady", "sir", "miss", "mrs", "mr", "dr", "madam", "master"})


def notable_claims(
    claims: list[str],
    scenario: Scenario,
    suspect: Suspect,
    prediction: IntentPrediction,
    held_clues: set[str],
    threshold: float,
) -> list[str]:
    """Return the claims of `suspect` worth a notebook line, in their original order."""
    if prediction.intent in INVESTIGATIVE_INTENTS and prediction.confidence >= threshold:
        return list(claims)
    names = _other_names(scenario, suspect)
    clue_words = set().union(*(content_words(scenario.clue(c).name) for c in held_clues))
    return [
        claim
        for claim in claims
        if _TIME.search(claim) or content_words(claim) & (names | clue_words)
    ]


def _other_names(scenario: Scenario, suspect: Suspect) -> set[str]:
    people = [s.name for s in scenario.suspects if s.id != suspect.id] + [scenario.case.victim]
    return set().union(*(content_words(name) for name in people)) - _TITLES

"""What an angry suspect lets slip: one true fact of their sheet about someone else.

Anger makes a suspect lash out. The engine, not the LLM, picks what comes out, so the fact
is always true and never a key clue: a fact of the sheet (`knows`) that names another
suspect, that the suspect has not said yet, and that does not repeat a canonical answer
revealing a clue (those stay behind the questions that earn them).
"""

from alibi.engine.notability import own_name_words
from alibi.nlu.text import content_words, overlap_leak
from alibi.scenarios.schema import Scenario, Suspect

# Share of a fact's content words already said (or in a clue answer) for it to count as told.
SAID_OVERLAP = 0.6
INTROS = (
    "And since you insist, Inspector:",
    "You want something? Then hear this:",
    "Badger someone else for once:",
)


def pick_slip(scenario: Scenario, suspect: Suspect, said: set[str]) -> str | None:
    """Return the first fact of the sheet the suspect may let slip, or None.

    Args:
        scenario: The case, for the other suspects' names and the canonical answers.
        suspect: The angry suspect.
        said: Content words of everything the suspect has said so far.
    """
    others = set().union(
        *(own_name_words(scenario, s) for s in scenario.suspects if s.id != suspect.id)
    )
    guarded = set().union(*(content_words(a.text) for a in suspect.canonical_answers if a.reveals))
    for fact in suspect.knows:
        # Only facts about another suspect.
        if not content_words(fact) & others:
            continue
        # Skip what was already said and what a clue answer still guards.
        if overlap_leak(fact, said, SAID_OVERLAP) or overlap_leak(fact, guarded, SAID_OVERLAP):
            continue
        return fact
    return None


def with_intro(fact: str, index: int) -> str:
    """Return the fact as a sentence added to the reply, with one of the `INTROS`."""
    return f"{INTROS[index % len(INTROS)]} {fact}"

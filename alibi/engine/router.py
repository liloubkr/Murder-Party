"""Routing rule: hand-written canonical answer or free LLM reply.

A canonical answer is served only when the classifier is confident, the intent is an
investigative topic, the suspect has an answer for it and the player already holds every
clue in its `unlock` list. An answer that tells a lie the engine has broken is never served
again. Everything else goes to the LLM.
"""

from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import INVESTIGATIVE_INTENTS
from alibi.scenarios.schema import CanonicalAnswer, Suspect

DEFAULT_CONFIDENCE_THRESHOLD = 0.5


def select_canonical_answer(
    suspect: Suspect,
    prediction: IntentPrediction,
    held_clues: set[str],
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    broken_lies: frozenset[str] = frozenset(),
) -> CanonicalAnswer | None:
    """Return the canonical answer to serve, or None to let the LLM reply.

    When several answers qualify, one that reveals a clue the player does not hold yet is
    preferred, so that progress is never hidden behind an already-seen answer.
    """
    if prediction.confidence < threshold or prediction.intent not in INVESTIGATIVE_INTENTS:
        return None
    candidates = [
        answer
        for answer in suspect.canonical_answers
        if answer.intent == prediction.intent
        and set(answer.unlock) <= held_clues
        and answer.lie not in broken_lies
    ]
    if not candidates:
        return None
    for answer in candidates:
        if set(answer.reveals) - held_clues:
            return answer
    return candidates[0]

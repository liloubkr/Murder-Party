"""Routing rule: hand-written canonical answer or free LLM reply.

A canonical answer is served only when the classifier is confident, the intent is an
investigative topic, the suspect has an answer for it and the player already holds every
clue in its `unlock` list. An answer that tells a lie the engine has broken is never served
again, and neither is an answer whose clues the player already holds: its text is in the
suspect's ledger, so the LLM can answer follow-up questions without contradicting it, instead
of repeating it word for word. Everything else goes to the LLM.

A message that asks several questions is classified once as a whole and once per question;
the first answer that reveals a new clue wins, so the second question is not lost.
"""

from collections.abc import Sequence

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

    An answer that reveals a clue the player does not hold yet comes first, so that progress
    is never hidden behind an already-seen answer. Answers that reveal no clue at all (fixed
    statements) are always served.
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
    return next((answer for answer in candidates if not answer.reveals), None)


def select_for_questions(
    suspect: Suspect,
    predictions: Sequence[IntentPrediction],
    held_clues: set[str],
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    broken_lies: frozenset[str] = frozenset(),
) -> CanonicalAnswer | None:
    """Return the canonical answer to serve for a message read several ways.

    Args:
        suspect: The suspect being questioned.
        predictions: The whole message first, then one prediction per question in it.
        held_clues: Clue ids already in the notebook.
        threshold: Minimum confidence for a canonical answer.
        broken_lies: Lies the engine has broken for this suspect.

    Returns:
        The first answer that reveals a new clue, else the answer for the whole message.
    """
    answers = [
        select_canonical_answer(suspect, prediction, held_clues, threshold, broken_lies)
        for prediction in predictions
    ]
    for answer in answers:
        if answer is not None and set(answer.reveals) - held_clues:
            return answer
    return answers[0] if answers else None

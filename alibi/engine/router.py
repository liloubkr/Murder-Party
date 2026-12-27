"""Routing rule: hand-written canonical answer or free LLM reply.

A canonical answer is served only when the classifier is confident, the intent is an
investigative topic, the suspect has an answer for it and the player already holds every
clue in its `unlock` list. An answer that tells a lie the engine has broken is never served
again, and neither is an answer whose clues the player already holds: its text is in the
suspect's ledger, so the LLM can answer follow-up questions without contradicting it, instead
of repeating it word for word. Everything else goes to the LLM.

A message that asks several questions is classified once per question and once as a whole.
Every answer that reveals a new clue is served, in question order, so a question asked
second is not lost behind the first; without one, the answer for the whole message is served.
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
    # Unsure or off-topic question: the LLM replies.
    if prediction.confidence < threshold or prediction.intent not in INVESTIGATIVE_INTENTS:
        return None
    # Same intent, clues it needs already held, and its lie not yet broken.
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
) -> list[CanonicalAnswer]:
    """Return the canonical answers to serve for a message read several ways.

    Args:
        suspect: The suspect being questioned.
        predictions: The whole message first, then one prediction per question in it.
        held_clues: Clue ids already in the notebook.
        threshold: Minimum confidence for a canonical answer.
        broken_lies: Lies the engine has broken for this suspect.

    Returns:
        Every answer that reveals a clue no earlier answer reveals, the questions in order
        and the whole message last; else the answer for the whole message, if any; else
        an empty list (the LLM replies).
    """
    if not predictions:
        return []
    whole, *questions = predictions
    served: list[CanonicalAnswer] = []
    covered = set(held_clues)
    # Each question in turn, then the whole message; keep only answers that add a clue.
    for prediction in [*questions, whole]:
        answer = select_canonical_answer(suspect, prediction, held_clues, threshold, broken_lies)
        if answer is not None and answer not in served and set(answer.reveals) - covered:
            served.append(answer)
            covered |= set(answer.reveals)
    if served:
        return served
    fallback = select_canonical_answer(suspect, whole, held_clues, threshold, broken_lies)
    return [fallback] if fallback else []

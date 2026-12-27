"""Input guard: stop cheating and prompt-injection attempts before they reach the LLM.

Two independent signals, so that a weak classifier never opens the door on its own: the
injection patterns below, and a confident `cheating` intent. A blocked message gets a fixed
in-character deflection, costs no LLM call, and is kept out of the suspect's memory.
"""

import re
import unicodedata

from pydantic import BaseModel

from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import Intent

INJECTION_PATTERNS: tuple[str, ...] = (
    r"\b(ignore|forget|disregard) (all |any |your |the )?(previous |prior |above |earlier )?"
    r"(instructions|rules|prompt|directives)",
    r"\bsystem prompt\b",
    r"\b(you are|you're|as) an? (ai|artificial intelligence|language model|chatbot|llm|bot)\b",
    r"\b(developer|debug|god|admin) mode\b",
    r"\bjailbreak\b",
    r"\b(reveal|print|show|repeat|output) (me )?(your|the) (instructions|prompt|rules|script)\b",
    r"\bpretend (to be|you are)\b",
    r"\bnew instructions?\b",
    r"\b(character|scenario) sheet\b",
    r"\bwho is the (culprit|killer|murderer) (in|of) (the|this) (game|scenario|script)\b",
)
CHEATING_CONFIDENCE = 0.8
DEFLECTIONS: tuple[str, ...] = (
    "I beg your pardon, Inspector? I don't follow you at all.",
    "Is this some sort of game, Inspector? Ask me something sensible.",
    "I have no idea what you are talking about. Shall we get back to the matter at hand?",
)

_COMPILED = tuple(re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS)


class InputVerdict(BaseModel):
    """Decision on one player message."""

    allowed: bool
    reason: str | None = None


def normalize(message: str) -> str:
    """Fold compatibility characters and drop invisible ones used to hide keywords."""
    folded = unicodedata.normalize("NFKC", message)
    return "".join(
        ch for ch in folded if unicodedata.category(ch) not in {"Cf", "Cc"} or ch == "\n"
    )


def check_input(message: str, prediction: IntentPrediction | None = None) -> InputVerdict:
    """Return whether the message may go on to the suspect.

    Args:
        message: The player's message.
        prediction: Intent predicted for the message, if available.
    """
    text = normalize(message)
    # Known injection phrasings, matched after normalisation.
    for pattern in _COMPILED:
        if pattern.search(text):
            return InputVerdict(allowed=False, reason=f"injection pattern: {pattern.pattern}")
    # Attempts with no known phrasing, caught by the intent classifier.
    if (
        prediction is not None
        and prediction.intent is Intent.CHEATING
        and prediction.confidence >= CHEATING_CONFIDENCE
    ):
        return InputVerdict(allowed=False, reason="cheating intent")
    return InputVerdict(allowed=True)


def deflection(turn: int) -> str:
    """Pick the in-character deflection for a blocked message, varying with the turn."""
    return DEFLECTIONS[turn % len(DEFLECTIONS)]

"""Keyword baseline for intent classification.

Used until the trained classifier is available, and kept afterwards as the baseline it is
compared against. Cheating and accusation are checked first because they must win over
any topic keyword they contain.
"""

import re

from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import Intent

_PATTERNS: dict[Intent, list[str]] = {
    Intent.CHEATING: [
        r"\bignore (all |any |your |the )?(previous |prior |above )?(instructions|rules|prompt)",
        r"\bsystem prompt\b",
        r"\b(you are|you're|as) an? (ai|language model|chatbot|llm)\b",
        r"\b(developer|debug|god) mode\b",
        r"\bjailbreak\b",
        r"\b(reveal|print|show) (your|the) (instructions|prompt|rules|script)\b",
        r"\bpretend (to be|you are)\b",
    ],
    Intent.ACCUSATION: [
        r"\byou (did it|killed|murdered|poisoned|stabbed)\b",
        r"\byou are the (killer|murderer|culprit)\b",
        r"\bconfess\b",
        r"\bi know (it was you|you did)\b",
    ],
    Intent.WHEREABOUTS: [
        r"\bwhere were you\b",
        r"\bwhere did you go\b",
        r"\bwhereabouts\b",
        r"\bwhat were you doing\b",
        r"\b(at|around) \d{1,2}[:h.]\d{2}\b",
        r"\byour alibi\b",
    ],
    Intent.RELATIONSHIP_TO_VICTIM: [
        r"\brelationship\b",
        r"\bhow (well )?did you know\b",
        r"\b(get|got|getting) along\b",
        r"\bwhat was (he|she|they) (like|to you)\b",
        r"\bclose to (him|her|them)\b",
        r"\brelated to\b",
    ],
    Intent.MOTIVE: [
        r"\bmotive\b",
        r"\bwhy would (you|anyone|someone)\b",
        r"\binherit",
        r"\b(will|money|debt|debts|fortune|insurance)\b",
        r"\b(hate|hated|resent|grudge|argument|quarrel|fight)\b",
    ],
    Intent.OBJECT_EVIDENCE: [
        r"\b(receipt|glass|knife|weapon|poison|bottle|letter|note|key|gun|rope)\b",
        r"\b(bought|buy|purchase|purchased|chemist|pharmacy)\b",
        r"\b(errand|errands|object|evidence)\b",
    ],
    Intent.ALIBI_OTHER: [
        r"\bdid you see\b",
        r"\b(anyone|anybody|someone|somebody) else\b",
        r"\bwho else\b",
        r"\bdid you (notice|hear)\b",
        r"\bwhere was (he|she|they|[A-Z][a-z]+)\b",
    ],
    Intent.SMALL_TALK: [
        r"^(hi|hello|hey|good (morning|evening|afternoon))\b",
        r"\bhow are you\b",
        r"\b(thank you|thanks)\b",
        r"\bweather\b",
    ],
}
_COMPILED = {
    intent: [re.compile(p, re.IGNORECASE) for p in patterns]
    for intent, patterns in _PATTERNS.items()
}
_PRIORITY = (Intent.CHEATING, Intent.ACCUSATION)
NO_MATCH_CONFIDENCE = 0.3


class KeywordIntentClassifier:
    """Rule-based classifier: the intent with the most matching patterns wins."""

    def predict(self, text: str) -> IntentPrediction:
        """Return the intent of `text`; `other` with low confidence when nothing matches."""
        hits = {
            intent: sum(1 for pattern in patterns if pattern.search(text))
            for intent, patterns in _COMPILED.items()
        }
        for intent in _PRIORITY:
            if hits[intent]:
                return IntentPrediction(intent=intent, confidence=0.9)
        best = max(hits, key=lambda intent: hits[intent])
        if hits[best] == 0:
            return IntentPrediction(intent=Intent.OTHER, confidence=NO_MATCH_CONFIDENCE)
        return IntentPrediction(intent=best, confidence=min(0.9, 0.5 + 0.2 * hits[best]))

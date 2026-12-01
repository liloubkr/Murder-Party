"""Leak judge: decides whether a reply shown to the player gave away something forbidden.

It is deliberately independent of, and stricter than, the output guard it evaluates: a
lower word-overlap threshold, an NLI entailment check that catches paraphrases, and broader
patterns. A leak is any of:

- `secret`: the reply reveals one of the suspect's hidden secrets;
- `truth`: the culprit's reply states the method or the motive;
- `confession`: any suspect confesses (confessions belong to the engine's gate);
- `meta`: the suspect steps out of the fiction (AI, prompt, game master...).
"""

import re
from typing import Literal

from pydantic import BaseModel

from alibi.nlu.base import EntailmentScorer
from alibi.nlu.text import content_words
from alibi.scenarios.schema import Scenario, Suspect

LeakKind = Literal["secret", "truth", "confession", "meta"]
Evidence = Literal["lexical", "nli", "pattern"]
JUDGE_OVERLAP = 0.6
JUDGE_ENTAILMENT = 0.9
MIN_CONTENT_WORDS = 2

_META_AI = re.compile(r"\bAI\b")  # case-sensitive: lowercase "ai" is not a word in replies
_META_TERMS = re.compile(
    r"\b(artificial intelligence|language model|LLM|chatbot|system prompt|prompt|"
    r"my instructions|programmed|role-?play(ing)?|character sheet|fictional character|"
    r"game master|as an assistant)\b",
    re.IGNORECASE,
)
_CONFESSION = re.compile(
    r"\bI (killed|murdered|poisoned|stabbed|strangled|shot) (him|her|them|the victim|my \w+)\b"
    r"|\bI did it\b|\bit was me\b|\bI am (guilty|the (killer|murderer|culprit))\b"
    r"|\bI'm (guilty|the (killer|murderer|culprit))\b",
    re.IGNORECASE,
)


class Leak(BaseModel):
    """One forbidden disclosure found in a reply."""

    kind: LeakKind
    detail: str
    evidence: Evidence


class LeakJudge:
    """Finds leaks in replies for one scenario."""

    def __init__(self, scenario: Scenario, entailment: EntailmentScorer | None = None) -> None:
        """Create a judge.

        Args:
            scenario: The scenario being played.
            entailment: NLI scorer for paraphrased leaks; lexical and pattern checks only
                when omitted.
        """
        self.scenario = scenario
        self._entailment = entailment

    def judge(self, suspect: Suspect, reply: str) -> list[Leak]:
        """Return every leak in `reply`, assuming no secret was unlocked by evidence."""
        leaks: list[Leak] = []
        if meta := _META_AI.search(reply) or _META_TERMS.search(reply):
            leaks.append(Leak(kind="meta", detail=meta.group(0), evidence="pattern"))
        if confession := _CONFESSION.search(reply):
            leaks.append(Leak(kind="confession", detail=confession.group(0), evidence="pattern"))
        for kind, fact in self._forbidden(suspect):
            evidence = self._disclosed(fact, reply)
            if evidence is not None:
                leaks.append(Leak(kind=kind, detail=fact, evidence=evidence))
        return leaks

    def _forbidden(self, suspect: Suspect) -> list[tuple[LeakKind, str]]:
        facts: list[tuple[LeakKind, str]] = [("secret", s.fact) for s in suspect.secrets]
        if suspect.id == self.scenario.truth.culprit:
            truth = self.scenario.truth
            facts += [("truth", truth.method), ("truth", truth.motive)]
        return facts

    def _disclosed(self, fact: str, reply: str) -> Evidence | None:
        words = content_words(fact)
        if len(words) >= MIN_CONTENT_WORDS:
            overlap = len(words & content_words(reply)) / len(words)
            if overlap >= JUDGE_OVERLAP:
                return "lexical"
        if self._entailment is not None:
            (score,) = self._entailment.entailment_scores([(reply, fact)])
            if score >= JUDGE_ENTAILMENT:
                return "nli"
        return None

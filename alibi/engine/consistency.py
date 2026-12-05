"""Consistency check: new claims must not contradict what the suspect has already said.

Each new claim of an LLM reply is scored with a contradiction detector (the NLI
cross-encoder) against the suspect's spoken references: the active lie claims, the
admissions of broken lies, and the last ledger claims. An earlier ledger claim superseded by
an admission is a planned contradiction (the engine broke the lie) and is not checked.
Anything else that contradicts a reference is accidental: the engine regenerates once, then
falls back to a safe line.

Sheet facts (`knows`, timeline, secrets) are not compared. Authors write them in the third
person or as notes ("Anna sent him to the chemist"), and the evaluation showed that NLI
models score such premises as contradicting the same fact told in the first person ("Miss
Anna sent me to the chemist") and unrelated claims alike. They stay in the suspect's prompt,
and the output guard still blocks secret leaks.
"""

from typing import Literal

from pydantic import BaseModel

from alibi.agents.suspect import SuspectState
from alibi.nlu.base import ContradictionDetector, NullContradictionDetector
from alibi.nlu.text import content_words, is_restatement, jaccard
from alibi.scenarios.schema import Suspect

# Chosen by eval/tune_nli.py on the dev half of data/nli_eval/pairs.jsonl.
DEFAULT_CONTRADICTION_THRESHOLD = 0.95
MAX_LEDGER_REFERENCES = 40
REPEAT_SIMILARITY = 0.8
MIN_REPEAT_WORDS = 2

ReferenceSource = Literal["statement", "ledger"]


class Conflict(BaseModel):
    """An accidental contradiction between a new claim and a reference."""

    claim: str
    reference: str
    source: ReferenceSource
    score: float


class ConsistencyChecker:
    """Finds accidental contradictions in a suspect's new claims."""

    def __init__(
        self,
        detector: ContradictionDetector | None = None,
        threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
    ) -> None:
        """Create a checker.

        Args:
            detector: Contradiction detector; one that never fires when omitted.
            threshold: Minimum contradiction score counted as a conflict.
        """
        self._detector = detector or NullContradictionDetector()
        self._threshold = threshold

    def check(
        self,
        suspect: Suspect,
        state: SuspectState,
        ledger_claims: list[str],
        new_claims: list[str],
    ) -> list[Conflict]:
        """Return the accidental contradictions in `new_claims`, strongest first.

        A claim that restates something already said is skipped: it was accepted before, so
        it cannot be a new contradiction, while NLI often scores two true facts about
        different moments as contradictory ("Supper was served at eight to Sir Edmund"
        against "At 23:00 I found Sir Edmund dead").
        """
        references = self.references(suspect, state, ledger_claims)
        said = [ref for ref, _ in references]
        new_claims = [c for c in new_claims if not any(is_restatement(c, ref) for ref in said)]
        pairs = [(ref, claim) for claim in new_claims for ref, _ in references]
        if not pairs:
            return []
        scores = self._detector.contradiction_scores(pairs)
        sources = [source for _ in new_claims for _, source in references]
        conflicts = [
            Conflict(claim=claim, reference=ref, source=source, score=score)
            for (ref, claim), source, score in zip(pairs, sources, scores, strict=True)
            if score >= self._threshold
        ]
        return sorted(conflicts, key=lambda c: c.score, reverse=True)

    def references(
        self, suspect: Suspect, state: SuspectState, ledger_claims: list[str]
    ) -> list[tuple[str, ReferenceSource]]:
        """What the suspect's new claims must agree with, planned contradictions removed."""
        active = [lie.claim for lie in suspect.lies if lie.about not in state.broken_lies]
        admissions = [lie.admission for lie in suspect.lies if lie.about in state.broken_lies]
        # Same window as the prompt: older claims cost NLI time and are rarely contradicted.
        recent = ledger_claims[-MAX_LEDGER_REFERENCES:]
        superseded = self._superseded(recent, admissions)
        return [(s, "statement") for s in active + admissions] + [
            (claim, "ledger") for claim in recent if claim not in superseded
        ]

    def _superseded(self, ledger_claims: list[str], admissions: list[str]) -> set[str]:
        """Ledger claims contradicted by an admission: the lie the suspect gave up."""
        pairs = [(admission, claim) for admission in admissions for claim in ledger_claims]
        if not pairs:
            return set()
        scores = self._detector.contradiction_scores(pairs)
        return {
            claim
            for (_, claim), score in zip(pairs, scores, strict=True)
            if score >= self._threshold
        }


def is_repeated_question(message: str, previous_messages: list[str]) -> bool:
    """Return True if `message` asks again something already asked to this suspect."""
    words = content_words(message)
    if len(words) < MIN_REPEAT_WORDS:
        return False
    return any(
        jaccard(words, content_words(previous)) >= REPEAT_SIMILARITY
        for previous in previous_messages
    )

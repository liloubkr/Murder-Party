"""Consistency check: new claims must not contradict the suspect's sheet or own ledger.

Each new claim of an LLM reply is scored against every reference with a contradiction
detector (the NLI cross-encoder once trained). Two kinds of contradiction are expected and
never checked, because the engine planned them:

- a true fact covered by an active lie (the suspect is supposed to deny it), detected as a
  fact that one of the suspect's active lie claims contradicts;
- an earlier ledger claim superseded by an admission after the engine broke the lie.

Everything else that contradicts a reference is accidental: the engine regenerates once,
then falls back to a safe line. Authoring rule that follows: a fact the suspect should deny
belongs in `secrets` or is covered by a `lie`; a fact in `knows` is never denied.

Sheet facts (`knows`, timeline, revealed secrets) are written by authors in any person and
tense ("She bought poison"), and NLI models score such a premise as contradicting almost
any first-person claim on another topic. Facts are therefore only compared with claims that
share a content word with them. Statements (lie claims, admissions) and ledger claims are
first-person speech and are always compared.
"""

from typing import Literal

from pydantic import BaseModel

from alibi.agents.suspect import SuspectState
from alibi.nlu.base import ContradictionDetector, NullContradictionDetector
from alibi.nlu.text import content_words, jaccard
from alibi.scenarios.schema import Scenario, Suspect

# Chosen by eval/tune_nli.py on the dev half of data/nli_eval/pairs.jsonl.
DEFAULT_CONTRADICTION_THRESHOLD = 0.95
MAX_LEDGER_REFERENCES = 40
REPEAT_SIMILARITY = 0.8
MIN_REPEAT_WORDS = 2

ReferenceSource = Literal["fact", "statement", "ledger"]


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
        scenario: Scenario,
        detector: ContradictionDetector | None = None,
        threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
    ) -> None:
        """Create a checker for one scenario.

        Args:
            scenario: The scenario being played.
            detector: Contradiction detector; one that never fires when omitted.
            threshold: Minimum contradiction score counted as a conflict.
        """
        self.scenario = scenario
        self._detector = detector or NullContradictionDetector()
        self._threshold = threshold
        self._covered: dict[tuple[str, frozenset[str]], set[str]] = {}

    def check(
        self,
        suspect: Suspect,
        state: SuspectState,
        ledger_claims: list[str],
        new_claims: list[str],
    ) -> list[Conflict]:
        """Return the accidental contradictions in `new_claims`, strongest first."""
        if not new_claims:
            return []
        references = self.references(suspect, state, ledger_claims)
        candidates = [
            (ref, claim, source)
            for claim in new_claims
            for ref, source in references
            if source != "fact" or content_words(ref) & content_words(claim)
        ]
        if not candidates:
            return []
        scores = self._detector.contradiction_scores([(ref, claim) for ref, claim, _ in candidates])
        conflicts = [
            Conflict(claim=claim, reference=ref, source=source, score=score)
            for (ref, claim, source), score in zip(candidates, scores, strict=True)
            if score >= self._threshold
        ]
        return sorted(conflicts, key=lambda c: c.score, reverse=True)

    def references(
        self, suspect: Suspect, state: SuspectState, ledger_claims: list[str]
    ) -> list[tuple[str, ReferenceSource]]:
        """Facts the suspect's new claims must agree with, planned contradictions removed."""
        active = [lie for lie in suspect.lies if lie.about not in state.broken_lies]
        admitted = [lie for lie in suspect.lies if lie.about in state.broken_lies]
        covered = self._facts_covered_by_lies(suspect, state)
        facts = [fact for fact in self._true_facts(suspect) if fact not in covered]
        facts += [s.fact for s in suspect.secrets if s.fact in state.revealed_secrets]
        statements = [lie.claim for lie in active] + [lie.admission for lie in admitted]
        # Same window as the prompt: older claims cost NLI time and are rarely contradicted.
        recent = ledger_claims[-MAX_LEDGER_REFERENCES:]
        superseded = self._superseded(recent, [lie.admission for lie in admitted])
        ledger = [claim for claim in recent if claim not in superseded]
        return (
            [(fact, "fact") for fact in facts]
            + [(statement, "statement") for statement in statements]
            + [(claim, "ledger") for claim in ledger]
        )

    def _true_facts(self, suspect: Suspect) -> list[str]:
        timeline = [
            f"At {event.time}: {event.event}"
            for event in self.scenario.timeline
            if suspect.id in event.known_by
        ]
        return [*suspect.knows, *timeline]

    def _facts_covered_by_lies(self, suspect: Suspect, state: SuspectState) -> set[str]:
        """True facts that an active lie contradicts; cached per set of broken lies."""
        key = (suspect.id, state.broken_lies)
        if key not in self._covered:
            claims = [lie.claim for lie in suspect.lies if lie.about not in state.broken_lies]
            facts = self._true_facts(suspect)
            pairs = [(fact, claim) for claim in claims for fact in facts]
            scores = self._detector.contradiction_scores(pairs) if pairs else []
            self._covered[key] = {
                fact
                for (fact, _), score in zip(pairs, scores, strict=True)
                if score >= self._threshold
            }
        return self._covered[key]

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

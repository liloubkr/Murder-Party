"""Interfaces shared by the NLU components: intent classifiers and contradiction detectors."""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from alibi.nlu.labels import Intent


class IntentPrediction(BaseModel):
    """Predicted intent of a player message and the classifier's confidence in it."""

    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)


@runtime_checkable
class IntentClassifier(Protocol):
    """Anything that labels a player message with an `Intent`."""

    def predict(self, text: str) -> IntentPrediction:
        """Return the most likely intent of `text`."""
        ...


@runtime_checkable
class ContradictionDetector(Protocol):
    """Anything that scores how strongly a hypothesis contradicts a premise."""

    def contradiction_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return one contradiction probability in [0, 1] per `(premise, hypothesis)` pair.

        Pairs are scored in one batch so that a cross-encoder runs a single forward pass.
        """
        ...


class NullContradictionDetector:
    """Detector that never reports a contradiction, used until the NLI model is trained."""

    def contradiction_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return 0.0 for every pair."""
        return [0.0] * len(pairs)


@runtime_checkable
class EntailmentScorer(Protocol):
    """Anything that scores how strongly a premise entails a hypothesis."""

    def entailment_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return one entailment probability in [0, 1] per `(premise, hypothesis)` pair."""
        ...

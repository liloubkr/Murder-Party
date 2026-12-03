"""Metrics for intent classifiers, as the router uses them.

Besides accuracy and macro F1, two numbers matter for routing: a canonical answer is served
only when the prediction is an investigative intent with confidence at or above the
router's threshold. `coverage` is the share of investigative messages that clear the
threshold, and `routed_precision` the share of those whose intent is right (a wrong
confident prediction serves the wrong canonical answer, the worst error).
"""

from collections.abc import Sequence

from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score

from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import INVESTIGATIVE_INTENTS, Intent


class IntentMetrics(BaseModel):
    """Scores of one classifier on one labelled set."""

    examples: int
    accuracy: float
    macro_f1: float
    f1_by_intent: dict[str, float]
    coverage: float
    routed_precision: float


def evaluate(
    predictions: Sequence[IntentPrediction], labels: Sequence[Intent], threshold: float
) -> IntentMetrics:
    """Score predictions against the true labels."""
    predicted = [p.intent.value for p in predictions]
    expected = [label.value for label in labels]
    names = sorted({*predicted, *expected})
    per_intent = f1_score(expected, predicted, labels=names, average=None, zero_division=0)
    investigative = [
        (p, label)
        for p, label in zip(predictions, labels, strict=True)
        if label in INVESTIGATIVE_INTENTS
    ]
    routed = [
        (p, label)
        for p, label in investigative
        if p.intent in INVESTIGATIVE_INTENTS and p.confidence >= threshold
    ]
    return IntentMetrics(
        examples=len(labels),
        accuracy=float(accuracy_score(expected, predicted)),
        macro_f1=float(f1_score(expected, predicted, average="macro", zero_division=0)),
        f1_by_intent={name: float(score) for name, score in zip(names, per_intent, strict=True)},
        coverage=len(routed) / len(investigative) if investigative else 0.0,
        routed_precision=(
            sum(p.intent == label for p, label in routed) / len(routed) if routed else 0.0
        ),
    )

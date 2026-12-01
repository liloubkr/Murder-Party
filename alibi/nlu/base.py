"""Interface shared by every intent classifier (keyword baseline, trained model)."""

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

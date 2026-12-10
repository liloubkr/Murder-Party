"""Trained intent classifier: sentence embeddings followed by a logistic regression.

The encoder turns each message into a fixed-size vector (a small sentence-transformers
model, run on CPU); a multinomial logistic regression maps the vector to an `Intent` with a
calibrated-enough probability, used as the router's confidence. The artefact saved by
`eval/train_intent.py` holds the regression, the encoder's name and the fingerprint of the
training file (to spot a stale model); the encoder itself is downloaded once by
sentence-transformers and loaded lazily on the first prediction.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

from alibi.fingerprint import fingerprint
from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import Intent

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
TRAIN_PATH = Path("data/intents/train.yaml")
HARD_PATH = Path("data/intents/hard.yaml")
# Regularisation chosen by cross-validation in eval/train_intent.py (docs/intent.md).
DEFAULT_C = 2.0
# Players address suspects by name ("Hugo, where were you?"). Without vocatives in the
# training data, any name pulls the prediction towards `alibi_other` (questions about other
# people). Generic names only, none from the scenarios.
VOCATIVES = (
    "Mr. Smith",
    "Mrs. Jones",
    "Miss Gray",
    "Madam",
    "Sir",
    "Doctor",
    "Albert",
    "Mary",
    "Mr. Holt",
    "Lady Ann",
)


class Encoder(Protocol):
    """Anything that turns texts into one embedding row each."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return a `(len(texts), dim)` array."""
        ...


class SentenceEncoder:
    """sentence-transformers model, loaded on first use so that importing is cheap."""

    def __init__(self, name: str = DEFAULT_ENCODER) -> None:
        """Remember the model name; nothing is downloaded until `encode` is called."""
        self.name = name
        self._model: Any = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised embeddings."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device="cpu")
        return np.asarray(self._model.encode(texts, normalize_embeddings=True))


class EmbeddingIntentClassifier:
    """`IntentClassifier` backed by an encoder and a logistic regression."""

    def __init__(self, encoder: Encoder, model: LogisticRegression) -> None:
        """Wrap a fitted regression whose classes are intent values."""
        self._encoder = encoder
        self._model = model

    @classmethod
    def train(
        cls, encoder: Encoder, texts: Sequence[str], labels: Sequence[Intent], c: float = 1.0
    ) -> "EmbeddingIntentClassifier":
        """Fit a classifier on labelled messages.

        Args:
            encoder: Embedding model.
            texts: Player messages.
            labels: Their intents.
            c: Inverse regularisation strength of the regression.
        """
        model = LogisticRegression(C=c, max_iter=2000)
        model.fit(encoder.encode(list(texts)), [label.value for label in labels])
        return cls(encoder, model)

    def predict(self, text: str) -> IntentPrediction:
        """Return the most likely intent of `text` and its probability."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: Sequence[str]) -> list[IntentPrediction]:
        """Classify several messages with one encoder pass."""
        probabilities = self._model.predict_proba(self._encoder.encode(list(texts)))
        classes = self._model.classes_
        return [
            IntentPrediction(intent=Intent(classes[row.argmax()]), confidence=float(row.max()))
            for row in probabilities
        ]

    def save(self, path: Path, encoder_name: str, trained_on: str = "") -> None:
        """Write the regression, the encoder's name and the data fingerprint to `path`.

        Args:
            path: Artefact file.
            encoder_name: sentence-transformers model the regression was fitted on.
            trained_on: `training_fingerprint()` of the data used, empty if unknown.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"encoder": encoder_name, "model": self._model, "data": trained_on}, path)

    @classmethod
    def load(cls, path: Path, encoder: Encoder | None = None) -> "EmbeddingIntentClassifier":
        """Load a saved classifier; `encoder` overrides the saved encoder (tests)."""
        artefact = joblib.load(path)
        return cls(encoder or SentenceEncoder(artefact["encoder"]), artefact["model"])


def training_fingerprint(path: Path = TRAIN_PATH) -> str:
    """Return the fingerprint of the training file."""
    return fingerprint([path])


def is_current(path: Path, train_path: Path = TRAIN_PATH) -> bool:
    """Tell whether the artefact at `path` exists and was trained on the current data.

    Artefacts saved before the fingerprint was recorded count as stale.
    """
    if not path.exists():
        return False
    return joblib.load(path).get("data") == training_fingerprint(train_path)


def with_vocatives(examples: Sequence[tuple[str, Intent]]) -> list[tuple[str, Intent]]:
    """Return the examples plus one copy of each addressed to a generic name."""
    addressed = [
        (f"{VOCATIVES[i % len(VOCATIVES)]}, {text[0].lower()}{text[1:]}", intent)
        for i, (text, intent) in enumerate(examples)
    ]
    return [*examples, *addressed]


def train_default(path: Path, encoder_name: str = DEFAULT_ENCODER) -> "EmbeddingIntentClassifier":
    """Fit on every training example (with vocatives) using `DEFAULT_C`, save and return it.

    Used where the artefact is missing or stale, e.g. on a fresh deployment; `eval/train_intent.py`
    is the full protocol with evaluation.
    """
    examples = with_vocatives(load_examples(TRAIN_PATH))
    classifier = EmbeddingIntentClassifier.train(
        SentenceEncoder(encoder_name),
        [t for t, _ in examples],
        [y for _, y in examples],
        c=DEFAULT_C,
    )
    classifier.save(path, encoder_name, training_fingerprint())
    return classifier


def load_examples(path: Path) -> list[tuple[str, Intent]]:
    """Read a YAML file mapping each intent to its example messages.

    Raises:
        ValueError: If a key is not a known intent.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [(text, Intent(intent)) for intent, texts in data.items() for text in texts]

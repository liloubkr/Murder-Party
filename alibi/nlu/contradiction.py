"""NLI contradiction detector: a cross-encoder scores (reference, new claim) pairs.

The model reads both sentences together and outputs contradiction / entailment / neutral
logits. Label order differs between published checkpoints, so the contradiction index is
read from the model config instead of being hard-coded. Weights are loaded in float32:
some checkpoints ship in float16, which is about ten times slower on CPU. Scores are cached
per pair, since the same references are compared again on every turn.
"""

import logging
from collections.abc import Mapping, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_BATCH_SIZE = 32
MAX_LENGTH = 128
MAX_CACHE_SIZE = 20_000


def _label_index(id2label: Mapping[int, str], prefix: str) -> int:
    for index, label in id2label.items():
        if label.lower().startswith(prefix):
            return int(index)
    raise ValueError(f"no {prefix}* label in {dict(id2label)}")


def contradiction_index(id2label: Mapping[int, str]) -> int:
    """Return the output index of the contradiction label.

    Raises:
        ValueError: If no label of the model is a contradiction label.
    """
    return _label_index(id2label, "contradict")


def entailment_index(id2label: Mapping[int, str]) -> int:
    """Return the output index of the entailment label.

    Raises:
        ValueError: If no label of the model is an entailment label.
    """
    return _label_index(id2label, "entail")


def contradiction_probabilities(logits: torch.Tensor, index: int) -> list[float]:
    """Softmax over the NLI classes, keeping the probability of class `index` per row."""
    return torch.softmax(logits.float(), dim=-1)[:, index].tolist()


class NLIContradictionDetector:
    """`ContradictionDetector` backed by a Hugging Face NLI cross-encoder, on CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        """Load the tokenizer and model (downloaded on first use, then cached locally).

        Args:
            model_name: Hugging Face id of an NLI sequence-classification model.
            batch_size: Pairs scored per forward pass.
        """
        self.model_name = model_name
        self._batch_size = batch_size
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
        self._model = model.eval()
        self._index = contradiction_index(self._model.config.id2label)
        self._entailment = entailment_index(self._model.config.id2label)
        self._cache: dict[tuple[str, str], float] = {}
        logger.info("loaded NLI model %s", model_name)

    def contradiction_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return the contradiction probability of each `(premise, hypothesis)` pair."""
        if len(self._cache) > MAX_CACHE_SIZE:
            self._cache.clear()
        missing = list(dict.fromkeys(p for p in pairs if p not in self._cache))
        for start in range(0, len(missing), self._batch_size):
            batch = missing[start : start + self._batch_size]
            for pair, score in zip(batch, self._score(batch), strict=True):
                self._cache[pair] = score
        return [self._cache[p] for p in pairs]

    def entailment_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return the entailment probability of each `(premise, hypothesis)` pair, uncached."""
        scores: list[float] = []
        for start in range(0, len(pairs), self._batch_size):
            scores += self._score(pairs[start : start + self._batch_size], self._entailment)
        return scores

    def _score(self, pairs: Sequence[tuple[str, str]], index: int | None = None) -> list[float]:
        if not pairs:
            return []
        encoded = self._tokenizer(
            [premise for premise, _ in pairs],
            [hypothesis for _, hypothesis in pairs],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**encoded).logits
        return contradiction_probabilities(logits, self._index if index is None else index)

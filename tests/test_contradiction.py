import pytest
import torch

from alibi.nlu.base import ContradictionDetector
from alibi.nlu.contradiction import (
    NLIContradictionDetector,
    contradiction_index,
    contradiction_probabilities,
)


@pytest.mark.parametrize(
    ("id2label", "index"),
    [
        ({0: "contradiction", 1: "entailment", 2: "neutral"}, 0),
        ({0: "entailment", 1: "neutral", 2: "contradiction"}, 2),
        ({0: "ENTAILMENT", 1: "CONTRADICTION", 2: "NEUTRAL"}, 1),
    ],
)
def test_contradiction_index_follows_model_config(id2label: dict[int, str], index: int) -> None:
    assert contradiction_index(id2label) == index


def test_binary_model_without_contradiction_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="no contradiction label"):
        contradiction_index({0: "entailment", 1: "not_entailment"})


def test_probabilities_are_softmax_of_contradiction_column() -> None:
    logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    probs = contradiction_probabilities(logits, 0)
    assert probs[0] > 0.99
    assert probs[1] == pytest.approx(1 / 3)


def _detector_with_fake_scorer() -> tuple[NLIContradictionDetector, list[list[tuple[str, str]]]]:
    detector = object.__new__(NLIContradictionDetector)
    calls: list[list[tuple[str, str]]] = []

    def fake_score(pairs: list[tuple[str, str]]) -> list[float]:
        calls.append(list(pairs))
        return [0.9 if "not" in h else 0.1 for _, h in pairs]

    detector._batch_size = 2
    detector._cache = {}
    detector._score = fake_score  # type: ignore[method-assign]
    return detector, calls


def test_scores_are_cached_and_batched() -> None:
    detector, calls = _detector_with_fake_scorer()
    pairs = [("a", "b"), ("a", "not b"), ("c", "d"), ("a", "b")]
    assert detector.contradiction_scores(pairs) == [0.1, 0.9, 0.1, 0.1]
    assert calls == [[("a", "b"), ("a", "not b")], [("c", "d")]]
    assert detector.contradiction_scores([("a", "not b")]) == [0.9]
    assert len(calls) == 2
    assert isinstance(detector, ContradictionDetector)

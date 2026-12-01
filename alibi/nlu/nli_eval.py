"""Evaluation of contradiction detectors on the labelled pairs in `data/nli_eval/`.

The task is binary: a pair is positive when its label is `contradiction` (entailment and
neutral are both acceptable for the game). Pairs are split by premise, so that no premise
seen while choosing the threshold appears in the held-out test half.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

NLILabel = Literal["contradiction", "entailment", "neutral"]
Split = Literal["dev", "test"]
PAIRS_PATH = Path("data/nli_eval/pairs.jsonl")
THRESHOLD_STEP = 0.05


class LabelledPair(BaseModel):
    """One (reference, new claim) pair with its gold NLI label."""

    id: int
    premise: str
    hypothesis: str
    label: NLILabel
    category: str

    @property
    def is_contradiction(self) -> bool:
        """True when the game must treat the pair as a contradiction."""
        return self.label == "contradiction"


class Metrics(BaseModel):
    """Binary contradiction metrics at one threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    support: int


def load_pairs(path: Path = PAIRS_PATH) -> list[LabelledPair]:
    """Read the JSON-lines pairs file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [LabelledPair.model_validate_json(line) for line in lines if line.strip()]


def split_by_premise(pairs: list[LabelledPair]) -> dict[Split, list[LabelledPair]]:
    """Assign premises alternately to dev and test, in order of first appearance."""
    premises = list(dict.fromkeys(p.premise for p in pairs))
    dev_premises = set(premises[::2])
    return {
        "dev": [p for p in pairs if p.premise in dev_premises],
        "test": [p for p in pairs if p.premise not in dev_premises],
    }


def metrics_at(scores: list[float], gold: list[bool], threshold: float) -> Metrics:
    """Compute precision, recall, F1 and accuracy when `score >= threshold` is positive."""
    predicted = [s >= threshold for s in scores]
    tp = sum(p and g for p, g in zip(predicted, gold, strict=True))
    fp = sum(p and not g for p, g in zip(predicted, gold, strict=True))
    fn = sum(not p and g for p, g in zip(predicted, gold, strict=True))
    correct = sum(p == g for p, g in zip(predicted, gold, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Metrics(
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=correct / len(gold) if gold else 0.0,
        support=len(gold),
    )


def choose_threshold(scores: list[float], gold: list[bool]) -> Metrics:
    """Pick the threshold with the best F1; ties go to the higher (more precise) threshold.

    Candidates are a coarse 0.05 grid. With a few dozen dev pairs, a finer search would fit
    the noise of individual pairs rather than a stable operating point.
    """
    candidates = [round(THRESHOLD_STEP * i, 2) for i in range(1, round(1 / THRESHOLD_STEP))]
    results = [metrics_at(scores, gold, t) for t in candidates]
    return max(results, key=lambda m: (m.f1, m.threshold))


def load_json(path: Path) -> dict[str, object]:
    """Read a JSON object written by `save_json`."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(data: object, path: Path) -> None:
    """Write `data` as indented JSON, creating the parent folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

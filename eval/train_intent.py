"""Train the intent classifier and compare it with the keyword baseline.

Steps: stratified 80/20 split of `data/intents/train.yaml`; choice of the regularisation
strength by 5-fold cross-validation on the training part; evaluation on the held-out part
and on the hard set of real detective-agent questions (`data/intents/hard.yaml`); final fit
on every training example, each also copied with a generic addressee name
("Madam, where were you?"); artefact saved to the configured `INTENT_MODEL_PATH`.
Metrics go to `eval/results/intent.json` and a summary to the log. Runs on CPU, no LLM call.

`--c` fixes the regularisation strength instead (the deployed model uses `DEFAULT_C`); the
cross-validation scores are still logged.

Usage:
    python eval/train_intent.py [--encoder NAME] [--c VALUE]
"""

import argparse
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from alibi.config import get_settings
from alibi.engine.router import DEFAULT_CONFIDENCE_THRESHOLD
from alibi.nlu.intent_eval import evaluate
from alibi.nlu.intent_model import (
    DEFAULT_ENCODER,
    HARD_PATH,
    TRAIN_PATH,
    EmbeddingIntentClassifier,
    SentenceEncoder,
    load_examples,
    training_fingerprint,
    with_vocatives,
)
from alibi.nlu.keyword_intent import KeywordIntentClassifier
from alibi.nlu.labels import Intent
from alibi.nlu.nli_eval import save_json

logger = logging.getLogger("train_intent")
RESULTS_PATH = Path("eval/results/intent.json")
C_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
SEED = 0


class _CachedEncoder:
    """Encoder that embeds each distinct text once, however many models are fitted."""

    def __init__(self, base: SentenceEncoder) -> None:
        self._base = base
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            self._cache.update(zip(missing, self._base.encode(missing), strict=True))
        return np.stack([self._cache[t] for t in texts])


def _cross_validate(
    encoder: _CachedEncoder, texts: list[str], labels: list[Intent], c: float
) -> float:
    """Mean macro F1 over 5 folds, augmenting the training folds only.

    Augmenting before splitting would put an example and its addressed copy on both sides.
    """
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for train_idx, val_idx in folds.split(texts, [y.value for y in labels]):
        fold = with_vocatives([(texts[i], labels[i]) for i in train_idx])
        model = EmbeddingIntentClassifier.train(
            encoder, [t for t, _ in fold], [y for _, y in fold], c=c
        )
        predicted = [p.intent.value for p in model.predict_batch([texts[i] for i in val_idx])]
        expected = [labels[i].value for i in val_idx]
        scores.append(f1_score(expected, predicted, average="macro", zero_division=0))
    return float(np.mean(scores))


def main() -> None:
    """Train, evaluate, save."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--c", type=float, help="regularisation strength (default: by CV)")
    args = parser.parse_args()

    examples = load_examples(TRAIN_PATH)
    hard = load_examples(HARD_PATH)
    texts = [t for t, _ in examples]
    labels = [label for _, label in examples]
    train_x, test_x, train_y, test_y = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    augmented = with_vocatives(examples)
    encoder = _CachedEncoder(SentenceEncoder(args.encoder))
    encoder.encode([t for t, _ in augmented] + [t for t, _ in hard])

    cv = {c: _cross_validate(encoder, train_x, train_y, c) for c in C_GRID}
    best_c = args.c or max(cv, key=lambda c: cv[c])
    logger.info("cross-validated macro F1 by C: %s -> C=%s", cv, best_c)

    train_aug = with_vocatives(list(zip(train_x, train_y, strict=True)))
    trained = EmbeddingIntentClassifier.train(
        encoder, [t for t, _ in train_aug], [y for _, y in train_aug], c=best_c
    )
    keyword = KeywordIntentClassifier()
    threshold = DEFAULT_CONFIDENCE_THRESHOLD
    hard_x = [t for t, _ in hard]
    hard_y = [label for _, label in hard]
    report: dict[str, object] = {"encoder": args.encoder, "c": best_c, "cv_macro_f1": cv}
    for name, x, y in (("test", test_x, test_y), ("hard", hard_x, hard_y)):
        for model_name, predict in (
            ("trained", trained.predict_batch),
            ("keyword", lambda items: [keyword.predict(t) for t in items]),
        ):
            metrics = evaluate(predict(x), y, threshold)
            report[f"{name}_{model_name}"] = metrics.model_dump()
            logger.info(
                "%s %s: accuracy %.2f, macro F1 %.2f, coverage %.2f, routed precision %.2f",
                name,
                model_name,
                metrics.accuracy,
                metrics.macro_f1,
                metrics.coverage,
                metrics.routed_precision,
            )
    order = [intent.value for intent in Intent]
    hard_predicted = [p.intent.value for p in trained.predict_batch(hard_x)]
    report["hard_confusion"] = {
        "labels": order,
        "matrix": confusion_matrix(
            [y.value for y in hard_y], hard_predicted, labels=order
        ).tolist(),
    }
    report["hard_errors"] = [
        {"text": t, "expected": y.value, "predicted": p}
        for t, y, p in zip(hard_x, hard_y, hard_predicted, strict=True)
        if y.value != p
    ]

    # Only the regression and the encoder's name are saved, so the cached vectors are fine.
    final = EmbeddingIntentClassifier.train(
        encoder, [t for t, _ in augmented], [y for _, y in augmented], c=best_c
    )
    path = get_settings().intent_model_path
    final.save(path, args.encoder, training_fingerprint())
    save_json(report, RESULTS_PATH)
    logger.info("model saved to %s, metrics to %s", path, RESULTS_PATH)


if __name__ == "__main__":
    main()

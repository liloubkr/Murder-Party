"""Compare NLI models on the labelled pairs and choose the contradiction threshold.

For each model: score every pair, pick the threshold with the best F1 on the dev half,
report metrics on the held-out test half, and time a typical turn on CPU (3 new claims
against 60 references, cold cache). Results go to `eval/results/nli.json`.

Usage:
    python eval/tune_nli.py [--models MODEL ...]
"""

import argparse
import logging
import time
from pathlib import Path

from alibi.nlu.contradiction import NLIContradictionDetector
from alibi.nlu.nli_eval import (
    choose_threshold,
    load_pairs,
    metrics_at,
    save_json,
    split_by_premise,
)

logger = logging.getLogger("tune_nli")

DEFAULT_MODELS = (
    "cross-encoder/nli-deberta-v3-xsmall",
    "cross-encoder/nli-deberta-v3-small",
    "cross-encoder/nli-deberta-v3-base",
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
)
RESULTS_PATH = Path("eval/results/nli.json")
TURN_CLAIMS = 3
TURN_REFERENCES = 60
TIMING_RUNS = 3


def evaluate(model_name: str) -> dict[str, object]:
    """Evaluate one model; return its threshold, dev/test metrics and latency."""
    pairs = load_pairs()
    splits = split_by_premise(pairs)
    detector = NLIContradictionDetector(model_name)

    scores = dict(
        zip(
            [p.id for p in pairs],
            detector.contradiction_scores([(p.premise, p.hypothesis) for p in pairs]),
            strict=True,
        )
    )
    dev, test = splits["dev"], splits["test"]
    chosen = choose_threshold([scores[p.id] for p in dev], [p.is_contradiction for p in dev])
    on_test = metrics_at(
        [scores[p.id] for p in test], [p.is_contradiction for p in test], chosen.threshold
    )
    errors = [
        {"id": p.id, "label": p.label, "category": p.category, "score": round(scores[p.id], 3)}
        for p in test
        if (scores[p.id] >= chosen.threshold) != p.is_contradiction
    ]

    references = [p.premise for p in pairs][:TURN_REFERENCES]
    claims = [f"Claim number {i}: I was somewhere else at {20 + i}:00." for i in range(TURN_CLAIMS)]
    turn_pairs = [(r, c) for c in claims for r in references]
    timings = []
    for _ in range(TIMING_RUNS):
        fresh = NLIContradictionDetector(model_name)
        start = time.perf_counter()
        fresh.contradiction_scores(turn_pairs)
        timings.append(time.perf_counter() - start)
    turn_seconds = sorted(timings)[len(timings) // 2]

    return {
        "model": model_name,
        "threshold": round(chosen.threshold, 3),
        "dev": chosen.model_dump(),
        "test": on_test.model_dump(),
        "turn_seconds": round(turn_seconds, 3),
        "test_errors": errors,
    }


def main() -> None:
    """Run the comparison and write the results file."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    args = parser.parse_args()

    results = [evaluate(name) for name in args.models]
    save_json(results, RESULTS_PATH)
    logger.info("%-46s %6s %6s %6s %6s %8s", "model", "thr", "P", "R", "F1", "turn(s)")
    for r in results:
        test = r["test"]
        logger.info(
            "%-46s %6.2f %6.2f %6.2f %6.2f %8.2f",
            r["model"],
            r["threshold"],
            test["precision"],
            test["recall"],
            test["f1"],
            r["turn_seconds"],
        )
    logger.info("written to %s", RESULTS_PATH)


if __name__ == "__main__":
    main()

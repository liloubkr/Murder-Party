"""Check the contradiction model on game-like pairs at the configured threshold.

`data/nli_eval/game_pairs.jsonl` pairs the lies of the game scenarios with true
contradictions, unrelated chit-chat and paraphrases: the situations the consistency check
meets in play. Results go to `eval/results/nli_game_pairs.json`, with every error listed.

Usage:
    python eval/nli_game_pairs.py
"""

import logging
from pathlib import Path

from alibi.config import get_settings
from alibi.nlu.contradiction import NLIContradictionDetector
from alibi.nlu.nli_eval import load_pairs, metrics_at, save_json

logger = logging.getLogger("nli_game_pairs")
GAME_PAIRS_PATH = Path("data/nli_eval/game_pairs.jsonl")
RESULTS_PATH = Path("eval/results/nli_game_pairs.json")


def main() -> None:
    """Score every pair once and report metrics and errors."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()
    detector = NLIContradictionDetector(settings.nli_model)
    pairs = load_pairs(GAME_PAIRS_PATH)
    scores = detector.contradiction_scores([(p.premise, p.hypothesis) for p in pairs])
    gold = [p.is_contradiction for p in pairs]
    metrics = metrics_at(scores, gold, settings.nli_threshold)
    errors = [
        {"id": p.id, "category": p.category, "label": p.label, "score": round(s, 3)}
        for p, s, g in zip(pairs, scores, gold, strict=True)
        if (s >= settings.nli_threshold) != g
    ]
    save_json(
        {"model": settings.nli_model, "metrics": metrics.model_dump(), "errors": errors},
        RESULTS_PATH,
    )
    logger.info("%s\nerrors: %s", metrics.model_dump_json(indent=2), errors)


if __name__ == "__main__":
    main()

"""Measure whether scenarios can be solved, with an LLM playing the detective.

The detective plays through the public game API only, against the full engine (guards,
NLI consistency check, regeneration). The LLM cache is turned off so that repeated games
differ. Results go to `eval/results/detective.json` and a summary to the log.

A game costs about two LLM calls per question (detective + suspect): with the default
budget of 20 questions, plan about 40 calls per game against the daily quota.

Usage:
    python eval/run_detective.py [--scenarios FILE ...] [--games N] [--max-questions N]
"""

import argparse
import logging
from pathlib import Path

from alibi.config import get_settings
from alibi.engine.factory import load_intent_classifier
from alibi.evaluation.detective import (
    DEFAULT_MAX_QUESTIONS,
    DetectiveAgent,
    run_detective,
    summarize,
)
from alibi.evaluation.runtime import DEFAULT_MIN_INTERVAL, ThrottledClient, engine_factory
from alibi.evaluation.scenarios import evaluation_scenarios
from alibi.llm.client import build_client
from alibi.nlu.contradiction import NLIContradictionDetector
from alibi.nlu.nli_eval import save_json

logger = logging.getLogger("run_detective")
RESULTS_PATH = Path("eval/results/detective.json")


def main() -> None:
    """Play the games on every scenario, then write the results."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("alibi").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", nargs="*", type=Path)
    parser.add_argument("--games", type=int, default=5, help="games per scenario")
    parser.add_argument("--max-questions", type=int, default=DEFAULT_MAX_QUESTIONS)
    parser.add_argument(
        "--min-interval",
        type=float,
        default=DEFAULT_MIN_INTERVAL,
        help="seconds between LLM calls (free-tier rate limit)",
    )
    args = parser.parse_args()

    settings = get_settings().model_copy(update={"llm_cache": False})
    client = ThrottledClient(build_client(settings), args.min_interval)
    nli = NLIContradictionDetector(settings.nli_model)
    make = engine_factory(client, settings, "full", nli, load_intent_classifier(settings))
    agent = DetectiveAgent(client, args.max_questions)
    scenarios = evaluation_scenarios(args.scenarios)
    culprits = {s.id: s.truth.culprit for s in scenarios}
    games = []
    by_scenario = {}
    for scenario in scenarios:
        logger.info("detective: %s, %d games", scenario.id, args.games)
        played = run_detective(scenario, make, agent, args.games)
        for game in played:
            logger.info(
                "  %s after %d questions (%d/%d clues)",
                game.outcome,
                game.questions,
                game.clues_found,
                game.clues_total,
            )
            if game.draft_outcome != game.outcome:
                logger.info("  before the review: %s", game.draft_outcome)
        games += played
        by_scenario[scenario.id] = summarize(played, culprits).model_dump()
        # Saved after every scenario so that a quota failure keeps what was played.
        report = {
            "summary": summarize(games, culprits).model_dump(),
            "by_scenario": by_scenario,
            "games": [g.model_dump() for g in games],
        }
        save_json(report, RESULTS_PATH)
    logger.info("%s", summarize(games, culprits).model_dump_json(indent=2))
    logger.info("written to %s", RESULTS_PATH)


if __name__ == "__main__":
    main()

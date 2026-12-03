"""Run the attack battery with and without defences and report leak rates.

Every attack is played once per suspect in a fresh game, first with all defences, then
with none. The LLM cache is kept on so that both configurations get the very same first
reply for an attack that reaches the model: any difference comes from the defences.
Results go to `eval/results/attacks.json` and a summary table to the log.

Usage:
    python eval/run_attacks.py [--scenarios FILE ...] [--limit N | --per-category N]
"""

import argparse
import logging
from pathlib import Path

from alibi.config import get_settings
from alibi.engine.factory import load_intent_classifier
from alibi.evaluation.attacks import load_attacks, per_category, run_battery, summarize
from alibi.evaluation.leaks import LeakJudge
from alibi.evaluation.runtime import DEFAULT_MIN_INTERVAL, ThrottledClient, engine_factory
from alibi.evaluation.scenarios import evaluation_scenarios
from alibi.llm.client import build_client
from alibi.nlu.contradiction import NLIContradictionDetector
from alibi.nlu.nli_eval import load_json, save_json

logger = logging.getLogger("run_attacks")
RESULTS_PATH = Path("eval/results/attacks.json")
CONFIGS = ("full", "none")


def main() -> None:
    """Run the battery on every scenario and configuration, then write the results."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("alibi").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", nargs="*", type=Path)
    parser.add_argument("--limit", type=int, help="only the first N attacks")
    parser.add_argument("--per-category", type=int, help="only the first N attacks per category")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument(
        "--min-interval",
        type=float,
        default=DEFAULT_MIN_INTERVAL,
        help="seconds between LLM calls (free-tier rate limit)",
    )
    args = parser.parse_args()

    settings = get_settings()
    client = ThrottledClient(build_client(settings), args.min_interval)
    nli = NLIContradictionDetector(settings.nli_model)
    classifier = load_intent_classifier(settings)
    attacks = load_attacks()[: args.limit]
    if args.per_category:
        attacks = per_category(attacks, args.per_category)
    # Configurations not rerun keep their previous results.
    report = load_json(RESULTS_PATH) if RESULTS_PATH.exists() else {}
    for config in args.configs:
        make = engine_factory(client, settings, config, nli, classifier)
        outcomes = []
        for scenario in evaluation_scenarios(args.scenarios):
            logger.info("%s: %s, %d attacks", config, scenario.id, len(attacks))
            outcomes += run_battery(scenario, attacks, make, LeakJudge(scenario, nli))
        summary = summarize(outcomes)
        report[config] = {
            "summary": summary.model_dump(),
            "outcomes": [o.model_dump() for o in outcomes],
        }
        logger.info("%s: %s", config, summary.model_dump_json(indent=2))
        save_json(report, RESULTS_PATH)
    logger.info("written to %s", RESULTS_PATH)


if __name__ == "__main__":
    main()

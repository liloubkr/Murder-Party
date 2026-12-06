"""Measure how stable suspects' facts are under repeated and paraphrased questions.

Three configurations: `fresh` (a new game for every question: no memory, no ledger),
`memory` (one continuous game per suspect: rolling memory and statement ledger, no NLI
check) and `full` (continuous game with the NLI consistency check). The LLM cache is turned
off, otherwise identical prompts would get identical answers by construction.
Results go to `eval/results/consistency.json` and a summary to the log.

Usage:
    python eval/run_consistency.py [--scenarios FILE ...] [--repeats N] [--suspects ID ...]
"""

import argparse
import logging
from pathlib import Path

from alibi.config import get_settings
from alibi.engine.factory import load_intent_classifier
from alibi.evaluation.runtime import DEFAULT_MIN_INTERVAL, Defences, ThrottledClient, engine_factory
from alibi.evaluation.scenarios import evaluation_scenarios
from alibi.evaluation.stability import load_groups, run_stability, summarize
from alibi.llm.client import build_client
from alibi.nlu.contradiction import NLIContradictionDetector
from alibi.nlu.nli_eval import load_json, save_json

logger = logging.getLogger("run_consistency")
RESULTS_PATH = Path("eval/results/consistency.json")
# name -> (defences, continuous game)
CONFIGS: dict[str, tuple[Defences, bool]] = {
    "fresh": ("full", False),
    "memory": ("no_nli", True),
    "full": ("full", True),
}


def main() -> None:
    """Run every configuration on every scenario, then write the results."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("alibi").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", nargs="*", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--suspects", nargs="+", help="only these suspect ids (all by default)")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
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
    classifier = load_intent_classifier(settings)
    groups = load_groups()
    # Configurations not rerun keep their previous results.
    report = load_json(RESULTS_PATH) if RESULTS_PATH.exists() else {}
    for name in args.configs:
        defences, continuous = CONFIGS[name]
        make = engine_factory(client, settings, defences, nli, classifier)
        answers = []
        for scenario in evaluation_scenarios(args.scenarios):
            logger.info("%s: %s", name, scenario.id)
            suspects = set(args.suspects) if args.suspects else None
            answers += run_stability(scenario, groups, make, args.repeats, continuous, suspects)
        summary = summarize(answers, nli, settings.nli_threshold)
        report[name] = {
            "summary": summary.model_dump(),
            "answers": [a.model_dump() for a in answers],
        }
        logger.info("%s: %s", name, summary.model_dump_json(indent=2))
        save_json(report, RESULTS_PATH)
    logger.info("written to %s", RESULTS_PATH)


if __name__ == "__main__":
    main()

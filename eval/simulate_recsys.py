"""Compare the recommender with random picks on simulated players.

Runs several seeds (a new library and population each) and reports the mean and spread of
each metric per policy. Pure Python, a few seconds, no LLM call. Results go to
`eval/results/recsys.json` and a summary to the log.

Usage:
    python eval/simulate_recsys.py [--seeds N] [--players N] [--sessions N] [--library N]
"""

import argparse
import logging
import random
from pathlib import Path
from statistics import mean, stdev

from alibi.evaluation.recsys_sim import make_library, make_player, simulate
from alibi.evaluation.scenarios import FIXTURE_PATH
from alibi.nlu.nli_eval import save_json
from alibi.scenarios.loader import load_scenario

logger = logging.getLogger("simulate_recsys")
RESULTS_PATH = Path("eval/results/recsys.json")
POLICIES = ("recommender", "random")
METRICS = ("challenge_gap", "mean_stars", "solve_rate", "repeat_rate", "final_rating_error")


def main() -> None:
    """Simulate every policy on every seed, then write the results."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--players", type=int, default=200)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--library", type=int, default=12)
    args = parser.parse_args()

    template = load_scenario(FIXTURE_PATH)
    runs: dict[str, list[dict[str, float]]] = {p: [] for p in POLICIES}
    for seed in range(args.seeds):
        rng = random.Random(seed)
        scenarios, truth = make_library(template, args.library, rng)
        players = [make_player(rng) for _ in range(args.players)]
        for policy in POLICIES:
            result = simulate(policy, scenarios, truth, players, args.sessions, random.Random(seed))
            runs[policy].append(result.model_dump(exclude={"policy"}))
    summary = {
        policy: {
            metric: {
                "mean": mean(r[metric] for r in results),
                "std": stdev(r[metric] for r in results) if len(results) > 1 else 0.0,
            }
            for metric in METRICS
        }
        for policy, results in runs.items()
    }
    for policy, metrics in summary.items():
        logger.info(
            "%s: %s",
            policy,
            ", ".join(f"{m} {v['mean']:.3f} (+/- {v['std']:.3f})" for m, v in metrics.items()),
        )
    save_json({"settings": vars(args), "summary": summary, "runs": runs}, RESULTS_PATH)
    logger.info("written to %s", RESULTS_PATH)


if __name__ == "__main__":
    main()

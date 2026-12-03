"""Offline evaluation of the recommender with simulated players.

Three scenarios are too few to evaluate a recommender on real play, so the evaluation
simulates a larger library and population:

- each scenario has a hidden true difficulty (an Elo rating) and two themes; its author
  prior is the true difficulty plus noise, as when an author guesses;
- each player has a hidden true skill and a taste in [-1, 1] for every theme;
- a game is solved with the Elo probability of true skill against true difficulty;
- stars grow with the player's taste for the themes and with how well the challenge
  fitted (a solve probability near `TARGET_SOLVE` is the most enjoyable).

Policies pick the next scenario for each player, session after session; the recommender
learns ratings from outcomes and stars like the real system, all players sharing the
scenario ratings. A random policy among unplayed scenarios is the baseline.
"""

import random
from collections.abc import Callable
from statistics import mean

from pydantic import BaseModel

from alibi.engine.api import Outcome
from alibi.recsys.elo import PLAYER_START, SCALE, solve_probability, update
from alibi.recsys.recommender import TARGET_SOLVE, PastGame, recommend
from alibi.scenarios.schema import Scenario

THEMES = ("manor", "train", "theatre", "poison", "art", "blackmail", "period", "family")
PRIOR_NOISE = 0.15


class SimPlayer(BaseModel):
    """A simulated player with hidden skill and theme tastes."""

    skill: float
    tastes: dict[str, float]


class SimResult(BaseModel):
    """Averages of one policy over every simulated session."""

    policy: str
    challenge_gap: float
    mean_stars: float
    solve_rate: float
    repeat_rate: float
    final_rating_error: float


Policy = Callable[[SimPlayer, float, list[PastGame], dict[str, float]], str]


def make_library(
    template: Scenario, size: int, rng: random.Random
) -> tuple[list[Scenario], dict[str, float]]:
    """Return `size` scenarios built from `template` and their hidden true ratings."""
    scenarios, truth = [], {}
    for i in range(size):
        difficulty = rng.uniform(0.05, 0.95)
        prior = min(1.0, max(0.0, difficulty + rng.gauss(0.0, PRIOR_NOISE)))
        scenario = template.model_copy(
            update={
                "id": f"sim-{i:02d}",
                "difficulty_prior": prior,
                "themes": rng.sample(THEMES, 2),
            }
        )
        scenarios.append(scenario)
        truth[scenario.id] = 700.0 + 600.0 * difficulty
    return scenarios, truth


def make_player(rng: random.Random) -> SimPlayer:
    """Draw a player around the average skill with random tastes."""
    return SimPlayer(
        skill=rng.gauss(PLAYER_START, 150.0),
        tastes={theme: rng.uniform(-1.0, 1.0) for theme in THEMES},
    )


def simulate(
    policy_name: str,
    scenarios: list[Scenario],
    truth: dict[str, float],
    players: list[SimPlayer],
    sessions: int,
    rng: random.Random,
) -> SimResult:
    """Play `sessions` games per player with the named policy (`recommender` or `random`)."""
    ratings = {s.id: 700.0 + 600.0 * s.difficulty_prior for s in scenarios}
    by_id = {s.id: s for s in scenarios}
    gaps, stars_given, solves, repeats, errors = [], [], [], [], []
    for player in players:
        rating = PLAYER_START
        history: list[PastGame] = []
        for _ in range(sessions):
            if policy_name == "recommender":
                choice = recommend(rating, scenarios, ratings, history)[0].scenario_id
            else:
                played = {g.scenario_id for g in history}
                pool = [s.id for s in scenarios if s.id not in played] or [s.id for s in scenarios]
                choice = rng.choice(pool)
            chance = solve_probability(player.skill, truth[choice])
            outcome: Outcome = "solved" if rng.random() < chance else "wrong_suspect"
            stars = _stars(player, by_id[choice], chance, rng)
            repeats.append(any(g.scenario_id == choice for g in history))
            history.append(PastGame(scenario_id=choice, stars=stars))
            rating, ratings[choice] = update(rating, ratings[choice], outcome)
            gaps.append(abs(chance - TARGET_SOLVE))
            stars_given.append(stars)
            solves.append(outcome == "solved")
        errors.append(abs(rating - player.skill) / SCALE)
    return SimResult(
        policy=policy_name,
        challenge_gap=mean(gaps),
        mean_stars=mean(stars_given),
        solve_rate=mean(solves),
        repeat_rate=mean(repeats),
        final_rating_error=mean(errors),
    )


def _stars(player: SimPlayer, scenario: Scenario, chance: float, rng: random.Random) -> int:
    taste = mean(player.tastes[t] for t in scenario.themes)
    fit = 1.0 - abs(chance - TARGET_SOLVE) / max(TARGET_SOLVE, 1.0 - TARGET_SOLVE)
    raw = 3.0 + 1.5 * taste + 1.5 * (fit - 0.5) + rng.gauss(0.0, 0.5)
    return int(min(5, max(1, round(raw))))

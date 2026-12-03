"""Elo-like skill ratings: each game is a match between a player and a scenario.

The player "wins" by solving the case. A solve raises the player's rating and lowers the
scenario's (it proved easier than rated); a failure does the opposite. Finding the culprit
without enough evidence counts as a draw. Scenarios start from their author-given
`difficulty_prior`, players from `PLAYER_START`.
"""

from alibi.engine.api import Outcome

PLAYER_START = 1000.0
# difficulty_prior 0.0 -> 700, 0.5 -> 1000, 1.0 -> 1300.
SCENARIO_BASE = 700.0
SCENARIO_SPAN = 600.0
SCALE = 400.0
K_PLAYER = 32.0
# Scenarios move more slowly: one player's luck should not re-rate a case for everyone.
K_SCENARIO = 16.0

OUTCOME_SCORES: dict[Outcome, float] = {
    "solved": 1.0,
    "insufficient_evidence": 0.5,
    "wrong_suspect": 0.0,
}


def scenario_start(difficulty_prior: float) -> float:
    """Initial rating of a scenario from its author-given difficulty in [0, 1]."""
    return SCENARIO_BASE + SCENARIO_SPAN * difficulty_prior


def solve_probability(player: float, scenario: float) -> float:
    """Expected score of `player` against `scenario`, read as a chance to solve it."""
    return 1.0 / (1.0 + 10.0 ** ((scenario - player) / SCALE))


def update(player: float, scenario: float, outcome: Outcome) -> tuple[float, float]:
    """Return the new `(player, scenario)` ratings after one game."""
    surprise = OUTCOME_SCORES[outcome] - solve_probability(player, scenario)
    return player + K_PLAYER * surprise, scenario - K_SCENARIO * surprise

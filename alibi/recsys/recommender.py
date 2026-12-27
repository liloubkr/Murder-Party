"""Next-scenario recommendation: skill match, theme affinity and novelty.

Scenarios never played always come first: replaying a mystery whose culprit you know has
no value (a weighted novelty term still let 8 % of simulated picks be replays). Within each
group, score = 0.6 * skill + 0.4 * themes, each criterion in [0, 1]:

- skill: closeness of the player's solve probability to `TARGET_SOLVE` (a case that is a
  little hard is more fun than one that is certain or hopeless);
- themes: how the player rated past games sharing the scenario's themes (neutral 0.5
  without rated games).

Every recommendation carries the reasons shown to the player.
"""

from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel

from alibi.recsys.elo import solve_probability
from alibi.scenarios.schema import Scenario

TARGET_SOLVE = 0.6
WEIGHTS = {"skill": 0.6, "themes": 0.4}


class PastGame(BaseModel):
    """What the recommender needs to know about one past game."""

    scenario_id: str
    stars: int | None = None


class Recommendation(BaseModel):
    """One scored scenario, best first in `recommend`'s result."""

    scenario_id: str
    score: float
    played: bool
    solve_probability: float
    criteria: dict[str, float]
    reasons: list[str]


def recommend(
    player_rating: float,
    scenarios: Sequence[Scenario],
    scenario_ratings: dict[str, float],
    history: Sequence[PastGame],
) -> list[Recommendation]:
    """Score every scenario for this player: unplayed first, then by score (stable)."""
    played = {g.scenario_id for g in history}
    preferences = theme_preferences(scenarios, history)
    results = []
    for scenario in scenarios:
        # Best when the chance to solve is close to the target, neither too easy nor too hard.
        chance = solve_probability(player_rating, scenario_ratings[scenario.id])
        criteria = {
            "skill": 1.0 - abs(chance - TARGET_SOLVE) / max(TARGET_SOLVE, 1.0 - TARGET_SOLVE),
            "themes": _theme_affinity(scenario, preferences),
        }
        score = sum(WEIGHTS[name] * value for name, value in criteria.items())
        results.append(
            Recommendation(
                scenario_id=scenario.id,
                score=score,
                played=scenario.id in played,
                solve_probability=chance,
                criteria=criteria,
                reasons=_reasons(scenario, chance, preferences, scenario.id in played),
            )
        )
    return sorted(results, key=lambda r: (r.played, -r.score))


def theme_preferences(
    scenarios: Sequence[Scenario], history: Sequence[PastGame]
) -> dict[str, float]:
    """Mean rating per theme over rated games, mapped from 1..5 stars to -1..1."""
    themes = {s.id: s.themes for s in scenarios}
    votes: dict[str, list[float]] = defaultdict(list)
    for game in history:
        if game.stars is None or game.scenario_id not in themes:
            continue
        for theme in themes[game.scenario_id]:
            # 1 star -> -1, 3 stars -> 0, 5 stars -> 1.
            votes[theme].append((game.stars - 3) / 2)
    return {theme: sum(v) / len(v) for theme, v in votes.items()}


def _theme_affinity(scenario: Scenario, preferences: dict[str, float]) -> float:
    known = [preferences[t] for t in scenario.themes if t in preferences]
    # Neutral 0.5 when the player has rated none of these themes.
    return 0.5 if not known else (sum(known) / len(known) + 1.0) / 2.0


def _reasons(
    scenario: Scenario, chance: float, preferences: dict[str, float], played: bool
) -> list[str]:
    reasons = []
    if chance < TARGET_SOLVE - 0.2:
        reasons.append(f"A real challenge for you: about {chance:.0%} chance to solve it.")
    elif chance > TARGET_SOLVE + 0.2:
        reasons.append(f"Should be comfortable: about {chance:.0%} chance to solve it.")
    else:
        reasons.append(f"Matches your level: about {chance:.0%} chance to solve it.")
    liked = [t for t in scenario.themes if preferences.get(t, 0.0) > 0]
    if liked:
        reasons.append("Themes you enjoyed: " + ", ".join(liked) + ".")
    reasons.append("Already played." if played else "You have not played it yet.")
    return reasons

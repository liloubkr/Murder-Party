"""Glue between the recommender and the database, used by the front-ends."""

from collections.abc import Sequence

from alibi.engine.api import Outcome
from alibi.recsys.elo import PLAYER_START, scenario_start, update
from alibi.recsys.recommender import PastGame, Recommendation, recommend
from alibi.scenarios.schema import Scenario
from alibi.storage.db import Database, Player


def scenario_ratings(db: Database, scenarios: Sequence[Scenario]) -> dict[str, float]:
    """Current rating of every scenario: stored, else from its difficulty prior."""
    return {
        s.id: stored
        if (stored := db.scenario_rating(s.id)) is not None
        else scenario_start(s.difficulty_prior)
        for s in scenarios
    }


def record_result(
    db: Database, player: Player, scenario: Scenario, outcome: Outcome
) -> tuple[float, float]:
    """Update and store both ratings after a finished game; return the new ones."""
    current = scenario_ratings(db, [scenario])[scenario.id]
    new_player, new_scenario = update(player.rating or PLAYER_START, current, outcome)
    db.set_player_rating(player.id, new_player)
    db.set_scenario_rating(scenario.id, new_scenario)
    return new_player, new_scenario


def recommend_for(
    db: Database, player: Player, scenarios: Sequence[Scenario]
) -> list[Recommendation]:
    """Rank the library for this player, best first."""
    history = [
        PastGame(scenario_id=g.scenario_id, stars=g.stars)
        for g in db.history(player.id)
        if g.ended_at is not None
    ]
    return recommend(
        player.rating or PLAYER_START, scenarios, scenario_ratings(db, scenarios), history
    )

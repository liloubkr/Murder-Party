import random
from pathlib import Path

import pytest

from alibi.engine.api import Verdict
from alibi.evaluation.recsys_sim import make_library, make_player, simulate
from alibi.recsys.elo import PLAYER_START, scenario_start, solve_probability, update
from alibi.recsys.recommender import PastGame, recommend, theme_preferences
from alibi.recsys.service import recommend_for, record_result, scenario_ratings
from alibi.scenarios.schema import Scenario
from alibi.storage.db import Database, Rating


def variant(scenario: Scenario, sid: str, prior: float, themes: list[str]) -> Scenario:
    return scenario.model_copy(update={"id": sid, "difficulty_prior": prior, "themes": themes})


@pytest.fixture
def library(scenario: Scenario) -> list[Scenario]:
    return [
        variant(scenario, "easy", 0.2, ["manor", "poison"]),
        variant(scenario, "medium", 0.5, ["train"]),
        variant(scenario, "hard", 0.9, ["theatre", "poison"]),
    ]


def test_elo_basics() -> None:
    assert scenario_start(0.5) == PLAYER_START
    assert solve_probability(1000, 1000) == 0.5
    assert solve_probability(1200, 1000) > 0.75
    player, case = update(1000, 1000, "solved")
    assert player == 1016 and case == 992
    player, case = update(1000, 1000, "insufficient_evidence")
    assert player == 1000 and case == 1000
    player, _ = update(1000, 1300, "wrong_suspect")
    assert 995 < player < 1000  # losing to a hard case costs little


def test_new_player_gets_the_level_match_first(library: list[Scenario]) -> None:
    ratings = {s.id: scenario_start(s.difficulty_prior) for s in library}
    ranking = recommend(PLAYER_START, library, ratings, [])
    # Target 60 %: the medium case (50 %) beats the easy (~85 %) and the hard (~15 %).
    assert [r.scenario_id for r in ranking][0] == "medium"
    assert ranking[0].criteria["themes"] == 0.5 and not ranking[0].played
    assert "Matches your level" in ranking[0].reasons[0]
    hard = next(r for r in ranking if r.scenario_id == "hard")
    assert "A real challenge" in hard.reasons[0]


def test_played_scenarios_and_liked_themes_change_the_ranking(library: list[Scenario]) -> None:
    ratings = {s.id: scenario_start(s.difficulty_prior) for s in library}
    history = [PastGame(scenario_id="medium", stars=2), PastGame(scenario_id="easy", stars=5)]
    assert theme_preferences(library, history) == {"manor": 1.0, "poison": 1.0, "train": -0.5}
    ranking = recommend(1200.0, library, ratings, history)
    assert ranking[0].scenario_id == "hard"
    assert "Themes you enjoyed: poison." in ranking[0].reasons
    medium = ranking[-1]
    assert medium.scenario_id == "medium" and medium.played
    assert medium.criteria["themes"] == 0.25
    # Played scenarios come last even when they score higher.
    assert [r.played for r in ranking] == [False, True, True]


def test_service_updates_ratings_and_recommends(tmp_path: Path, library: list[Scenario]) -> None:
    db = Database(tmp_path / "alibi.db")
    player = db.player("Alice")
    assert scenario_ratings(db, library)["hard"] == scenario_start(0.9)

    game = db.start_game(player.id, "medium")
    verdict = Verdict(
        outcome="solved", accused_id="anna", culprit_id="anna", confession="", truth_summary=""
    )
    db.finish_game(game, verdict, clues_found=3)
    db.rate(game, Rating(stars=5))
    new_player, new_case = record_result(db, player, library[1], "solved")
    assert new_player > PLAYER_START and new_case < scenario_start(0.5)
    assert db.scenario_rating("medium") == new_case

    player = db.player("Alice")
    assert player.rating == new_player
    ranking = recommend_for(db, player, library)
    assert ranking[-1].scenario_id == "medium" and ranking[-1].played


def test_simulation_recommender_fits_the_challenge_better_than_random(scenario: Scenario) -> None:
    rng = random.Random(0)
    scenarios, truth = make_library(scenario, 10, rng)
    players = [make_player(rng) for _ in range(60)]
    rec = simulate("recommender", scenarios, truth, players, 5, random.Random(0))
    base = simulate("random", scenarios, truth, players, 5, random.Random(0))
    assert rec.repeat_rate == base.repeat_rate == 0.0
    assert rec.challenge_gap < base.challenge_gap
    assert 1.0 <= rec.mean_stars <= 5.0

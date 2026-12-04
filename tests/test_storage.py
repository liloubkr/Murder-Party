from pathlib import Path

import pytest
from pydantic import ValidationError

from alibi.engine.api import TurnResult, Verdict
from alibi.storage.db import Database, Rating


def verdict(outcome: str, accused: str = "anna") -> Verdict:
    return Verdict(
        outcome=outcome,  # type: ignore[arg-type]
        accused_id=accused,
        culprit_id="anna",
        confession=None,
        truth_summary="Anna did it.",
    )


def turn(message: str) -> TurnResult:
    return TurnResult(suspect_id="ben", player_message=message, reply="Yes.", source="llm")


@pytest.fixture
def db(tmp_path: Path) -> Database:
    return Database(tmp_path / "sub" / "alibi.db")


def test_player_is_created_once_and_keeps_its_rating(db: Database) -> None:
    alice = db.player("  Alice ")
    assert alice.name == "Alice" and alice.rating is None
    db.set_player_rating(alice.id, 1040.0)
    again = db.player("Alice")
    assert again.id == alice.id and again.rating == 1040.0
    assert db.player("Bob").id != alice.id
    with pytest.raises(ValueError):
        db.player("   ")


def test_game_lifecycle(db: Database) -> None:
    player = db.player("Alice")
    game_id = db.start_game(player.id, "test-case")
    db.log_turn(game_id, turn("Where were you?"))
    db.log_turn(game_id, turn("And then?"))
    db.finish_game(game_id, verdict("solved"), clues_found=3)
    db.rate(game_id, Rating(stars=4, comment="Great"))
    db.rate(game_id, Rating(stars=5))

    record = db.game(game_id)
    assert record.outcome == "solved" and record.accused_id == "anna"
    assert record.questions == 2 and record.clues_found == 3
    assert record.stars == 5 and record.ended_at is not None
    assert [t.player_message for t in db.transcript(game_id)] == ["Where were you?", "And then?"]
    assert [g.id for g in db.history(player.id)] == [game_id]

    with pytest.raises(ValueError, match="already finished"):
        db.finish_game(game_id, verdict("solved"), clues_found=3)
    with pytest.raises(KeyError):
        db.game(999)


def test_rating_bounds() -> None:
    with pytest.raises(ValidationError):
        Rating(stars=6)


def test_scenario_stats_and_ratings(db: Database) -> None:
    alice, bob = db.player("Alice"), db.player("Bob")
    solved = db.start_game(alice.id, "test-case")
    db.log_turn(solved, turn("Q1"))
    db.finish_game(solved, verdict("solved"), clues_found=3)
    db.rate(solved, Rating(stars=4))
    failed = db.start_game(bob.id, "test-case")
    db.log_turn(failed, turn("Q1"))
    db.log_turn(failed, turn("Q2"))
    db.log_turn(failed, turn("Q3"))
    db.finish_game(failed, verdict("wrong_suspect", accused="ben"), clues_found=1)
    db.start_game(bob.id, "test-case")  # unfinished: ignored

    stats = db.scenario_stats("test-case")
    assert stats.plays == 2
    assert stats.solve_rate == 0.5
    assert stats.mean_stars == 4.0
    assert stats.mean_questions == 2.0
    empty = db.scenario_stats("other")
    assert empty.plays == 0 and empty.solve_rate is None

    assert db.scenario_rating("test-case") is None
    db.set_scenario_rating("test-case", 1100.0)
    db.set_scenario_rating("test-case", 1120.0)
    assert db.scenario_rating("test-case") == 1120.0


def test_data_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "alibi.db"
    player = Database(path).player("Alice")
    assert Database(path).player("Alice").id == player.id


def test_leaderboard_keeps_each_players_best_score(db: Database) -> None:
    alice, bob = db.player("Alice"), db.player("Bob")
    for player, score in ((alice, 900), (alice, 1200), (bob, 1100), (bob, None)):
        game = db.start_game(player.id, "case")
        db.finish_game(game, verdict("solved"), clues_found=3, score=score, hints=1)
    other = db.start_game(bob.id, "other")
    db.finish_game(other, verdict("solved"), clues_found=3, score=5000)
    rows = db.leaderboard("case")
    assert [(r.player, r.score) for r in rows] == [("Alice", 1200), ("Bob", 1100)]
    assert db.history(alice.id)[0].hints == 1 and db.history(alice.id)[0].score == 900
    assert db.leaderboard("nobody") == []


def test_older_database_files_gain_the_new_columns(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as old:
        old.execute(
            "CREATE TABLE games (id INTEGER PRIMARY KEY, player_id INTEGER NOT NULL, "
            "scenario_id TEXT NOT NULL, started_at TEXT NOT NULL, ended_at TEXT, outcome TEXT, "
            "accused_id TEXT, questions INTEGER NOT NULL DEFAULT 0, "
            "clues_found INTEGER NOT NULL DEFAULT 0)"
        )
    db = Database(path)
    game = db.start_game(db.player("Alice").id, "case")
    db.finish_game(game, verdict("solved"), clues_found=2, score=700, hints=2)
    assert db.game(game).score == 700 and db.game(game).hints == 2

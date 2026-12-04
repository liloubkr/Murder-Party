"""SQLite storage of players, games, turns and post-game ratings.

One `Database` per process; every method opens a short transaction, so Streamlit reruns
and the Discord bot can share the file. Skill ratings (player and scenario) are stored here
but computed by `alibi.recsys`.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from alibi.engine.api import TurnResult, Verdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    rating REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(id),
    scenario_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    outcome TEXT,
    accused_id TEXT,
    questions INTEGER NOT NULL DEFAULT 0,
    clues_found INTEGER NOT NULL DEFAULT 0,
    hints INTEGER NOT NULL DEFAULT 0,
    score INTEGER
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    game_id INTEGER NOT NULL REFERENCES games(id),
    suspect_id TEXT NOT NULL,
    player_message TEXT NOT NULL,
    reply TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ratings (
    game_id INTEGER PRIMARY KEY REFERENCES games(id),
    stars INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
    comment TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS scenario_ratings (
    scenario_id TEXT PRIMARY KEY,
    rating REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS games_by_player ON games(player_id);
CREATE INDEX IF NOT EXISTS messages_by_game ON messages(game_id);
"""
# Columns added after the first release: (name, definition) appended to older files.
GAME_COLUMNS = (("hints", "INTEGER NOT NULL DEFAULT 0"), ("score", "INTEGER"))


class Player(BaseModel):
    """A player profile."""

    id: int
    name: str
    rating: float | None


class GameRecord(BaseModel):
    """One game as stored, with its rating if the player gave one."""

    id: int
    player_id: int
    scenario_id: str
    started_at: str
    ended_at: str | None
    outcome: str | None
    accused_id: str | None
    questions: int
    clues_found: int
    hints: int
    score: int | None
    stars: int | None


class ScenarioStats(BaseModel):
    """Aggregate figures of one scenario over every finished game."""

    scenario_id: str
    plays: int
    solve_rate: float | None
    mean_stars: float | None
    mean_questions: float | None


class LeaderboardRow(BaseModel):
    """A player's best score on one scenario."""

    player: str
    score: int
    outcome: str
    questions: int


class Rating(BaseModel):
    """A post-game rating."""

    stars: int = Field(ge=1, le=5)
    comment: str = ""


class Database:
    """Repository over one SQLite file."""

    def __init__(self, path: Path) -> None:
        """Open (and create if needed) the database at `path`; `:memory:` is not supported."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with self._connect() as db:
            db.executescript(SCHEMA)
            existing = {row["name"] for row in db.execute("PRAGMA table_info(games)")}
            for name, definition in GAME_COLUMNS:
                if name not in existing:
                    db.execute(f"ALTER TABLE games ADD COLUMN {name} {definition}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def player(self, name: str) -> Player:
        """Return the player with this name, creating the profile on first use.

        Raises:
            ValueError: If the name is empty.
        """
        name = name.strip()
        if not name:
            raise ValueError("player name must not be empty")
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO players (name, created_at) VALUES (?, ?)", (name, _now())
            )
            row = db.execute("SELECT * FROM players WHERE name = ?", (name,)).fetchone()
        return Player(id=row["id"], name=row["name"], rating=row["rating"])

    def set_player_rating(self, player_id: int, rating: float) -> None:
        """Store the player's skill rating."""
        with self._connect() as db:
            db.execute("UPDATE players SET rating = ? WHERE id = ?", (rating, player_id))

    def scenario_rating(self, scenario_id: str) -> float | None:
        """Return the scenario's stored difficulty rating, None if it never was rated."""
        with self._connect() as db:
            row = db.execute(
                "SELECT rating FROM scenario_ratings WHERE scenario_id = ?", (scenario_id,)
            ).fetchone()
        return row["rating"] if row else None

    def set_scenario_rating(self, scenario_id: str, rating: float) -> None:
        """Store the scenario's difficulty rating."""
        with self._connect() as db:
            db.execute(
                "INSERT INTO scenario_ratings (scenario_id, rating) VALUES (?, ?) "
                "ON CONFLICT(scenario_id) DO UPDATE SET rating = excluded.rating",
                (scenario_id, rating),
            )

    def start_game(self, player_id: int, scenario_id: str) -> int:
        """Record a new game and return its id."""
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO games (player_id, scenario_id, started_at) VALUES (?, ?, ?)",
                (player_id, scenario_id, _now()),
            )
        return int(cursor.lastrowid or 0)

    def log_turn(self, game_id: int, turn: TurnResult) -> None:
        """Append one exchange to the game's transcript."""
        with self._connect() as db:
            db.execute(
                "INSERT INTO messages (game_id, suspect_id, player_message, reply, source, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (game_id, turn.suspect_id, turn.player_message, turn.reply, turn.source, _now()),
            )
            db.execute("UPDATE games SET questions = questions + 1 WHERE id = ?", (game_id,))

    def finish_game(
        self,
        game_id: int,
        verdict: Verdict,
        clues_found: int,
        score: int | None = None,
        hints: int = 0,
    ) -> None:
        """Record the engine's verdict, and the score when the front-end computes one.

        Raises:
            ValueError: If the game does not exist or is already finished.
        """
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE games SET ended_at = ?, outcome = ?, accused_id = ?, clues_found = ?, "
                "score = ?, hints = ? WHERE id = ? AND ended_at IS NULL",
                (_now(), verdict.outcome, verdict.accused_id, clues_found, score, hints, game_id),
            )
        if cursor.rowcount != 1:
            raise ValueError(f"game {game_id} does not exist or is already finished")

    def rate(self, game_id: int, rating: Rating) -> None:
        """Store (or replace) the player's rating of a game."""
        with self._connect() as db:
            db.execute(
                "INSERT INTO ratings (game_id, stars, comment) VALUES (?, ?, ?) "
                "ON CONFLICT(game_id) DO UPDATE SET stars = excluded.stars, "
                "comment = excluded.comment",
                (game_id, rating.stars, rating.comment),
            )

    def game(self, game_id: int) -> GameRecord:
        """Return one game.

        Raises:
            KeyError: If the game does not exist.
        """
        with self._connect() as db:
            row = db.execute(_GAMES_QUERY + " WHERE g.id = ?", (game_id,)).fetchone()
        if row is None:
            raise KeyError(game_id)
        return GameRecord(**dict(row))

    def history(self, player_id: int) -> list[GameRecord]:
        """Return the player's games, oldest first."""
        with self._connect() as db:
            rows = db.execute(
                _GAMES_QUERY + " WHERE g.player_id = ? ORDER BY g.id", (player_id,)
            ).fetchall()
        return [GameRecord(**dict(row)) for row in rows]

    def transcript(self, game_id: int) -> list[TurnResult]:
        """Return the stored exchanges of a game, in order."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT suspect_id, player_message, reply, source FROM messages "
                "WHERE game_id = ? ORDER BY id",
                (game_id,),
            ).fetchall()
        return [TurnResult(**dict(row)) for row in rows]

    def scenario_stats(self, scenario_id: str) -> ScenarioStats:
        """Aggregate the finished games of a scenario, over every player."""
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) AS plays, AVG(g.outcome = 'solved') AS solve_rate, "
                "AVG(r.stars) AS mean_stars, AVG(g.questions) AS mean_questions "
                "FROM games g LEFT JOIN ratings r ON r.game_id = g.id "
                "WHERE g.scenario_id = ? AND g.ended_at IS NOT NULL",
                (scenario_id,),
            ).fetchone()
        return ScenarioStats(scenario_id=scenario_id, **dict(row))

    def leaderboard(self, scenario_id: str, limit: int = 5) -> list[LeaderboardRow]:
        """Best score of each player on a scenario, highest first."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT p.name AS player, g.score, g.outcome, g.questions FROM games g "
                "JOIN players p ON p.id = g.player_id "
                "WHERE g.scenario_id = ? AND g.score IS NOT NULL AND g.score = ("
                "  SELECT MAX(g2.score) FROM games g2 "
                "  WHERE g2.player_id = g.player_id AND g2.scenario_id = g.scenario_id) "
                "GROUP BY p.id ORDER BY g.score DESC, g.questions ASC LIMIT ?",
                (scenario_id, limit),
            ).fetchall()
        return [LeaderboardRow(**dict(row)) for row in rows]


_GAMES_QUERY = (
    "SELECT g.id, g.player_id, g.scenario_id, g.started_at, g.ended_at, g.outcome, "
    "g.accused_id, g.questions, g.clues_found, g.hints, g.score, r.stars "
    "FROM games g LEFT JOIN ratings r ON r.game_id = g.id"
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

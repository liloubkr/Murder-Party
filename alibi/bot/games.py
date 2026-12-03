"""Game desk of the Discord bot: one game per Discord user, replies as Markdown text.

The desk knows nothing about Discord: it takes user ids and plain arguments and returns
the message to post, so that it can be tested without a Discord connection. Suspects,
clues and cases can be named by id or by any unambiguous part of their name.
"""

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from alibi.engine.api import Accusation
from alibi.engine.game import GameEngine
from alibi.recsys.elo import PLAYER_START
from alibi.recsys.service import recommend_for, record_result
from alibi.scenarios.schema import Scenario
from alibi.storage.db import Database, Player, Rating
from alibi.ui.view import OUTCOME_HEADLINES, difficulty_label, notebook_sections

DISCORD_LIMIT = 2000

GameFactory = Callable[[Scenario], GameEngine]


@dataclass
class _Active:
    scenario: Scenario
    game: GameEngine
    game_id: int


class GameDesk:
    """Runs the games of every Discord user against one database."""

    def __init__(self, db: Database, library: Sequence[Scenario], start: GameFactory) -> None:
        """Create the desk.

        Args:
            db: Shared game database (the same as the Streamlit app's, if wanted).
            library: Playable scenarios.
            start: Builds a new game of a scenario (`create_game` with cached models).
        """
        self._db = db
        self._library = list(library)
        self._start = start
        self._active: dict[int, _Active] = {}
        self._finished: dict[int, int] = {}
        self._locks: dict[int, threading.Lock] = {}
        self._guard = threading.Lock()

    def lock(self, user_id: int) -> threading.Lock:
        """Per-user lock: one engine call at a time per player, players in parallel."""
        with self._guard:
            return self._locks.setdefault(user_id, threading.Lock())

    def cases(self, user_id: int) -> str:
        """The library, recommended case first, with the player's record."""
        player = self._player(user_id)
        lines = [f"**Cases** (your rating: {player.rating or PLAYER_START:.0f})"]
        for rank, rec in enumerate(recommend_for(self._db, player, self._library)):
            scenario = self._scenario(rec.scenario_id)
            flag = " (recommended)" if rank == 0 else ""
            played = "played" if rec.played else "new"
            lines.append(
                f"- `{scenario.id}` **{scenario.title}**{flag}: "
                f"{difficulty_label(scenario.difficulty_prior)}, about "
                f"{scenario.estimated_minutes} min, {', '.join(scenario.themes)}, {played}"
            )
            if rank == 0:
                lines.append(f"  {' '.join(rec.reasons)}")
        lines.append("Start one with `/play`.")
        return _fit("\n".join(lines))

    def play(self, user_id: int, case: str) -> str:
        """Start a game (abandoning any running one) and return the briefing."""
        scenario_id = _match(case, {s.id: s.title for s in self._library})
        if scenario_id is None:
            return f"No case matches `{case}`. See `/cases`."
        scenario = self._scenario(scenario_id)
        game = self._start(scenario)
        game_id = self._db.start_game(self._player(user_id).id, scenario.id)
        self._active[user_id] = _Active(scenario, game, game_id)
        brief = game.briefing()
        lines = [
            f"**{brief.title}**",
            f"Victim: {brief.case.victim}. Place: {brief.case.location}. Time: {brief.case.time}.",
            *(f"- {fact}" for fact in brief.public_facts),
            "**Suspects:** " + ", ".join(f"{s.name} ({s.role})" for s in brief.suspects),
            "**Evidence:** " + "; ".join(f"{c.name}: {c.description}" for c in brief.initial_clues),
            "Question a suspect with `/ask`, read your `/notebook`, then `/accuse`.",
        ]
        return _fit("\n".join(lines))

    def ask(self, user_id: int, suspect: str, question: str, clue: str | None = None) -> str:
        """Ask a suspect a question, optionally showing a clue."""
        active = self._active.get(user_id)
        if active is None:
            return "You are not on a case. Start one with `/play`."
        suspects = {s.id: s.name for s in active.scenario.suspects}
        suspect_id = _match(suspect, suspects)
        if suspect_id is None:
            return f"No suspect matches `{suspect}`: {', '.join(suspects.values())}."
        shown = None
        if clue:
            shown = _match(clue, self._held(active))
            if shown is None:
                return f"You hold no clue matching `{clue}`. See `/notebook`."
        try:
            result = active.game.ask(suspect_id, question, evidence=shown)
        except ValueError as error:
            return str(error)
        self._db.log_turn(active.game_id, result)
        lines = [f"**{suspects[suspect_id]}:** {result.reply}"]
        lines += [f"*New clue: {c.name}.*" for c in result.new_clues]
        if any(e.kind == "contradiction" for e in result.new_entries):
            lines.append("*Contradiction noted in your notebook.*")
        return _fit("\n".join(lines))

    def notebook(self, user_id: int) -> str:
        """Clues, contradictions and key statements of the running game."""
        active = self._active.get(user_id)
        if active is None:
            return "You are not on a case. Start one with `/play`."
        sections = notebook_sections(active.game.notebook())
        lines = ["**Notebook**"]
        lines += [f"- Contradiction: {e.text}" for e in sections["contradiction"]]
        for entry in sections["clue"]:
            clue = active.scenario.clue(entry.clue_id or "")
            lines.append(f"- `{clue.id}` **{clue.name}**: {clue.description}")
        lines += [f"- {e.text}" for e in sections["statement"]]
        return _fit("\n".join(lines))

    def accuse(self, user_id: int, suspect: str, clues: str) -> str:
        """Accuse a suspect citing comma-separated clues; end the game with the verdict."""
        active = self._active.get(user_id)
        if active is None:
            return "You are not on a case. Start one with `/play`."
        suspect_id = _match(suspect, {s.id: s.name for s in active.scenario.suspects})
        if suspect_id is None:
            return f"No suspect matches `{suspect}`."
        held = self._held(active)
        evidence = [_match(part, held) for part in clues.split(",") if part.strip()]
        if None in evidence:
            return "Cite only clues from your notebook, separated by commas."
        cited = [e for e in evidence if e is not None]
        verdict = active.game.accuse(Accusation(suspect_id=suspect_id, evidence=cited))
        self._db.finish_game(active.game_id, verdict, len(held))
        player = self._player(user_id)
        before = player.rating or PLAYER_START
        after, _ = record_result(self._db, player, active.scenario, verdict.outcome)
        del self._active[user_id]
        self._finished[user_id] = active.game_id
        lines = [f"**{OUTCOME_HEADLINES[verdict.outcome]}**"]
        if verdict.confession:
            lines.append(f"> {verdict.confession}")
        lines += [
            f"The truth: {verdict.truth_summary}",
            f"Your rating: {after:.0f} ({after - before:+.0f}). Rate the case with `/rate`.",
        ]
        return _fit("\n".join(lines))

    def rate(self, user_id: int, stars: int, comment: str = "") -> str:
        """Rate the last finished game from 1 to 5 stars."""
        game_id = self._finished.get(user_id)
        if game_id is None:
            return "Finish a case before rating it."
        if not 1 <= stars <= 5:
            return "Give 1 to 5 stars."
        self._db.rate(game_id, Rating(stars=stars, comment=comment))
        return "Thank you for rating the case. See `/cases` for your next one."

    def quit(self, user_id: int) -> str:
        """Abandon the running game (it stays unfinished in the database)."""
        if self._active.pop(user_id, None) is None:
            return "You are not on a case."
        return "Case abandoned. See `/cases` for another one."

    def choices(self, user_id: int, kind: str) -> dict[str, str]:
        """Id -> name of the cases, or of the suspects or held clues of the running game."""
        if kind == "case":
            return {s.id: s.title for s in self._library}
        active = self._active.get(user_id)
        if active is None:
            return {}
        if kind == "suspect":
            return {s.id: s.name for s in active.scenario.suspects}
        return self._held(active)

    def _player(self, user_id: int) -> Player:
        return self._db.player(f"discord-{user_id}")

    def _scenario(self, scenario_id: str) -> Scenario:
        return next(s for s in self._library if s.id == scenario_id)

    def _held(self, active: _Active) -> dict[str, str]:
        return {cid: active.scenario.clue(cid).name for cid in active.game.notebook().clue_ids}


def _match(query: str, options: dict[str, str]) -> str | None:
    """Id whose id equals `query` or whose name contains it, if exactly one does."""
    query = query.strip().lower()
    if not query:
        return None
    if query in options:
        return query
    hits = [key for key, name in options.items() if query in name.lower()]
    return hits[0] if len(hits) == 1 else None


def _fit(text: str) -> str:
    return text if len(text) <= DISCORD_LIMIT else text[: DISCORD_LIMIT - 3] + "..."

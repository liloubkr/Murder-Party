"""Stub `GameSession` for building front-ends before the real engine is ready.

Behaviour is deterministic and uses no LLM: every second question to a suspect reveals the
next undiscovered clue that one of its canonical answers reveals. Shown evidence is only
acknowledged; lies never break. The verdict uses the same confession gate as the real engine.
"""

from collections import defaultdict

from alibi.engine.api import (
    Accusation,
    CaseBriefing,
    ClueCard,
    GameOverError,
    GamePhase,
    TurnResult,
    Verdict,
)
from alibi.engine.confession import judge_accusation
from alibi.engine.state import Notebook, NotebookEntry
from alibi.engine.temper import CALM, Temper
from alibi.scenarios.schema import Scenario


class FakeGameSession:
    """In-memory game session with scripted suspect behaviour."""

    def __init__(self, scenario: Scenario) -> None:
        """Start a game of `scenario` with the initial clues already in the notebook."""
        self._scenario = scenario
        self._phase: GamePhase = "interrogation"
        self._notebook = Notebook()
        self._turns: dict[str, list[TurnResult]] = defaultdict(list)
        for clue in scenario.clues:
            if clue.initial:
                self._notebook.add_clue(clue.id, clue.name)

    @property
    def phase(self) -> GamePhase:
        """Current phase of the game."""
        return self._phase

    def briefing(self) -> CaseBriefing:
        """Return the public case summary."""
        return CaseBriefing.from_scenario(self._scenario)

    def ask(
        self,
        suspect_id: str,
        message: str,
        evidence: str | None = None,
        testimony: str | None = None,
    ) -> TurnResult:
        """Return a scripted reply, revealing a clue on every second question.

        `testimony` is echoed in the result unchecked: the stub keeps no statements.
        """
        self._ensure_running()
        suspect = self._scenario.suspect(suspect_id)
        if evidence is not None and not self._notebook.has_clue(self._scenario.clue(evidence).id):
            raise ValueError(f"evidence not discovered yet: {evidence}")
        turn_number = len(self._turns[suspect_id]) + 1
        new_clues: list[ClueCard] = []
        new_entries: list[NotebookEntry] = []
        reply = f'{suspect.name} looks at you. "I have told you all I know, Inspector."'
        if evidence is not None:
            shown = self._scenario.clue(evidence).name
            reply = f'{suspect.name} glances at the {shown}. "That means nothing to me."'
        if turn_number % 2 == 0:
            revealed = self._reveal_next_clue(suspect_id)
            if revealed is not None:
                new_clues.append(revealed)
                new_entries.append(self._notebook.entries[-1])
                reply = f'{suspect.name} hesitates. "Fine. You should see this: {revealed.name}."'
        result = TurnResult(
            suspect_id=suspect_id,
            player_message=message,
            reply=reply,
            source="fallback",
            confronted=testimony,
            new_clues=new_clues,
            new_entries=new_entries,
        )
        self._turns[suspect_id].append(result)
        return result

    def transcript(self, suspect_id: str) -> list[TurnResult]:
        """Return past turns with this suspect, oldest first."""
        self._scenario.suspect(suspect_id)
        return list(self._turns[suspect_id])

    def notebook(self) -> Notebook:
        """Return a copy of the notebook."""
        return self._notebook.model_copy(deep=True)

    def temper(self, suspect_id: str) -> Temper:
        """Stub suspects never lose their temper."""
        self._scenario.suspect(suspect_id)
        return CALM

    def accuse(self, accusation: Accusation) -> Verdict:
        """End the game; solved only with the right suspect and all required clues."""
        self._ensure_running()
        verdict = judge_accusation(self._scenario, accusation)
        self._phase = "finished"
        return verdict

    def _ensure_running(self) -> None:
        if self._phase == "finished":
            raise GameOverError("the game is over")

    def _reveal_next_clue(self, suspect_id: str) -> ClueCard | None:
        suspect = self._scenario.suspect(suspect_id)
        for answer in suspect.canonical_answers:
            for clue_id in answer.reveals:
                if not self._notebook.has_clue(clue_id):
                    clue = self._scenario.clue(clue_id)
                    self._notebook.add_clue(clue.id, clue.name, suspect_id=suspect_id)
                    return ClueCard.from_clue(clue)
        return None

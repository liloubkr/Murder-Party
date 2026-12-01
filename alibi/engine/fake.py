"""Stub `GameSession` for building front-ends before the real engine is ready.

Behaviour is deterministic and uses no LLM: every second question to a suspect reveals the
next undiscovered clue that one of its canonical answers reveals. The verdict uses the
scenario's confession rule directly.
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
from alibi.engine.state import Notebook, NotebookEntry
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

    def ask(self, suspect_id: str, message: str) -> TurnResult:
        """Return a scripted reply, revealing a clue on every second question."""
        self._ensure_running()
        suspect = self._scenario.suspect(suspect_id)
        turn_number = len(self._turns[suspect_id]) + 1
        new_clues: list[ClueCard] = []
        new_entries: list[NotebookEntry] = []
        reply = f'{suspect.name} looks at you. "I have told you all I know, Inspector."'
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

    def accuse(self, accusation: Accusation) -> Verdict:
        """End the game; solved only with the right suspect and all required clues."""
        self._ensure_running()
        self._scenario.suspect(accusation.suspect_id)
        self._phase = "finished"
        truth = self._scenario.truth
        rule = self._scenario.confession
        if accusation.suspect_id != truth.culprit:
            outcome = "wrong_suspect"
        elif set(rule.culprit_requires) <= set(accusation.evidence):
            outcome = "solved"
        else:
            outcome = "insufficient_evidence"
        return Verdict(
            outcome=outcome,
            accused_id=accusation.suspect_id,
            culprit_id=truth.culprit,
            confession=rule.confession_text if outcome == "solved" else None,
            truth_summary=f"{truth.culprit}: {truth.method}. Motive: {truth.motive}.",
        )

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

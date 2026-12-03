"""Game state: the player-facing notebook and everything the engine tracks during a game."""

from typing import Literal

from pydantic import BaseModel, Field

from alibi.agents.suspect import Exchange, SuspectState
from alibi.engine.statements import StatementLedger

EntryKind = Literal["clue", "statement", "contradiction"]
GamePhase = Literal["interrogation", "finished"]


class NotebookEntry(BaseModel):
    """One line of the notebook.

    `clue` entries record a discovered clue, `statement` entries a notable claim by a
    suspect, and `contradiction` entries a lie broken by evidence (a planned contradiction).
    """

    kind: EntryKind
    text: str
    suspect_id: str | None = None
    clue_id: str | None = None


class Notebook(BaseModel):
    """Clues discovered so far and the notable entries, in discovery order."""

    clue_ids: list[str] = Field(default_factory=list)
    entries: list[NotebookEntry] = Field(default_factory=list)

    def has_clue(self, clue_id: str) -> bool:
        """Return True if the clue has already been discovered."""
        return clue_id in self.clue_ids

    def add_clue(self, clue_id: str, text: str, suspect_id: str | None = None) -> bool:
        """Record a newly discovered clue.

        Returns:
            True if the clue was new, False if it was already in the notebook.
        """
        if self.has_clue(clue_id):
            return False
        self.clue_ids.append(clue_id)
        self.entries.append(
            NotebookEntry(kind="clue", text=text, suspect_id=suspect_id, clue_id=clue_id)
        )
        return True

    def add_entry(self, entry: NotebookEntry) -> None:
        """Append a statement or contradiction entry."""
        self.entries.append(entry)


class GameState(BaseModel):
    """Serializable state of one game.

    Attributes:
        turn: Number of player messages processed so far, all suspects together.
        histories: Accepted exchanges per suspect, fed back as the agent's memory.
        suspect_states: Lies broken and secrets revealed per suspect.
    """

    scenario_id: str
    phase: GamePhase = "interrogation"
    turn: int = 0
    notebook: Notebook = Field(default_factory=Notebook)
    ledger: StatementLedger = Field(default_factory=StatementLedger)
    histories: dict[str, list[Exchange]] = Field(default_factory=dict)
    suspect_states: dict[str, SuspectState] = Field(default_factory=dict)

"""Player-facing investigation notebook."""

from typing import Literal

from pydantic import BaseModel, Field

EntryKind = Literal["clue", "statement", "contradiction"]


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

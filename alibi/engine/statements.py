"""Statement ledger: every factual claim each suspect has made during the game.

Accepted claims are re-injected into the suspect's prompt on every turn with the instruction
never to contradict them, so whatever a suspect improvises becomes true for the rest of the
game.
"""

import re

from pydantic import BaseModel, Field

_SPACES = re.compile(r"\s+")


def _normalise(claim: str) -> str:
    return _SPACES.sub(" ", claim.strip().lower()).rstrip(".")


class Statement(BaseModel):
    """One claim, with the turn at which it was first made."""

    text: str
    turn: int


class StatementLedger(BaseModel):
    """Claims per suspect, in the order they were made, without duplicates."""

    by_suspect: dict[str, list[Statement]] = Field(default_factory=dict)

    def add(self, suspect_id: str, claims: list[str], turn: int) -> list[str]:
        """Record the claims of one reply.

        Duplicates (ignoring case, spacing and a final period) are skipped.

        Returns:
            The claims that were new.
        """
        statements = self.by_suspect.setdefault(suspect_id, [])
        known = {_normalise(s.text) for s in statements}
        added: list[str] = []
        for claim in claims:
            key = _normalise(claim)
            if key and key not in known:
                statements.append(Statement(text=claim.strip(), turn=turn))
                known.add(key)
                added.append(claim.strip())
        return added

    def claims_of(self, suspect_id: str) -> list[str]:
        """Return the claims of one suspect, oldest first."""
        return [s.text for s in self.by_suspect.get(suspect_id, [])]

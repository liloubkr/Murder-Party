"""Engine API consumed by every front-end (Streamlit, Discord, evaluation scripts).

Front-ends only use `GameSession` and the models below; they never read the scenario's
hidden truth or call the LLM themselves.
"""

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from alibi.engine.state import GamePhase, Notebook, NotebookEntry
from alibi.engine.temper import Temper
from alibi.scenarios.schema import CaseSummary, Clue, Scenario

ReplySource = Literal["llm", "canonical", "guard", "fallback", "silent"]
Outcome = Literal["solved", "insufficient_evidence", "wrong_suspect"]


class GameOverError(RuntimeError):
    """Raised when a front-end acts on a session that has already ended."""


class SuspectCard(BaseModel):
    """Public description of a suspect."""

    id: str
    name: str
    role: str


class ClueCard(BaseModel):
    """Public description of a clue."""

    id: str
    name: str
    description: str

    @classmethod
    def from_clue(cls, clue: Clue) -> "ClueCard":
        """Build the public card of a scenario clue."""
        return cls(id=clue.id, name=clue.name, description=clue.description)


class CaseBriefing(BaseModel):
    """Everything the intro screen shows: no hidden information."""

    scenario_id: str
    title: str
    case: CaseSummary
    public_facts: list[str]
    suspects: list[SuspectCard]
    initial_clues: list[ClueCard]

    @classmethod
    def from_scenario(cls, scenario: Scenario) -> "CaseBriefing":
        """Extract the public part of a scenario."""
        return cls(
            scenario_id=scenario.id,
            title=scenario.title,
            case=scenario.case,
            public_facts=list(scenario.public_facts),
            suspects=[SuspectCard(id=s.id, name=s.name, role=s.role) for s in scenario.suspects],
            initial_clues=[ClueCard.from_clue(c) for c in scenario.clues if c.initial],
        )


class TurnResult(BaseModel):
    """Outcome of one player message to one suspect.

    `shown` is the clue shown with the message, `confronted` the other suspect's statement
    the inspector quoted, `tell` a stage direction betraying that the reply tells a lie, and
    `slip` the fact an angry suspect let slip about someone else (also part of `reply`).
    """

    suspect_id: str
    player_message: str
    reply: str
    source: ReplySource
    shown: ClueCard | None = None
    confronted: str | None = None
    tell: str | None = None
    slip: str | None = None
    new_clues: list[ClueCard] = []
    new_entries: list[NotebookEntry] = []


class Accusation(BaseModel):
    """The player's final answer: who did it, and which clues prove it."""

    suspect_id: str
    evidence: list[str]


class Verdict(BaseModel):
    """Ending decided by the engine, with the truth revealed."""

    outcome: Outcome
    accused_id: str
    culprit_id: str
    confession: str | None
    truth_summary: str


@runtime_checkable
class GameSession(Protocol):
    """One game of one scenario, from briefing to verdict."""

    @property
    def phase(self) -> GamePhase:
        """Current phase: `interrogation` until `accuse` is called, then `finished`."""
        ...

    def briefing(self) -> CaseBriefing:
        """Return the public case summary."""
        ...

    def ask(
        self,
        suspect_id: str,
        message: str,
        evidence: str | None = None,
        testimony: str | None = None,
    ) -> TurnResult:
        """Send a player message to a suspect and return the reply.

        Args:
            suspect_id: Suspect being questioned.
            message: The player's message.
            evidence: Id of a discovered clue shown with the message. Showing the right
                clue can break a suspect's lie: the reply is then the admission and the
                notebook gets a `contradiction` entry.
            testimony: Another suspect's statement from the notebook, quoted to this one;
                the suspect reacts to it (no canonical answer is served).

        Raises:
            KeyError: If `suspect_id` or `evidence` is unknown.
            ValueError: If the message is empty or too long, or `evidence` is not discovered.
            GameOverError: If the game is finished.
        """
        ...

    def transcript(self, suspect_id: str) -> list[TurnResult]:
        """Return all past turns with this suspect, oldest first."""
        ...

    def notebook(self) -> Notebook:
        """Return a copy of the notebook."""
        ...

    def temper(self, suspect_id: str) -> Temper:
        """Return the suspect's current temper; a silent suspect only reacts to evidence."""
        ...

    def accuse(self, accusation: Accusation) -> Verdict:
        """End the game and return the verdict.

        Raises:
            KeyError: If the accused suspect is unknown.
            GameOverError: If the game is already finished.
        """
        ...

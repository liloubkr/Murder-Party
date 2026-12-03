"""The solved case file shown on the debrief: everything that happened, and what was missed.

This reads the scenario's hidden parts (truth, timeline, lies), so front-ends call it only
once the game is finished.
"""

from pydantic import BaseModel

from alibi.engine.state import Notebook
from alibi.scenarios.schema import Scenario


class Event(BaseModel):
    """One moment of the night."""

    time: str
    text: str


class LieReport(BaseModel):
    """A lie told by a suspect, the truth behind it and whether the player broke it."""

    suspect: str
    claim: str
    truth: str
    broken_by: list[str]
    caught: bool


class MissedClue(BaseModel):
    """A clue the player never found, and who could have given it."""

    name: str
    description: str
    holders: list[str]


class CaseFile(BaseModel):
    """Full explanation of a finished case."""

    culprit: str
    method: str
    motive: str
    required: list[str]
    timeline: list[Event]
    lies: list[LieReport]
    missed: list[MissedClue]


def case_file(scenario: Scenario, notebook: Notebook) -> CaseFile:
    """Explain the case: how it was done, the night hour by hour, the lies, the missed clues."""
    names = {s.id: s.name for s in scenario.suspects}
    caught = {(e.suspect_id, e.text) for e in notebook.entries if e.kind == "contradiction"}
    lies = [
        LieReport(
            suspect=suspect.name,
            claim=lie.claim,
            truth=lie.admission,
            broken_by=[scenario.clue(c).name for c in lie.breaks_on],
            caught=any(sid == suspect.id and lie.claim in text for sid, text in caught),
        )
        for suspect in scenario.suspects
        for lie in suspect.lies
    ]
    missed = [
        MissedClue(
            name=clue.name,
            description=clue.description,
            holders=[
                names[s.id]
                for s in scenario.suspects
                if any(clue.id in a.reveals for a in s.canonical_answers)
            ],
        )
        for clue in scenario.clues
        if not notebook.has_clue(clue.id)
    ]
    return CaseFile(
        culprit=names[scenario.truth.culprit],
        method=scenario.truth.method,
        motive=scenario.truth.motive,
        required=[scenario.clue(c).name for c in scenario.confession.culprit_requires],
        timeline=[Event(time=e.time, text=e.event) for e in scenario.timeline],
        lies=lies,
        missed=missed,
    )

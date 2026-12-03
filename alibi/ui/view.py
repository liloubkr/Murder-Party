"""Presentation logic of the Streamlit app, kept out of the script so that it can be tested.

Nothing here imports Streamlit: these functions turn engine, database and recommender
objects into what the screens display.
"""

from collections.abc import Sequence

from pydantic import BaseModel

from alibi.engine.api import Outcome
from alibi.engine.state import Notebook, NotebookEntry
from alibi.recsys.recommender import Recommendation
from alibi.scenarios.schema import Scenario
from alibi.storage.db import ScenarioStats

DIFFICULTIES = ("Easy", "Medium", "Hard")

OUTCOME_HEADLINES: dict[Outcome, str] = {
    "solved": "Case closed. The culprit confesses.",
    "insufficient_evidence": "Right suspect, but your evidence does not hold.",
    "wrong_suspect": "You accused the wrong person.",
}


class LibraryCard(BaseModel):
    """One scenario as shown in the library."""

    scenario_id: str
    title: str
    themes: list[str]
    difficulty: str
    minutes: int
    played: bool
    plays: int
    solve_rate: float | None
    recommended: bool
    reasons: list[str]


class GameSummary(BaseModel):
    """Figures shown on the debrief screen."""

    questions: int
    clues_found: int
    clues_total: int
    lies_broken: int
    suspects_questioned: int


def difficulty_label(prior: float) -> str:
    """Map a difficulty prior in [0, 1] to Easy, Medium or Hard."""
    if prior < 0.4:
        return DIFFICULTIES[0]
    return DIFFICULTIES[1] if prior < 0.7 else DIFFICULTIES[2]


def library_cards(
    scenarios: Sequence[Scenario],
    recommendations: Sequence[Recommendation],
    stats: dict[str, ScenarioStats],
) -> list[LibraryCard]:
    """Cards in recommendation order; the first one is flagged as recommended."""
    by_id = {s.id: s for s in scenarios}
    cards = []
    for rank, rec in enumerate(recommendations):
        scenario = by_id[rec.scenario_id]
        stat = stats.get(scenario.id)
        cards.append(
            LibraryCard(
                scenario_id=scenario.id,
                title=scenario.title,
                themes=list(scenario.themes),
                difficulty=difficulty_label(scenario.difficulty_prior),
                minutes=scenario.estimated_minutes,
                played=rec.played,
                plays=stat.plays if stat else 0,
                solve_rate=stat.solve_rate if stat else None,
                recommended=rank == 0,
                reasons=rec.reasons,
            )
        )
    return cards


def filter_cards(
    cards: Sequence[LibraryCard],
    themes: Sequence[str] = (),
    difficulties: Sequence[str] = (),
    hide_played: bool = False,
) -> list[LibraryCard]:
    """Keep the cards matching every active filter (an empty filter keeps everything)."""
    return [
        card
        for card in cards
        if (not themes or set(themes) & set(card.themes))
        and (not difficulties or card.difficulty in difficulties)
        and not (hide_played and card.played)
    ]


def notebook_sections(notebook: Notebook) -> dict[str, list[NotebookEntry]]:
    """Group notebook entries for display: contradictions first, then clues, then statements."""
    sections: dict[str, list[NotebookEntry]] = {
        "contradiction": [],
        "clue": [],
        "statement": [],
    }
    for entry in notebook.entries:
        sections[entry.kind].append(entry)
    return sections


def game_summary(
    notebook: Notebook, scenario: Scenario, questions_by_suspect: dict[str, int]
) -> GameSummary:
    """Debrief figures of a finished game."""
    return GameSummary(
        questions=sum(questions_by_suspect.values()),
        clues_found=len(notebook.clue_ids),
        clues_total=len(scenario.clues),
        lies_broken=sum(e.kind == "contradiction" for e in notebook.entries),
        suspects_questioned=sum(1 for n in questions_by_suspect.values() if n),
    )

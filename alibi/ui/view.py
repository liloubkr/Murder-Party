"""Presentation logic of the Streamlit app, kept out of the script so that it can be tested.

Nothing here imports Streamlit: these functions turn engine, database and recommender
objects into what the screens display.
"""

from collections.abc import Sequence

from pydantic import BaseModel

from alibi.engine.api import Outcome, TurnResult
from alibi.engine.state import Notebook, NotebookEntry
from alibi.recsys.recommender import Recommendation
from alibi.scenarios.schema import CaseSummary, Scenario
from alibi.storage.db import ScenarioStats

DIFFICULTIES = ("Easy", "Medium", "Hard")
NERVES = ("Calm", "Uneasy", "Nervous", "Cornered")
NERVES_FULL = 6
# Rating floors of each rank: one rank every 100 Elo points around the 1000 start.
RANK_STEP = 100
RANKS = (
    (0, "Rookie"),
    (950, "Constable"),
    (1050, "Detective"),
    (1150, "Inspector"),
    (1250, "Chief Inspector"),
)
# One starter per investigative intent, so that each can trigger a canonical answer.
STARTERS = {
    "whereabouts": "Where were you this evening?",
    "victim": "How well did you know {victim}?",
    "motive": "Did anyone have a reason to want {victim} dead?",
    "others": "Did you see anyone else this evening?",
    "object": "Did you notice anything unusual?",
}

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


class Nerves(BaseModel):
    """Nervousness gauge of a suspect: `level` in [0, 1] and its label."""

    level: float
    label: str


class GameSummary(BaseModel):
    """Figures shown on the debrief screen."""

    questions: int
    clues_found: int
    clues_total: int
    lies_broken: int
    suspects_questioned: int


class Rank(BaseModel):
    """Detective rank for a rating, with the progress towards the next one."""

    title: str
    next_title: str | None
    points_to_next: float | None
    progress: float


def detective_rank(rating: float) -> Rank:
    """Rank title from the player's Elo rating (start 1000 = Constable)."""
    index = max(i for i, (floor, _) in enumerate(RANKS) if rating >= floor or i == 0)
    floor, title = RANKS[index]
    if index + 1 == len(RANKS):
        return Rank(title=title, next_title=None, points_to_next=None, progress=1.0)
    ceiling, next_title = RANKS[index + 1]
    start = floor if index else ceiling - RANK_STEP
    progress = max(0.0, min(1.0, (rating - start) / (ceiling - start)))
    return Rank(
        title=title, next_title=next_title, points_to_next=ceiling - rating, progress=progress
    )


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


def nervousness(turns: Sequence[TurnResult]) -> Nerves:
    """How rattled a suspect looks, from what the player has done to them.

    A broken lie counts two points and each clue shown to the suspect one; the gauge is
    full at six. Only public events are used, so the gauge never hints at how many lies
    are left to find: an innocent shown evidence gets nervous too.
    """
    caught = sum(e.kind == "contradiction" for t in turns for e in t.new_entries)
    shown = sum(t.shown is not None for t in turns)
    points = min(2 * caught + shown, NERVES_FULL)
    label = NERVES[0] if points == 0 else NERVES[min(3, 1 + (points - 1) // 2)]
    return Nerves(level=points / NERVES_FULL, label=label)


def suggested_questions(case: CaseSummary, asked: Sequence[str], limit: int = 3) -> dict[str, str]:
    """Starter questions not yet asked to this suspect, keyed by a stable slug."""
    done = {question.strip().lower() for question in asked}
    questions = {
        slug: template.format(victim=case.victim, location=case.location)
        for slug, template in STARTERS.items()
    }
    remaining = {slug: q for slug, q in questions.items() if q.lower() not in done}
    return dict(list(remaining.items())[:limit])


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

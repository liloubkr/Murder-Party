"""Presentation logic of the Streamlit app, kept out of the script so that it can be tested.

Nothing here imports Streamlit: these functions turn engine, database and recommender
objects into what the screens display.
"""

from collections.abc import Sequence

from pydantic import BaseModel

from alibi.engine.api import Outcome
from alibi.engine.notability import own_name_words
from alibi.engine.state import Notebook, NotebookEntry
from alibi.nlu.text import content_words
from alibi.recsys.recommender import Recommendation
from alibi.scenarios.schema import CaseSummary, Scenario
from alibi.storage.db import ScenarioStats
from alibi.ui.faces import Expression

DIFFICULTIES = ("Easy", "Medium", "Hard")
MARKS = ("Suspicious", "Unsure", "Cleared")
SCORE_BASE: dict[Outcome, int] = {
    "solved": 1000,
    "insufficient_evidence": 400,
    "wrong_suspect": 100,
}
FREE_QUESTIONS = 15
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


class SuspectNotes(BaseModel):
    """Notebook entries of one suspect, for the notes tab."""

    suspect_id: str
    name: str
    role: str
    statements: list[str]
    contradictions: list[str]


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


def face_expression(
    temper_label: str, silent: bool, caught: bool = False, lying: bool = False
) -> Expression:
    """Expression of a suspect's portrait.

    What the latest reply gave away wins over the temper: caught in a lie, then telling one,
    then refusing to talk, angry, irritated or calm.
    """
    if caught:
        return "caught"
    if lying:
        return "lying"
    if silent:
        return "silent"
    return {"Angry": "angry", "Irritated": "irritated"}.get(temper_label, "calm")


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


def game_score(outcome: Outcome, summary: GameSummary, hints: int) -> int:
    """Points for one game: the verdict first, then good detective work, minus help.

    Solved 1000, right suspect without enough evidence 400, wrong suspect 100; +30 per
    clue found, +100 per lie broken; -10 per question beyond 15, -100 per hint. Never
    below zero.
    """
    score = (
        SCORE_BASE[outcome]
        + 30 * summary.clues_found
        + 100 * summary.lies_broken
        - 10 * max(0, summary.questions - FREE_QUESTIONS)
        - 100 * hints
    )
    return max(0, score)


def chip_label(name: str, mark: str | None) -> str:
    """Label of a suspect's portrait chip, with the player's verdict when there is one."""
    return f"{name} · {mark.lower()}" if mark in MARKS else name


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


def statements_by_suspect(notebook: Notebook, scenario: Scenario) -> list[SuspectNotes]:
    """What each suspect said and where they were caught lying, in scenario order.

    Statement entries are stored as "Name: claim"; the name is dropped since the group
    already shows it. Suspects with nothing noted are left out.
    """
    groups = []
    for suspect in scenario.suspects:
        mine = [e for e in notebook.entries if e.suspect_id == suspect.id]
        prefix = f"{suspect.name}: "
        statements = [e.text.removeprefix(prefix) for e in mine if e.kind == "statement"]
        caught = [e.text for e in mine if e.kind == "contradiction"]
        if statements or caught:
            groups.append(
                SuspectNotes(
                    suspect_id=suspect.id,
                    name=suspect.name,
                    role=suspect.role,
                    statements=statements,
                    contradictions=caught,
                )
            )
    return groups


def testimonies_about(
    notebook: Notebook, scenario: Scenario, suspect_id: str
) -> list[NotebookEntry]:
    """Statements of the other suspects that name `suspect_id`, to confront them with.

    Only these are worth quoting to a suspect; the rest of the notebook (what others said
    about themselves) would bury them.
    """
    suspect = scenario.suspect(suspect_id)
    names = own_name_words(scenario, suspect)
    return [
        entry
        for entry in notebook.entries
        if entry.kind == "statement"
        and entry.suspect_id not in (None, suspect_id)
        and content_words(entry.text.split(": ", 1)[-1]) & names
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

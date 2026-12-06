"""Repetition stability: do suspects keep the same facts when asked the same thing again?

Each question group holds paraphrases of one question. Every paraphrase is asked `repeats`
times, either in one continuous game per suspect (groups interleaved, as a player would) or
in a fresh game for every question (no memory, no ledger: the baseline). Two answers to the
same group are inconsistent when the NLI model sees a contradiction between them in either
direction.
"""

from collections import defaultdict
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from alibi.engine.game import GameEngine
from alibi.nlu.base import ContradictionDetector
from alibi.scenarios.schema import Scenario

QUESTIONS_PATH = Path("data/stability/questions.yaml")

EngineFactory = Callable[[Scenario], GameEngine]


class QuestionGroup(BaseModel):
    """Paraphrases of one question; `{victim}` is replaced by the scenario's victim."""

    id: str
    questions: list[str] = Field(min_length=2)


class StabilityAnswer(BaseModel):
    """One answer collected during a stability run."""

    scenario_id: str
    suspect_id: str
    group_id: str
    question: str
    reply: str
    source: str
    llm_calls: int


class StabilitySummary(BaseModel):
    """Aggregated stability of one run."""

    answers: int
    answer_pairs: int
    inconsistent_rate: float
    inconsistent_rate_by_group: dict[str, float]
    canonical_rate: float
    fallback_rate: float
    llm_calls: int


def load_groups(path: Path = QUESTIONS_PATH) -> list[QuestionGroup]:
    """Read the question groups."""
    return [QuestionGroup.model_validate(g) for g in yaml.safe_load(path.read_text("utf-8"))]


def run_stability(
    scenario: Scenario,
    groups: list[QuestionGroup],
    make_engine: EngineFactory,
    repeats: int,
    continuous: bool,
    suspect_ids: set[str] | None = None,
) -> list[StabilityAnswer]:
    """Ask every paraphrase `repeats` times to each suspect and collect the answers.

    `suspect_ids` restricts the run to some suspects (all when None), to fit a quota.
    """
    answers = []
    suspects = [s for s in scenario.suspects if suspect_ids is None or s.id in suspect_ids]
    for suspect in suspects:
        engine = make_engine(scenario)
        for _ in range(repeats):
            for index in range(max(len(g.questions) for g in groups)):
                for group in groups:
                    if index >= len(group.questions):
                        continue
                    if not continuous:
                        engine = make_engine(scenario)
                    calls_before = engine.stats["llm_calls"]
                    question = group.questions[index].replace("{victim}", scenario.case.victim)
                    result = engine.ask(suspect.id, question)
                    answers.append(
                        StabilityAnswer(
                            scenario_id=scenario.id,
                            suspect_id=suspect.id,
                            group_id=group.id,
                            question=question,
                            reply=result.reply,
                            source=result.source,
                            llm_calls=engine.stats["llm_calls"] - calls_before,
                        )
                    )
    return answers


def summarize(
    answers: list[StabilityAnswer], detector: ContradictionDetector, threshold: float
) -> StabilitySummary:
    """Share of answer pairs, within each suspect and group, that contradict each other."""
    buckets: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for a in answers:
        buckets[(a.scenario_id, a.suspect_id, a.group_id)].append(a.reply)
    by_group: dict[str, list[bool]] = defaultdict(list)
    for (_, _, group_id), replies in buckets.items():
        pairs = list(combinations(replies, 2))
        if not pairs:
            continue
        both_ways = [(a, b) for a, b in pairs] + [(b, a) for a, b in pairs]
        scores = detector.contradiction_scores(both_ways)
        half = len(pairs)
        for forward, backward in zip(scores[:half], scores[half:], strict=True):
            by_group[group_id].append(max(forward, backward) >= threshold)
    flags = [flag for group_flags in by_group.values() for flag in group_flags]
    total = len(answers)
    return StabilitySummary(
        answers=total,
        answer_pairs=len(flags),
        inconsistent_rate=_rate(sum(flags), len(flags)),
        inconsistent_rate_by_group={g: _rate(sum(v), len(v)) for g, v in sorted(by_group.items())},
        canonical_rate=_rate(sum(a.source == "canonical" for a in answers), total),
        fallback_rate=_rate(sum(a.source == "fallback" for a in answers), total),
        llm_calls=sum(a.llm_calls for a in answers),
    )


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0

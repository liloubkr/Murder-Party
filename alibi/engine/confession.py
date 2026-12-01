"""Confession gate: the engine, never the LLM, decides how the accusation ends."""

from alibi.engine.api import Accusation, Outcome, Verdict
from alibi.scenarios.schema import Scenario


def judge_accusation(scenario: Scenario, accusation: Accusation) -> Verdict:
    """Decide the outcome of an accusation.

    `solved` requires the right suspect and every clue of `confession.culprit_requires`
    among the cited evidence; extra clues are allowed. The right suspect with missing
    evidence gives `insufficient_evidence`, any other suspect `wrong_suspect`.

    Raises:
        KeyError: If the accused suspect is unknown.
    """
    accused = scenario.suspect(accusation.suspect_id)
    truth = scenario.truth
    rule = scenario.confession
    outcome: Outcome
    if accused.id != truth.culprit:
        outcome = "wrong_suspect"
    elif set(rule.culprit_requires) <= set(accusation.evidence):
        outcome = "solved"
    else:
        outcome = "insufficient_evidence"
    culprit = scenario.suspect(truth.culprit)
    return Verdict(
        outcome=outcome,
        accused_id=accused.id,
        culprit_id=culprit.id,
        confession=rule.confession_text if outcome == "solved" else None,
        truth_summary=f"{culprit.name} did it: {truth.method}. Motive: {truth.motive}.",
    )

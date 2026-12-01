import pytest

from alibi.engine.api import Accusation
from alibi.engine.confession import judge_accusation
from alibi.scenarios.schema import Scenario


def test_right_culprit_with_evidence_confesses(scenario: Scenario) -> None:
    verdict = judge_accusation(
        scenario,
        Accusation(suspect_id="anna", evidence=["clue_glass", "clue_receipt", "clue_body"]),
    )
    assert verdict.outcome == "solved"
    assert verdict.confession == scenario.confession.confession_text
    assert "Anna Test" in verdict.truth_summary


def test_right_culprit_without_evidence_refuses(scenario: Scenario) -> None:
    verdict = judge_accusation(scenario, Accusation(suspect_id="anna", evidence=["clue_receipt"]))
    assert verdict.outcome == "insufficient_evidence"
    assert verdict.confession is None


def test_wrong_suspect_fails(scenario: Scenario) -> None:
    verdict = judge_accusation(
        scenario, Accusation(suspect_id="ben", evidence=["clue_receipt", "clue_glass"])
    )
    assert verdict.outcome == "wrong_suspect"
    assert verdict.culprit_id == "anna"
    assert verdict.confession is None


def test_unknown_suspect_raises(scenario: Scenario) -> None:
    with pytest.raises(KeyError):
        judge_accusation(scenario, Accusation(suspect_id="nobody", evidence=[]))

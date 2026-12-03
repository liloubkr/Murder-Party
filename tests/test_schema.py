from typing import Any

import pytest
from pydantic import ValidationError

from alibi.nlu.labels import Intent
from alibi.scenarios.schema import Scenario


def test_fixture_parses(scenario: Scenario) -> None:
    assert scenario.truth.culprit == "anna"
    assert scenario.suspect("ben").canonical_answers[0].intent is Intent.OBJECT_EVIDENCE
    assert scenario.clue("clue_body").initial is True


def test_lookup_of_unknown_id_raises(scenario: Scenario) -> None:
    with pytest.raises(KeyError):
        scenario.suspect("nobody")
    with pytest.raises(KeyError):
        scenario.clue("clue_nothing")


def test_unknown_key_is_rejected(scenario_data: dict[str, Any]) -> None:
    scenario_data["suspects"][0]["persnoa"] = "typo"
    with pytest.raises(ValidationError, match="persnoa"):
        Scenario.model_validate(scenario_data)


def test_unknown_intent_is_rejected(scenario_data: dict[str, Any]) -> None:
    scenario_data["suspects"][0]["canonical_answers"][0]["intent"] = "astrology"
    with pytest.raises(ValidationError):
        Scenario.model_validate(scenario_data)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("difficulty_prior",), 1.5),
        (("estimated_minutes",), 0),
        (("truth", "culprit"), "Anna Test"),
        (("confession", "culprit_requires"), []),
    ],
)
def test_invalid_values_are_rejected(
    scenario_data: dict[str, Any], path: tuple[str, ...], value: object
) -> None:
    target = scenario_data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        Scenario.model_validate(scenario_data)


def test_scenario_is_immutable(scenario: Scenario) -> None:
    with pytest.raises(ValidationError):
        scenario.title = "Changed"  # type: ignore[misc]


def test_canonical_answer_must_reference_own_lie(scenario_data: dict[str, Any]) -> None:
    scenario_data["suspects"][0]["canonical_answers"][0]["lie"] = "not_a_lie"
    with pytest.raises(ValidationError, match="not_a_lie"):
        Scenario.model_validate(scenario_data)

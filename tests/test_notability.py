import pytest

from alibi.engine.notability import notable_claims
from alibi.scenarios.schema import Scenario


def _notable(scenario: Scenario, claims: list[str], held: set[str] | None = None) -> list[str]:
    return notable_claims(claims, scenario, scenario.suspect("anna"), held or {"clue_body"})


@pytest.mark.parametrize(
    "claim",
    [
        "I went upstairs at 21:40",
        "I left around nine o'clock",
        "Ben was in the kitchen",
        "My uncle Lord Test looked tired",
        "I never went near the body",
    ],
)
def test_time_people_and_found_clues_are_notable(scenario: Scenario, claim: str) -> None:
    assert _notable(scenario, [claim]) == [claim]


@pytest.mark.parametrize(
    "claim",
    [
        "I like the rain",
        "My dress was blue",
        "I never saw any receipt",
        "Lord Byron is dull",
        "I was upset all evening",
    ],
)
def test_other_claims_are_not_notable(scenario: Scenario, claim: str) -> None:
    assert _notable(scenario, [claim]) == []


def test_clue_becomes_notable_once_found(scenario: Scenario) -> None:
    claim = "I never saw any receipt"
    assert _notable(scenario, [claim], held={"clue_body", "clue_receipt"}) == [claim]

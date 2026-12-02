import pytest

from alibi.engine.notability import notable_claims
from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import Intent
from alibi.scenarios.schema import Scenario

OTHER = IntentPrediction(intent=Intent.OTHER, confidence=0.3)


def _notable(scenario: Scenario, claims: list[str], **kwargs: object) -> list[str]:
    return notable_claims(
        claims,
        scenario,
        scenario.suspect("anna"),
        kwargs.get("prediction", OTHER),
        kwargs.get("held", {"clue_body"}),
        0.5,
    )


def test_investigative_answer_keeps_every_claim(scenario: Scenario) -> None:
    prediction = IntentPrediction(intent=Intent.WHEREABOUTS, confidence=0.9)
    claims = ["I was outside", "I like the rain"]
    assert _notable(scenario, claims, prediction=prediction) == claims


def test_weak_investigative_prediction_is_filtered(scenario: Scenario) -> None:
    prediction = IntentPrediction(intent=Intent.WHEREABOUTS, confidence=0.4)
    assert _notable(scenario, ["I like the rain"], prediction=prediction) == []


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
    ["I like the rain", "My dress was blue", "I never saw any receipt", "Lord Byron is dull"],
)
def test_other_claims_are_not_notable(scenario: Scenario, claim: str) -> None:
    assert _notable(scenario, [claim]) == []


def test_clue_becomes_notable_once_found(scenario: Scenario) -> None:
    claim = "I never saw any receipt"
    assert _notable(scenario, [claim], held={"clue_body", "clue_receipt"}) == [claim]

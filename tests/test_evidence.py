from alibi.agents.suspect import SuspectState
from alibi.engine.evidence import apply_evidence
from alibi.scenarios.schema import Scenario


def test_matching_clue_breaks_lie_and_reveals_secret(scenario: Scenario) -> None:
    effect = apply_evidence(scenario.suspect("anna"), SuspectState(), "clue_receipt")
    assert [lie.about for lie in effect.broken_lies] == ["whereabouts_2140"]
    assert effect.revealed_secrets == ["Was in the library at 21:40"]
    assert effect.state.broken_lies == {"whereabouts_2140"}
    assert effect.state.revealed_secrets == {"Was in the library at 21:40"}


def test_unrelated_clue_changes_nothing(scenario: Scenario) -> None:
    effect = apply_evidence(scenario.suspect("anna"), SuspectState(), "clue_glass")
    assert effect.broken_lies == []
    assert effect.revealed_secrets == []
    assert effect.state == SuspectState()


def test_already_broken_lie_is_not_reported_again(scenario: Scenario) -> None:
    anna = scenario.suspect("anna")
    first = apply_evidence(anna, SuspectState(), "clue_receipt")
    second = apply_evidence(anna, first.state, "clue_receipt")
    assert second.broken_lies == []
    assert second.revealed_secrets == []
    assert second.state == first.state

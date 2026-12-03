import pytest

from alibi.engine.api import Accusation, CaseBriefing, GameOverError, GameSession
from alibi.engine.fake import FakeGameSession
from alibi.scenarios.schema import Scenario


def test_fake_session_satisfies_protocol(scenario: Scenario) -> None:
    assert isinstance(FakeGameSession(scenario), GameSession)


def test_briefing_exposes_no_hidden_information(scenario: Scenario) -> None:
    briefing = CaseBriefing.from_scenario(scenario)
    dumped = briefing.model_dump_json()
    assert [s.id for s in briefing.suspects] == ["anna", "ben"]
    assert [c.id for c in briefing.initial_clues] == ["clue_body"]
    for hidden in (scenario.truth.method, scenario.truth.motive, "I was in the garden"):
        assert hidden not in dumped


def test_initial_clues_start_in_notebook(scenario: Scenario) -> None:
    assert FakeGameSession(scenario).notebook().clue_ids == ["clue_body"]


def test_every_second_question_reveals_a_clue(scenario: Scenario) -> None:
    session = FakeGameSession(scenario)
    assert session.ask("ben", "Hello").new_clues == []
    second = session.ask("ben", "Any errands?")
    assert [c.id for c in second.new_clues] == ["clue_receipt"]
    assert second.new_entries[0].kind == "clue"
    assert session.notebook().has_clue("clue_receipt")
    assert len(session.transcript("ben")) == 2
    assert session.transcript("anna") == []


def test_notebook_is_a_copy(scenario: Scenario) -> None:
    session = FakeGameSession(scenario)
    session.notebook().clue_ids.append("tampered")
    assert "tampered" not in session.notebook().clue_ids


def test_unknown_suspect_raises(scenario: Scenario) -> None:
    with pytest.raises(KeyError):
        FakeGameSession(scenario).ask("nobody", "Hello")


@pytest.mark.parametrize(
    ("suspect_id", "evidence", "outcome"),
    [
        ("anna", ["clue_receipt", "clue_glass"], "solved"),
        ("anna", ["clue_receipt"], "insufficient_evidence"),
        ("ben", ["clue_receipt", "clue_glass"], "wrong_suspect"),
    ],
)
def test_verdicts(scenario: Scenario, suspect_id: str, evidence: list[str], outcome: str) -> None:
    session = FakeGameSession(scenario)
    verdict = session.accuse(Accusation(suspect_id=suspect_id, evidence=evidence))
    assert verdict.outcome == outcome
    assert (verdict.confession is not None) == (outcome == "solved")
    assert session.phase == "finished"


def test_actions_after_verdict_raise(scenario: Scenario) -> None:
    session = FakeGameSession(scenario)
    session.accuse(Accusation(suspect_id="ben", evidence=[]))
    with pytest.raises(GameOverError):
        session.ask("anna", "Hello")
    with pytest.raises(GameOverError):
        session.accuse(Accusation(suspect_id="anna", evidence=[]))


def test_fake_session_accepts_discovered_evidence_only(scenario: Scenario) -> None:
    session = FakeGameSession(scenario)
    assert "The body" in session.ask("anna", "Look.", evidence="clue_body").reply
    with pytest.raises(ValueError):
        session.ask("anna", "Look.", evidence="clue_glass")

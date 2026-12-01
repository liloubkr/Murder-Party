import json

import pytest

from alibi.engine.api import Accusation, GameOverError, GameSession
from alibi.engine.game import GameEngine
from alibi.engine.state import GameState
from alibi.llm.fake import FakeChatClient
from alibi.scenarios.schema import Scenario


def _llm(reply: str, *claims: str) -> str:
    return json.dumps({"reply": reply, "claims": list(claims)})


def test_engine_satisfies_protocol(scenario: Scenario) -> None:
    assert isinstance(GameEngine(scenario, FakeChatClient()), GameSession)


def test_initial_clues_in_notebook(scenario: Scenario) -> None:
    assert GameEngine(scenario, FakeChatClient()).notebook().clue_ids == ["clue_body"]


def test_free_question_goes_to_llm_and_fills_ledger(scenario: Scenario) -> None:
    client = FakeChatClient(script=[_llm("A dull evening.", "I drank tea at 21:00")])
    engine = GameEngine(scenario, client)
    result = engine.ask("anna", "Tell me about your evening.")
    assert result.source == "llm"
    assert result.reply == "A dull evening."
    assert [e.kind for e in result.new_entries] == ["statement"]
    assert engine.state.ledger.claims_of("anna") == ["I drank tea at 21:00"]
    assert len(client.calls) == 1


def test_ledger_is_reinjected_on_next_turn(scenario: Scenario) -> None:
    client = FakeChatClient(script=[_llm("Tea.", "I drank tea at 21:00"), _llm("Yes.")])
    engine = GameEngine(scenario, client)
    engine.ask("anna", "Tell me about your evening.")
    engine.ask("anna", "Anything else?")
    second_system_prompt = client.calls[1][0][0].content
    assert "- I drank tea at 21:00" in second_system_prompt
    assert [m.content for m in client.calls[1][0] if m.role == "user"] == [
        "Tell me about your evening.",
        "Anything else?",
    ]


def test_key_clue_question_gets_canonical_answer_without_llm(scenario: Scenario) -> None:
    client = FakeChatClient()
    engine = GameEngine(scenario, client)
    result = engine.ask("ben", "Did Anna send you on any errands, to the chemist maybe?")
    assert result.source == "canonical"
    assert result.reply == "Miss Anna sent me to the chemist. I kept the receipt."
    assert [c.id for c in result.new_clues] == ["clue_receipt"]
    assert [e.kind for e in result.new_entries] == ["clue", "statement"]
    assert engine.notebook().has_clue("clue_receipt")
    assert client.calls == []


def test_repeated_key_question_reveals_clue_once(scenario: Scenario) -> None:
    engine = GameEngine(scenario, FakeChatClient())
    engine.ask("ben", "Tell me about the receipt.")
    again = engine.ask("ben", "Tell me about the receipt.")
    assert again.source == "canonical"
    assert again.new_clues == []
    assert engine.notebook().clue_ids.count("clue_receipt") == 1


def test_unparseable_llm_output_gives_fallback(scenario: Scenario) -> None:
    engine = GameEngine(scenario, FakeChatClient(script=["garbage"]))
    result = engine.ask("anna", "Tell me about your evening.")
    assert result.source == "fallback"
    assert engine.state.ledger.claims_of("anna") == []


@pytest.mark.parametrize("message", ["", "   ", "x" * 1001])
def test_invalid_message_is_rejected(scenario: Scenario, message: str) -> None:
    with pytest.raises(ValueError):
        GameEngine(scenario, FakeChatClient()).ask("anna", message)


def test_transcript_per_suspect(scenario: Scenario) -> None:
    engine = GameEngine(scenario, FakeChatClient())
    engine.ask("ben", "Hello there.")
    assert len(engine.transcript("ben")) == 1
    assert engine.transcript("anna") == []
    with pytest.raises(KeyError):
        engine.transcript("nobody")


def test_full_game_is_solvable(scenario: Scenario) -> None:
    engine = GameEngine(scenario, FakeChatClient())
    engine.ask("ben", "Did you buy anything at the chemist?")
    engine.ask("ben", "Where were you after the toast?")
    assert set(engine.notebook().clue_ids) == {"clue_body", "clue_receipt", "clue_glass"}
    verdict = engine.accuse(Accusation(suspect_id="anna", evidence=["clue_receipt", "clue_glass"]))
    assert verdict.outcome == "solved"
    assert engine.phase == "finished"
    with pytest.raises(GameOverError):
        engine.ask("anna", "Hello?")


def test_citing_undiscovered_evidence_is_rejected(scenario: Scenario) -> None:
    engine = GameEngine(scenario, FakeChatClient())
    with pytest.raises(ValueError, match="clue_glass"):
        engine.accuse(Accusation(suspect_id="anna", evidence=["clue_glass"]))
    assert engine.phase == "interrogation"


def test_state_round_trips_through_json(scenario: Scenario) -> None:
    engine = GameEngine(scenario, FakeChatClient(script=[_llm("Tea.", "I drank tea")]))
    engine.ask("anna", "Tell me about your evening.")
    restored = GameState.model_validate_json(engine.state.model_dump_json())
    assert restored == engine.state

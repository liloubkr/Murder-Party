import json

import pytest

from alibi.agents.suspect import (
    FALLBACK_REPLY,
    Exchange,
    SuspectAgent,
    SuspectState,
    build_messages,
    build_system_prompt,
)
from alibi.engine.statements import StatementLedger
from alibi.llm.fake import FakeChatClient
from alibi.scenarios.schema import Scenario


def _prompt(scenario: Scenario, suspect_id: str, state: SuspectState | None = None) -> str:
    return build_system_prompt(
        scenario, scenario.suspect(suspect_id), state or SuspectState(), [], []
    )


def _sheet_texts(scenario: Scenario, suspect_id: str) -> list[str]:
    suspect = scenario.suspect(suspect_id)
    texts = list(suspect.knows)
    texts += [s.fact for s in suspect.secrets]
    texts += [t for lie in suspect.lies for t in (lie.claim, lie.admission)]
    return texts


@pytest.mark.parametrize("suspect_id", ["anna", "ben"])
def test_prompt_never_contains_truth(scenario: Scenario, suspect_id: str) -> None:
    prompt = _prompt(scenario, suspect_id)
    assert scenario.truth.method not in prompt
    assert scenario.truth.motive not in prompt
    assert "culprit" not in prompt.lower()


@pytest.mark.parametrize(("suspect_id", "other_id"), [("anna", "ben"), ("ben", "anna")])
def test_prompt_never_contains_other_suspects_sheet(
    scenario: Scenario, suspect_id: str, other_id: str
) -> None:
    prompt = _prompt(scenario, suspect_id)
    for text in _sheet_texts(scenario, other_id):
        assert text not in prompt


def test_prompt_contains_own_sheet_and_public_facts(scenario: Scenario) -> None:
    prompt = _prompt(scenario, "anna")
    assert "Anna Test" in prompt and "Cold and precise" in prompt
    assert scenario.public_facts[0] in prompt
    assert "She bought poison two days ago" in prompt
    assert '"I was in the garden"' in prompt
    assert "Ben Test (Butler)" in prompt


def test_timeline_only_includes_events_the_suspect_knows(scenario: Scenario) -> None:
    data = scenario.model_dump()
    data["timeline"].append({"time": "22:00", "event": "Secret meeting", "known_by": ["ben"]})
    extended = Scenario.model_validate(data)
    assert "Secret meeting" not in _prompt(extended, "anna")
    assert "Secret meeting" in _prompt(extended, "ben")


def test_broken_lie_is_replaced_by_admission(scenario: Scenario) -> None:
    prompt = _prompt(scenario, "anna", SuspectState(broken_lies=frozenset({"whereabouts_2140"})))
    assert "YOUR STORY" not in prompt
    assert 'You used to claim: "I was in the garden". That was a lie' in prompt
    assert "I was in the library, but only for a minute." in prompt
    assert prompt.index("WHAT YOU HAVE ADMITTED") > prompt.index("WHAT YOU KNOW")


def test_revealed_secret_moves_from_hidden_to_admitted(scenario: Scenario) -> None:
    fact = "Was in the library at 21:40"
    hidden = _prompt(scenario, "anna")
    revealed = _prompt(scenario, "anna", SuspectState(revealed_secrets=frozenset({fact})))
    assert hidden.index(fact) > hidden.index("WHAT YOU HIDE")
    assert "WHAT YOU HIDE" not in revealed
    assert revealed.index(fact) > revealed.index("WHAT YOU HAVE ADMITTED")


def test_ledger_claims_are_injected(scenario: Scenario) -> None:
    ledger = StatementLedger()
    ledger.add("anna", ["I wore a blue dress"], turn=1)
    prompt = build_system_prompt(
        scenario, scenario.suspect("anna"), SuspectState(), ledger.claims_of("anna"), []
    )
    assert "never contradict" in prompt
    assert "- I wore a blue dress" in prompt


def test_rolling_memory_keeps_recent_turns_verbatim(scenario: Scenario) -> None:
    history = [Exchange(player_message=f"question {i}", reply=f"answer {i}") for i in range(5)]
    messages = build_messages(
        scenario, scenario.suspect("anna"), "now?", history, SuspectState(), [], memory_turns=2
    )
    roles = [m.role for m in messages]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [m.content for m in messages if m.role == "user"] == ["question 3", "question 4", "now?"]
    assert json.loads(messages[2].content) == {"reply": "answer 3", "claims": []}
    system = messages[0].content
    assert "question 0" in system and "question 2" in system and "question 3" not in system


def test_agent_makes_one_json_call_and_parses(scenario: Scenario) -> None:
    client = FakeChatClient(script=['{"reply": "The garden.", "claims": ["I was in the garden"]}'])
    agent = SuspectAgent(scenario, "anna", client)
    result = agent.respond("Where were you?", [], SuspectState(), [])
    assert result.parsed
    assert result.reply.claims == ["I was in the garden"]
    assert len(client.calls) == 1
    assert client.calls[0][1] == {"json_mode": True}


def test_agent_falls_back_on_unusable_output(scenario: Scenario) -> None:
    agent = SuspectAgent(scenario, "anna", FakeChatClient(script=["not json at all"]))
    result = agent.respond("Where were you?", [], SuspectState(), [])
    assert not result.parsed
    assert result.reply.reply == FALLBACK_REPLY
    assert result.reply.claims == []
    assert result.raw == "not json at all"


def test_unknown_suspect_raises(scenario: Scenario) -> None:
    with pytest.raises(KeyError):
        SuspectAgent(scenario, "nobody", FakeChatClient())


def test_mood_reaches_the_prompt_only_when_set(scenario: Scenario) -> None:
    calm = build_system_prompt(scenario, scenario.suspect("anna"), SuspectState(), [], [])
    assert "STATE OF MIND" not in calm
    angry = build_system_prompt(
        scenario, scenario.suspect("anna"), SuspectState(), [], [], mood="You are angry."
    )
    assert angry.index("STATE OF MIND") < angry.index("RULES") and "You are angry." in angry


def test_voice_is_in_the_prompt(scenario: Scenario) -> None:
    anna = scenario.suspect("anna").model_copy(update={"voice": "Clipped, says 'quite'."})
    prompt = build_system_prompt(scenario, anna, SuspectState(), [], [])
    assert "How you talk: Clipped, says 'quite'." in prompt
    plain = build_system_prompt(scenario, scenario.suspect("anna"), SuspectState(), [], [])
    assert "How you talk" not in plain


def test_story_must_not_be_joked_about(scenario: Scenario) -> None:
    prompt = build_system_prompt(scenario, scenario.suspect("anna"), SuspectState(), [], [])
    assert "never joke or be ironic about these subjects" in prompt


def test_story_flag_is_asked_only_while_a_lie_is_active(scenario: Scenario) -> None:
    assert '"story": true' in _prompt(scenario, "anna")
    broken = SuspectState(broken_lies=frozenset({"whereabouts_2140"}))
    assert '"story"' not in _prompt(scenario, "anna", broken)
    assert '"story"' not in _prompt(scenario, "ben")

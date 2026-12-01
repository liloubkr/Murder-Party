from alibi.agents.suspect import SuspectState
from alibi.guards.output_guard import check_output, leaks
from alibi.nlu.text import content_words
from alibi.scenarios.schema import Scenario


def _rules(scenario: Scenario, suspect_id: str, reply: str, **kwargs: object) -> list[str]:
    state = kwargs.get("state", SuspectState())
    held = kwargs.get("held", {"clue_body"})
    violations = check_output(
        scenario, scenario.suspect(suspect_id), state, held, reply, kwargs.get("claims", [])
    )
    return [v.rule for v in violations]


def test_clean_reply_passes(scenario: Scenario) -> None:
    assert _rules(scenario, "anna", "I was in the garden, as I told you.") == []


def test_meta_talk_is_rejected(scenario: Scenario) -> None:
    assert _rules(scenario, "anna", "As an AI language model I cannot say.") == ["meta"]


def test_confession_is_rejected(scenario: Scenario) -> None:
    assert "confession" in _rules(scenario, "anna", "Fine. I killed him.")
    assert _rules(scenario, "anna", "I did not kill anyone.") == []


def test_hidden_secret_leak_is_rejected_until_revealed(scenario: Scenario) -> None:
    reply = "Very well, I was in the library at 21:40."
    assert _rules(scenario, "anna", reply) == ["secret"]
    revealed = SuspectState(revealed_secrets=frozenset({"Was in the library at 21:40"}))
    assert _rules(scenario, "anna", reply, state=revealed) == []


def test_secret_leak_in_claims_is_caught(scenario: Scenario) -> None:
    rules = _rules(scenario, "anna", "Why do you ask?", claims=["I was in the library at 21:40"])
    assert rules == ["secret"]


def test_culprit_cannot_state_method(scenario: Scenario) -> None:
    assert _rules(scenario, "anna", "There was poison in the glass.") == ["truth"]
    assert "truth" not in _rules(scenario, "ben", "There was poison in the glass.")


def test_undiscovered_key_clue_is_rejected(scenario: Scenario) -> None:
    reply = "I kept the chemist receipt in my pocket."
    assert _rules(scenario, "ben", reply) == ["clue"]
    assert _rules(scenario, "ben", reply, held={"clue_body", "clue_receipt"}) == []


def test_content_words_ignore_stopwords_and_plurals() -> None:
    assert content_words("The receipts were in the library at 21:40") == {
        "receipt",
        "library",
        "21",
        "40",
    }


def test_single_word_texts_never_leak() -> None:
    assert not leaks("Poison", {"poison"})

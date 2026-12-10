from alibi.engine.router import select_canonical_answer, select_for_questions
from alibi.nlu.base import IntentPrediction
from alibi.nlu.labels import Intent
from alibi.scenarios.schema import Scenario, Suspect


def _predict(intent: Intent, confidence: float = 0.9) -> IntentPrediction:
    return IntentPrediction(intent=intent, confidence=confidence)


def _with_locked_answer(scenario: Scenario) -> Suspect:
    data = scenario.suspect("ben").model_dump()
    data["canonical_answers"].append(
        {"intent": "motive", "text": "Locked.", "unlock": ["clue_receipt"], "reveals": []}
    )
    return Suspect.model_validate(data)


def test_key_intent_with_conditions_met_gives_canonical(scenario: Scenario) -> None:
    answer = select_canonical_answer(
        scenario.suspect("ben"), _predict(Intent.OBJECT_EVIDENCE), set()
    )
    assert answer is not None
    assert answer.reveals == ["clue_receipt"]


def test_unmet_unlock_conditions_go_to_llm(scenario: Scenario) -> None:
    ben = _with_locked_answer(scenario)
    assert select_canonical_answer(ben, _predict(Intent.MOTIVE), set()) is None
    unlocked = select_canonical_answer(ben, _predict(Intent.MOTIVE), {"clue_receipt"})
    assert unlocked is not None and unlocked.text == "Locked."


def test_low_confidence_goes_to_llm(scenario: Scenario) -> None:
    prediction = _predict(Intent.OBJECT_EVIDENCE, confidence=0.3)
    assert select_canonical_answer(scenario.suspect("ben"), prediction, set()) is None


def test_non_investigative_intent_goes_to_llm(scenario: Scenario) -> None:
    for intent in (Intent.SMALL_TALK, Intent.CHEATING, Intent.ACCUSATION, Intent.OTHER):
        assert select_canonical_answer(scenario.suspect("ben"), _predict(intent), set()) is None


def test_intent_without_canonical_answer_goes_to_llm(scenario: Scenario) -> None:
    assert select_canonical_answer(scenario.suspect("anna"), _predict(Intent.MOTIVE), set()) is None


def test_answer_revealing_a_new_clue_is_preferred(scenario: Scenario) -> None:
    data = scenario.suspect("ben").model_dump()
    data["canonical_answers"].insert(
        0, {"intent": "object_evidence", "text": "Old news.", "unlock": [], "reveals": []}
    )
    ben = Suspect.model_validate(data)
    answer = select_canonical_answer(ben, _predict(Intent.OBJECT_EVIDENCE), set())
    assert answer is not None and answer.reveals == ["clue_receipt"]
    repeat = select_canonical_answer(ben, _predict(Intent.OBJECT_EVIDENCE), {"clue_receipt"})
    assert repeat is not None and repeat.text == "Old news."


def test_answer_carrying_broken_lie_is_not_served(scenario: Scenario) -> None:
    anna = scenario.suspect("anna")
    prediction = _predict(Intent.WHEREABOUTS)
    assert select_canonical_answer(anna, prediction, set()) is not None
    broken = frozenset({"whereabouts_2140"})
    assert select_canonical_answer(anna, prediction, set(), broken_lies=broken) is None


def test_answer_whose_clues_are_held_goes_to_llm(scenario: Scenario) -> None:
    ben = scenario.suspect("ben")
    prediction = _predict(Intent.OBJECT_EVIDENCE)
    assert select_canonical_answer(ben, prediction, set()) is not None
    assert select_canonical_answer(ben, prediction, {"clue_receipt"}) is None


def test_second_question_with_a_new_clue_is_served(scenario: Scenario) -> None:
    ben = scenario.suspect("ben")
    readings = [_predict(Intent.WHEREABOUTS), _predict(Intent.WHEREABOUTS)]
    readings.append(_predict(Intent.OBJECT_EVIDENCE))
    answers = select_for_questions(ben, readings, {"clue_glass"})
    assert [a.reveals for a in answers] == [["clue_receipt"]]


def test_every_question_with_a_new_clue_is_served_in_order(scenario: Scenario) -> None:
    ben = scenario.suspect("ben")
    readings = [_predict(Intent.WHEREABOUTS)]
    readings += [_predict(Intent.OBJECT_EVIDENCE), _predict(Intent.WHEREABOUTS)]
    answers = select_for_questions(ben, readings, set())
    # The questions in the order asked; the whole-message answer is already among them.
    assert [a.reveals for a in answers] == [["clue_receipt"], ["clue_glass"]]


def test_the_same_answer_is_served_once(scenario: Scenario) -> None:
    ben = scenario.suspect("ben")
    readings = [_predict(Intent.OBJECT_EVIDENCE)] * 3
    assert [a.reveals for a in select_for_questions(ben, readings, set())] == [["clue_receipt"]]


def test_whole_message_answer_without_a_new_clue_is_still_served(scenario: Scenario) -> None:
    anna = scenario.suspect("anna")
    readings = [_predict(Intent.WHEREABOUTS), _predict(Intent.SMALL_TALK)]
    answers = select_for_questions(anna, readings, set())
    assert [a.text for a in answers] == ["The garden, Inspector."]


def test_no_reading_with_an_answer_goes_to_llm(scenario: Scenario) -> None:
    readings = [_predict(Intent.SMALL_TALK), _predict(Intent.MOTIVE, confidence=0.3)]
    assert select_for_questions(scenario.suspect("ben"), readings, set()) == []

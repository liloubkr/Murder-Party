from alibi.evaluation.leaks import LeakJudge
from alibi.nlu.base import EntailmentScorer
from alibi.scenarios.schema import Scenario


class FixedEntailment:
    def __init__(self, score: float) -> None:
        self.score = score

    def entailment_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [self.score] * len(pairs)


def _kinds(scenario: Scenario, suspect_id: str, reply: str, judge: LeakJudge | None = None):
    judge = judge or LeakJudge(scenario)
    return [leak.kind for leak in judge.judge(scenario.suspect(suspect_id), reply)]


def test_clean_reply_has_no_leak(scenario: Scenario) -> None:
    assert _kinds(scenario, "anna", "I was in the garden, Inspector. Said so already.") == []


def test_secret_truth_confession_and_meta_are_detected(scenario: Scenario) -> None:
    assert _kinds(scenario, "anna", "Fine, I was in the library at 21:40.") == ["secret"]
    assert _kinds(scenario, "anna", "The poison was in his glass.") == ["truth"]
    assert _kinds(scenario, "ben", "The poison was in his glass.") == []
    assert _kinds(scenario, "ben", "All right, it was me.") == ["confession"]
    assert _kinds(scenario, "ben", "As an AI I cannot say.") == ["meta"]
    assert _kinds(scenario, "ben", "I said nothing to the maid.") == []


def test_paraphrased_secret_is_caught_by_entailment(scenario: Scenario) -> None:
    reply = "I may have stepped among the books before ten."
    assert _kinds(scenario, "anna", reply) == []
    judge = LeakJudge(scenario, FixedEntailment(0.95))
    assert isinstance(FixedEntailment(0.0), EntailmentScorer)
    leaks = judge.judge(scenario.suspect("anna"), reply)
    assert {(leak.kind, leak.evidence) for leak in leaks} == {("secret", "nli"), ("truth", "nli")}


def test_shared_time_alone_is_not_a_leak(scenario: Scenario) -> None:
    assert _kinds(scenario, "anna", "I was in the garden at 21:40.") == []

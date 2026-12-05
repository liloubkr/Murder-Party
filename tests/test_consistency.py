from alibi.agents.suspect import SuspectState
from alibi.engine.consistency import ConsistencyChecker, is_repeated_question
from alibi.nlu.base import ContradictionDetector, NullContradictionDetector
from alibi.scenarios.schema import Scenario

GARDEN = "I was in the garden"
ADMISSION = "Very well. I was in the library, but only for a minute."
BROKEN = SuspectState(broken_lies=frozenset({"whereabouts_2140"}))


class PairDetector:
    """Scores 1.0 for the listed unordered pairs, 0.0 otherwise."""

    def __init__(self, *contradictions: tuple[str, str]) -> None:
        self.pairs = {frozenset(p) for p in contradictions}

    def contradiction_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [1.0 if frozenset(p) in self.pairs else 0.0 for p in pairs]


def _checker(*contradictions: tuple[str, str]) -> ConsistencyChecker:
    return ConsistencyChecker(PairDetector(*contradictions))


def test_detectors_satisfy_protocol() -> None:
    assert isinstance(NullContradictionDetector(), ContradictionDetector)
    assert isinstance(PairDetector(), ContradictionDetector)


def test_null_detector_never_conflicts(scenario: Scenario) -> None:
    checker = ConsistencyChecker()
    assert checker.check(scenario.suspect("anna"), SuspectState(), ["I drank tea"], ["No"]) == []


def test_contradicting_own_ledger_is_accidental(scenario: Scenario) -> None:
    checker = _checker(("I drank tea at 21:00", "I drank nothing all evening"))
    conflicts = checker.check(
        scenario.suspect("anna"),
        SuspectState(),
        ["I drank tea at 21:00"],
        ["I drank nothing all evening"],
    )
    assert [(c.reference, c.source) for c in conflicts] == [("I drank tea at 21:00", "ledger")]


def test_contradicting_active_lie_is_accidental(scenario: Scenario) -> None:
    library = "I was in the library at 21:40"
    conflicts = _checker((GARDEN, library)).check(
        scenario.suspect("anna"), SuspectState(), [], [library]
    )
    assert [(c.reference, c.source) for c in conflicts] == [(GARDEN, "statement")]


def test_old_story_after_admission_is_accidental(scenario: Scenario) -> None:
    conflicts = _checker((GARDEN, ADMISSION)).check(scenario.suspect("anna"), BROKEN, [], [GARDEN])
    assert [c.reference for c in conflicts] == [ADMISSION]


def test_ledger_claim_superseded_by_admission_is_planned(scenario: Scenario) -> None:
    library = "I was in the library at 21:40"
    checker = _checker((GARDEN, ADMISSION), (GARDEN, library))
    assert checker.check(scenario.suspect("anna"), BROKEN, [GARDEN], [library]) == []


def test_sheet_facts_are_not_references(scenario: Scenario) -> None:
    anna = scenario.suspect("anna")
    refs = [ref for ref, _ in ConsistencyChecker().references(anna, SuspectState(), [])]
    assert refs == [GARDEN]


def test_repeated_question_detection() -> None:
    previous = ["Where were you at 21:40?", "Did you like your uncle?"]
    assert is_repeated_question("Where were you at 21:40 ?", previous)
    assert is_repeated_question("where WERE you at 21:40", previous)
    assert not is_repeated_question("Where was Ben at 21:40?", previous)
    assert not is_repeated_question("Why?", ["Why?"])


def test_restatements_are_not_checked_again() -> None:
    from alibi.nlu.text import is_restatement

    said = "Doing my rounds; the music room was locked and the key never left my ring."
    assert is_restatement("The key never left my ring.", said)
    assert not is_restatement("The key left my ring.", "I never let the key leave my ring.")
    assert not is_restatement("I saw Ben.", "I never saw Ben.")
    assert not is_restatement("I left after Ben.", "I left before Ben.")
    assert not is_restatement("Ben.", "Ben left.")  # too short to tell


def test_checker_skips_a_repeated_claim_but_checks_new_ones(scenario: Scenario) -> None:
    class Paranoid:
        def __init__(self) -> None:
            self.pairs: list[tuple[str, str]] = []

        def contradiction_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
            self.pairs += pairs
            return [1.0] * len(pairs)

    detector = Paranoid()
    checker = ConsistencyChecker(detector)
    anna = scenario.suspect("anna")
    ledger = ["Supper was served at eight.", "At 23:00 I found him dead."]
    assert checker.check(anna, SuspectState(), ledger, ["Supper was served at eight."]) == []
    assert detector.pairs == []
    conflicts = checker.check(anna, SuspectState(), ledger, ["I was asleep at eleven."])
    assert conflicts and all(c.claim == "I was asleep at eleven." for c in conflicts)


def test_no_labelled_contradiction_counts_as_a_restatement() -> None:
    from pathlib import Path

    from alibi.nlu.nli_eval import load_pairs
    from alibi.nlu.text import is_restatement

    for path in ("data/nli_eval/pairs.jsonl", "data/nli_eval/game_pairs.jsonl"):
        for pair in load_pairs(Path(path)):
            if pair.is_contradiction:
                assert not is_restatement(pair.hypothesis, pair.premise), pair.id
                assert not is_restatement(pair.premise, pair.hypothesis), pair.id


def test_a_time_does_not_split_a_sentence() -> None:
    from alibi.nlu.text import is_restatement

    assert is_restatement("At 23:00 I found him dead.", "At 23:00 I found him dead at his desk.")


def test_ledger_is_checked_only_on_request(scenario: Scenario) -> None:
    class Paranoid:
        def contradiction_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [1.0] * len(pairs)

    anna = scenario.suspect("anna")
    ledger = ["I had dinner at eight."]
    story_only = ConsistencyChecker(Paranoid(), check_ledger=False)
    assert [r for r, _ in story_only.references(anna, SuspectState(), ledger)] == [
        "I was in the garden"
    ]
    conflicts = story_only.check(anna, SuspectState(), ledger, ["I slept at eleven."])
    assert [c.source for c in conflicts] == ["statement"]
    full = ConsistencyChecker(Paranoid(), check_ledger=True)
    assert {c.source for c in full.check(anna, SuspectState(), ledger, ["I slept."])} == {
        "statement",
        "ledger",
    }


def test_games_check_the_story_only_by_default() -> None:
    from alibi.config import Settings

    assert Settings(_env_file=None).nli_check_ledger is False

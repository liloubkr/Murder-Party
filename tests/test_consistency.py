from alibi.agents.suspect import SuspectState
from alibi.engine.consistency import ConsistencyChecker, is_repeated_question
from alibi.nlu.base import ContradictionDetector, NullContradictionDetector
from alibi.scenarios.schema import Scenario

GARDEN = "I was in the garden"
LIBRARY_FACT = "At 21:40: Anna alone in the library"
ADMISSION = "Very well. I was in the library, but only for a minute."
BROKEN = SuspectState(broken_lies=frozenset({"whereabouts_2140"}))


class PairDetector:
    """Scores 1.0 for the listed unordered pairs, 0.0 otherwise."""

    def __init__(self, *contradictions: tuple[str, str]) -> None:
        self.pairs = {frozenset(p) for p in contradictions}
        self.calls = 0

    def contradiction_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls += 1
        return [1.0 if frozenset(p) in self.pairs else 0.0 for p in pairs]


def _checker(scenario: Scenario, *contradictions: tuple[str, str]) -> ConsistencyChecker:
    return ConsistencyChecker(scenario, PairDetector(*contradictions))


def test_detectors_satisfy_protocol() -> None:
    assert isinstance(NullContradictionDetector(), ContradictionDetector)
    assert isinstance(PairDetector(), ContradictionDetector)


def test_null_detector_never_conflicts(scenario: Scenario) -> None:
    checker = ConsistencyChecker(scenario)
    assert checker.check(scenario.suspect("anna"), SuspectState(), ["I drank tea"], ["No"]) == []


def test_contradicting_own_ledger_is_accidental(scenario: Scenario) -> None:
    checker = _checker(scenario, ("I drank tea at 21:00", "I drank nothing all evening"))
    conflicts = checker.check(
        scenario.suspect("anna"),
        SuspectState(),
        ["I drank tea at 21:00"],
        ["I drank nothing all evening"],
    )
    assert [(c.reference, c.source) for c in conflicts] == [("I drank tea at 21:00", "ledger")]


def test_contradicting_known_fact_is_accidental(scenario: Scenario) -> None:
    checker = _checker(scenario, ("She bought poison two days ago", "I never bought poison"))
    conflicts = checker.check(
        scenario.suspect("anna"), SuspectState(), [], ["I never bought poison"]
    )
    assert [c.source for c in conflicts] == ["fact"]


def test_fact_covered_by_active_lie_is_planned(scenario: Scenario) -> None:
    checker = _checker(scenario, (GARDEN, LIBRARY_FACT))
    anna = scenario.suspect("anna")
    assert LIBRARY_FACT not in [ref for ref, _ in checker.references(anna, SuspectState(), [])]
    assert checker.check(anna, SuspectState(), [], [GARDEN]) == []


def test_old_story_after_admission_is_accidental(scenario: Scenario) -> None:
    checker = _checker(scenario, (GARDEN, LIBRARY_FACT), (GARDEN, ADMISSION))
    conflicts = checker.check(scenario.suspect("anna"), BROKEN, [], [GARDEN])
    # The timeline fact shares no word with the claim, so only the admission catches it.
    assert {c.reference for c in conflicts} == {ADMISSION}


def test_ledger_claim_superseded_by_admission_is_planned(scenario: Scenario) -> None:
    library = "I was in the library at 21:40"
    checker = _checker(scenario, (GARDEN, ADMISSION), (GARDEN, library))
    assert checker.check(scenario.suspect("anna"), BROKEN, [GARDEN], [library]) == []


def test_covered_facts_are_cached_per_state(scenario: Scenario) -> None:
    detector = PairDetector()
    checker = ConsistencyChecker(scenario, detector)
    anna = scenario.suspect("anna")
    checker.references(anna, SuspectState(), [])
    checker.references(anna, SuspectState(), [])
    assert detector.calls == 1


def test_repeated_question_detection() -> None:
    previous = ["Where were you at 21:40?", "Did you like your uncle?"]
    assert is_repeated_question("Where were you at 21:40 ?", previous)
    assert is_repeated_question("where WERE you at 21:40", previous)
    assert not is_repeated_question("Where was Ben at 21:40?", previous)
    assert not is_repeated_question("Why?", ["Why?"])


def test_sheet_facts_are_only_compared_with_claims_on_the_same_topic(scenario: Scenario) -> None:
    poison = "She bought poison two days ago"
    checker = _checker(scenario, (poison, "I drank wine"), (poison, "I never bought poison"))
    anna = scenario.suspect("anna")
    assert checker.check(anna, SuspectState(), [], ["I drank wine"]) == []
    assert len(checker.check(anna, SuspectState(), [], ["I never bought poison"])) == 1

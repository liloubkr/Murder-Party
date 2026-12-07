"""Quality rules for the game scenarios, beyond what the loader requires."""

from collections import Counter

import pytest

from alibi.engine.api import CaseBriefing
from alibi.nlu.text import content_words
from alibi.scenarios.loader import load_library
from alibi.scenarios.schema import Scenario

LIBRARY = load_library()


def ids(scenario: Scenario) -> str:
    return scenario.id


def test_library_has_three_distinct_scenarios() -> None:
    assert len(LIBRARY) >= 3
    difficulties = [s.difficulty_prior for s in LIBRARY]
    assert len(set(difficulties)) == len(LIBRARY)
    assert min(difficulties) < 0.4 and max(difficulties) > 0.7
    assert len({theme for s in LIBRARY for theme in s.themes}) >= 6


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_required_clues_are_reachable_two_ways(scenario: Scenario) -> None:
    # A single route makes a case unsolvable whenever the router misses that one question.
    routes = Counter(
        clue
        for suspect in scenario.suspects
        for answer in suspect.canonical_answers
        for clue in answer.reveals
    )
    for clue in scenario.confession.culprit_requires:
        assert routes[clue] >= 2, f"{clue} has {routes[clue]} route(s)"


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_required_clues_answer_two_kinds_of_question(scenario: Scenario) -> None:
    # Two routes behind the same intent still fail when the classifier misreads that intent.
    intents: dict[str, set[str]] = {}
    for suspect in scenario.suspects:
        for answer in suspect.canonical_answers:
            for clue in answer.reveals:
                intents.setdefault(clue, set()).add(answer.intent)
    for clue in scenario.confession.culprit_requires:
        assert len(intents.get(clue, set())) >= 2, f"{clue} only answers {intents.get(clue)}"


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_culprit_lies_and_innocents_have_something_to_hide(scenario: Scenario) -> None:
    culprit = scenario.suspect(scenario.truth.culprit)
    required = set(scenario.confession.culprit_requires)
    assert any(set(lie.breaks_on) & required for lie in culprit.lies)
    innocents = [s for s in scenario.suspects if s.id != culprit.id]
    assert len(scenario.suspects) >= 4
    # Red herrings: innocents also hide or lie, so being evasive is not proof of guilt.
    assert sum(bool(s.secrets or s.lies) for s in innocents) == len(innocents)


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_culprit_never_reveals_a_clue_and_canonical_answers_tell_no_lie(
    scenario: Scenario,
) -> None:
    culprit = scenario.suspect(scenario.truth.culprit)
    assert not any(answer.reveals for answer in culprit.canonical_answers)
    for suspect in scenario.suspects:
        for answer in suspect.canonical_answers:
            assert answer.reveals, f"{suspect.id} {answer.intent}: canonical without a clue"


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_briefing_does_not_give_the_solution_away(scenario: Scenario) -> None:
    # The weapon is public (the player sees the body); the motive and the confession are not.
    briefing = CaseBriefing.from_scenario(scenario).model_dump_json().lower()
    words = content_words(scenario.truth.motive)
    shown = {w for w in words if w in briefing}
    assert len(shown) / len(words) < 0.5, f"briefing reveals the motive: {sorted(shown)}"
    assert scenario.confession.confession_text.lower() not in briefing


def test_gull_rock_can_be_solved_by_questioning() -> None:
    from alibi.engine.api import Accusation
    from alibi.engine.game import GameEngine
    from alibi.llm.fake import FakeChatClient

    scenario = next(s for s in LIBRARY if s.id == "gull-rock")
    engine = GameEngine(scenario, FakeChatClient())
    engine.ask("bram", "Where were you when the lights went out?")
    engine.ask("felix", "Where were you this evening?")
    engine.ask("noor", "Did you notice anything unusual? Any object?")
    held = set(engine.notebook().clue_ids)
    assert {"clue_radio_log", "clue_button", "clue_letter"} <= held
    caught = engine.ask("celia", "Explain this.", evidence="clue_radio_log")
    assert any(e.kind == "contradiction" for e in caught.new_entries)
    verdict = engine.accuse(
        Accusation(suspect_id="celia", evidence=["clue_radio_log", "clue_button", "clue_letter"])
    )
    assert verdict.outcome == "solved" and verdict.confession


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_sheet_facts_never_name_a_clue_the_suspect_does_not_give(scenario: Scenario) -> None:
    # The output guard rejects any reply naming an undiscovered key clue, so such a fact in
    # `knows` can never be said: it belongs in a secret unlocked by that clue.
    from alibi.guards.output_guard import leaks

    key = {c for s in scenario.suspects for a in s.canonical_answers for c in a.reveals}
    for suspect in scenario.suspects:
        own = {c for a in suspect.canonical_answers for c in a.reveals}
        for fact in suspect.knows:
            for clue_id in key - own:
                assert not leaks(scenario.clue(clue_id).name, content_words(fact)), (
                    f"{suspect.id}: '{fact}' names {clue_id}"
                )


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_every_suspect_has_a_voice(scenario: Scenario) -> None:
    voices = [s.voice for s in scenario.suspects]
    assert all(voices) and len(set(voices)) == len(voices)


@pytest.mark.parametrize("scenario", LIBRARY, ids=ids)
def test_every_liar_has_tells(scenario: Scenario) -> None:
    for suspect in scenario.suspects:
        if suspect.lies:
            assert suspect.tells, f"{suspect.id} lies but has no tell"

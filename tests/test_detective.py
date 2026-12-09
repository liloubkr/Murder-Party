import json

from alibi.config import Settings
from alibi.evaluation.detective import (
    FALLBACK_QUESTION,
    DetectiveAgent,
    parse_action,
    run_detective,
    summarize,
)
from alibi.evaluation.runtime import engine_factory
from alibi.llm.base import ChatMessage
from alibi.llm.errors import LLMError
from alibi.llm.fake import FakeChatClient
from alibi.scenarios.schema import Scenario

SETTINGS = Settings(llm_provider="ollama", ollama_model="test", nli_enabled=False)
SUSPECTS = {"anna", "ben"}


def ask(suspect: str, message: str, show: str | None = None) -> str:
    return json.dumps({"action": "ask", "suspect": suspect, "message": message, "show": show})


def accuse(suspect: str, *evidence: str) -> str:
    return json.dumps({"action": "accuse", "suspect": suspect, "evidence": list(evidence)})


def is_detective(messages: list[ChatMessage]) -> bool:
    return "You are a detective" in messages[0].content


def is_review(messages: list[ChatMessage]) -> bool:
    return "Review your case" in messages[-1].content


def split_client(detective: list[str], reviews: list[str] = ()) -> FakeChatClient:
    """One fake client for both roles: scripted detective, default reply for suspects.

    Accusation reviews get their own script; without one they keep the accusation.
    """
    moves, checks = iter(detective), iter(reviews)

    def respond(messages: list[ChatMessage]) -> str:
        if is_detective(messages) and is_review(messages):
            return next(checks, "no change")
        if is_detective(messages):
            return next(moves)
        return FakeChatClient.DEFAULT_REPLY

    return FakeChatClient(responder=respond)


def test_parse_action_sanitizes_clues_and_rejects_bad_output() -> None:
    raw = "```json\n" + ask("anna", " Where were you? ", show="clue_glass") + "\n```"
    action = parse_action(raw, SUSPECTS, {"clue_body"})
    assert action is not None
    assert action.message == "Where were you?" and action.show is None

    action = parse_action(
        accuse("anna", "clue_receipt", "clue_x", "clue_receipt"), SUSPECTS, {"clue_receipt"}
    )
    assert action is not None and action.evidence == ["clue_receipt"]

    assert parse_action("I think it was Anna.", SUSPECTS, set()) is None
    assert parse_action(ask("zoe", "Hello?"), SUSPECTS, set()) is None
    assert parse_action(ask("anna", "   "), SUSPECTS, set()) is None
    assert parse_action('{"action": "dance", "suspect": "anna"}', SUSPECTS, set()) is None


def test_detective_solves_the_fixture_case(scenario: Scenario) -> None:
    # The keyword router serves Ben's canonical answers: "receipt" -> object_evidence,
    # "where" -> whereabouts. Showing the receipt breaks Anna's garden lie.
    client = split_client(
        [
            ask("ben", "Did you buy anything, a receipt maybe?"),
            ask("ben", "Where were you after the toast?"),
            ask("anna", "Explain this receipt.", show="clue_receipt"),
            accuse("anna", "clue_receipt", "clue_glass"),
        ]
    )
    agent = DetectiveAgent(client, max_questions=10, min_questions_per_suspect=0)

    [game] = run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=1)

    assert game.outcome == "solved"
    assert game.questions == 3
    assert game.clues_found == 3 and game.clues_total == 3
    assert game.lies_broken == 1
    assert game.detective_calls == 5  # 4 decisions + the accusation review
    assert game.invalid_actions == 0
    assert game.turns[0].new_clues == ["clue_receipt"]


def test_detective_sees_only_public_information(scenario: Scenario) -> None:
    client = split_client([accuse("ben")])
    agent = DetectiveAgent(client, min_questions_per_suspect=0)

    run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=1)

    prompt = " ".join(m.content for m in client.calls[0][0])
    assert "Lord Test" in prompt and "clue_body" in prompt
    for hidden in ("inheritance", "poison in the glass", "I was in the garden", "chemist"):
        assert hidden not in prompt


def test_budget_forces_an_accusation_and_bad_outputs_fall_back(scenario: Scenario) -> None:
    client = split_client(["not json", ask("anna", "Hello?"), accuse("ben")])
    agent = DetectiveAgent(client, max_questions=2, min_questions_per_suspect=0)

    [game] = run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=1)

    assert game.questions == 2
    assert game.turns[0].message == FALLBACK_QUESTION and not game.turns[0].valid_action
    assert game.invalid_actions == 1
    final_prompt = client.calls[-2][0][1].content  # the last call is the review
    assert "You must accuse now" in final_prompt
    assert game.outcome == "wrong_suspect" and game.accused_id == "ben"


def test_no_accusation_when_the_final_decision_fails(scenario: Scenario) -> None:
    def respond(messages: list[ChatMessage]) -> str:
        if is_detective(messages):
            raise LLMError("quota")
        return FakeChatClient.DEFAULT_REPLY

    client = FakeChatClient(responder=respond)
    agent = DetectiveAgent(client, max_questions=1)

    [game] = run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=1)

    assert game.outcome == "no_accusation" and game.accused_id is None
    assert game.invalid_actions == 2


def test_summary_rates(scenario: Scenario) -> None:
    client = split_client(
        [
            ask("ben", "Did you keep a receipt?"),
            accuse("anna", "clue_receipt"),
            accuse("ben"),
        ]
    )
    agent = DetectiveAgent(client, max_questions=5, min_questions_per_suspect=0)
    games = run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=2)

    summary = summarize(games, {scenario.id: "anna"})

    assert summary.games == 2
    assert summary.solve_rate == 0.0
    assert summary.culprit_found_rate == 0.5
    assert summary.outcome_rates == {"insufficient_evidence": 0.5, "wrong_suspect": 0.5}
    assert summary.mean_questions == 0.5
    assert summary.mean_questions_when_solved is None
    assert summary.clue_discovery_rate == (2 + 1) / 6
    assert summary.detective_calls == 5  # 3 decisions + 2 reviews


def test_early_accusations_are_refused_until_every_suspect_was_questioned(
    scenario: Scenario,
) -> None:
    client = split_client(
        [
            accuse("ben"),
            ask("anna", "Where were you?"),
            accuse("ben"),
            accuse("ben"),
            accuse("ben"),
            accuse("anna"),
        ]
    )
    agent = DetectiveAgent(client, max_questions=10, min_questions_per_suspect=1)

    [game] = run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=1)

    # Two refusals in a row are re-asked; the third makes the loop question Ben itself.
    assert [t.suspect_id for t in game.turns] == ["anna", "ben"]
    assert game.turns[1].message == FALLBACK_QUESTION and not game.turns[1].valid_action
    assert game.early_accusations == 4
    assert game.invalid_actions == 0
    assert "Still to question: ben" in client.calls[3][0][1].content
    assert game.outcome == "insufficient_evidence" and game.accused_id == "anna"


def test_review_can_complete_the_evidence_before_accusing(scenario: Scenario) -> None:
    client = split_client(
        [
            ask("ben", "Did you buy anything, a receipt maybe?"),
            ask("ben", "Where were you after the toast?"),
            accuse("anna", "clue_receipt"),
        ],
        reviews=[accuse("anna", "clue_receipt", "clue_glass", "clue_unknown")],
    )
    agent = DetectiveAgent(client, max_questions=10, min_questions_per_suspect=0)

    [game] = run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=1)

    review_prompt = client.calls[-1][0][1].content
    assert "about to accuse anna citing clue_receipt" in review_prompt
    assert "clue_glass" in review_prompt  # the notebook is in front of the agent
    assert game.evidence == ["clue_receipt", "clue_glass"]  # unknown clue dropped
    assert game.outcome == "solved"


def test_the_accusation_before_the_review_is_kept_and_judged(scenario: Scenario) -> None:
    client = split_client(
        [
            ask("ben", "Did you buy anything, a receipt maybe?"),
            ask("ben", "Where were you after the toast?"),
            accuse("ben", "clue_receipt"),
            ask("ben", "Did you keep a receipt?"),
            accuse("anna", "clue_receipt"),
        ],
        reviews=[accuse("anna", "clue_glass", "clue_receipt"), "no change"],
    )
    agent = DetectiveAgent(client, max_questions=10, min_questions_per_suspect=0)

    games = run_detective(scenario, engine_factory(client, SETTINGS, "full"), agent, games=2)

    saved, kept = games
    assert saved.draft_accused_id == "ben" and saved.draft_outcome == "wrong_suspect"
    assert saved.draft_evidence == ["clue_receipt"]
    assert saved.outcome == "solved"
    assert kept.draft_accused_id == kept.accused_id == "anna"
    assert kept.draft_evidence == kept.evidence == ["clue_receipt"]
    summary = summarize(games, {scenario.id: "anna"})
    assert summary.review_change_rate == 0.5
    assert summary.review_saves == 1 and summary.review_losses == 0

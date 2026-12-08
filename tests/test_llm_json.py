import pytest

from alibi.agents.reply import parse_suspect_reply


def test_valid_json_is_parsed() -> None:
    parsed = parse_suspect_reply('{"reply": "The garden.", "claims": ["I was in the garden"]}')
    assert parsed is not None
    assert parsed.reply == "The garden."
    assert parsed.claims == ["I was in the garden"]


@pytest.mark.parametrize(
    "raw",
    [
        '```json\n{"reply": "Hi.", "claims": []}\n```',
        '```\n{"reply": "Hi.", "claims": []}\n```',
        'Sure! Here is my answer: {"reply": "Hi.", "claims": []} Hope it helps.',
    ],
)
def test_fenced_or_wrapped_json_is_repaired(raw: str) -> None:
    parsed = parse_suspect_reply(raw)
    assert parsed is not None
    assert parsed.reply == "Hi."


def test_missing_claims_is_tolerated() -> None:
    parsed = parse_suspect_reply('{"reply": "No comment."}')
    assert parsed is not None
    assert parsed.claims == []


@pytest.mark.parametrize(
    ("claims", "expected"),
    [('"I was out"', ["I was out"]), ("null", []), ('["a", "", "  "]', ["a"])],
)
def test_claims_are_normalised(claims: str, expected: list[str]) -> None:
    parsed = parse_suspect_reply(f'{{"reply": "x", "claims": {claims}}}')
    assert parsed is not None
    assert parsed.claims == expected


@pytest.mark.parametrize(
    "raw",
    ["", "I was in the garden.", '{"claims": []}', '{"reply": "   "}', "[1, 2]", '{"reply": '],
)
def test_unusable_output_returns_none(raw: str) -> None:
    assert parse_suspect_reply(raw) is None


@pytest.mark.parametrize(
    ("story", "expected"),
    [("true", True), ('"yes"', True), ("false", False), ('"maybe"', False), ("null", False)],
)
def test_story_flag_is_lenient(story: str, expected: bool) -> None:
    reply = parse_suspect_reply(f'{{"reply": "Hm.", "claims": [], "story": {story}}}')
    assert reply is not None and reply.story is expected


def test_missing_story_flag_means_no_lie() -> None:
    reply = parse_suspect_reply('{"reply": "Hm."}')
    assert reply is not None and reply.story is False

import pytest

from alibi.nlu.text import split_questions


@pytest.mark.parametrize(
    ("message", "parts"),
    [
        (
            "Marcus, where were you at 21:15, and how did you get on with Lionel?",
            ["where were you at 21:15", "how did you get on with Lionel?"],
        ),
        (
            "How did you get on with him, did anyone want him dead, and who was there?",
            ["How did you get on with him", "did anyone want him dead", "who was there?"],
        ),
        ("Where were you? Who did you see?", ["Where were you", "Who did you see?"]),
        (
            "Did he have enemies, or did you notice anything odd?",
            ["Did he have enemies", "did you notice anything odd?"],
        ),
    ],
)
def test_compound_messages_are_split(message: str, parts: list[str]) -> None:
    assert split_questions(message) == parts


@pytest.mark.parametrize(
    "message",
    [
        "Did you see Anna and Ben?",
        "Did you and Anna dine together?",
        "Tea and biscuits and what else?",
        "Where were you? And why?",
        "Clara, did you go to the study?",
        "Tell me, did you see him?",
    ],
)
def test_single_questions_stay_whole(message: str) -> None:
    assert split_questions(message) == [message]

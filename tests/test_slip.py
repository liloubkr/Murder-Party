from alibi.engine.game import GameEngine
from alibi.engine.slip import pick_slip
from alibi.engine.temper import COOL_SECONDS, TemperTracker
from alibi.llm.fake import FakeChatClient
from alibi.nlu.text import content_words
from alibi.scenarios.schema import Scenario

GOSSIP = "Anna paced the hall at nine, white as a sheet."
ACCUSE = "You killed him, admit it! You are the murderer!"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def with_gossip(scenario: Scenario) -> Scenario:
    data = scenario.model_dump()
    ben = next(s for s in data["suspects"] if s["id"] == "ben")
    ben["knows"] = [*ben["knows"], "The silver needs polishing.", GOSSIP]
    return Scenario.model_validate(data)


def test_only_unsaid_facts_about_someone_else_slip(scenario: Scenario) -> None:
    ben = scenario.suspect("ben")
    # "Anna sent him to the chemist" repeats the answer that reveals the receipt.
    assert pick_slip(scenario, ben, set()) is None
    gossip = with_gossip(scenario)
    ben = gossip.suspect("ben")
    assert pick_slip(gossip, ben, set()) == GOSSIP  # the silver names nobody
    assert pick_slip(gossip, ben, content_words(GOSSIP)) is None


def test_an_angry_suspect_lets_one_fact_slip_per_bout(scenario: Scenario) -> None:
    clock = Clock()
    engine = GameEngine(with_gossip(scenario), FakeChatClient(), temper=TemperTracker(clock))
    for _ in range(3):
        turn = engine.ask("ben", ACCUSE)
        assert turn.slip is None  # not angry yet when answering
    assert engine.temper("ben").label == "Angry"

    turn = engine.ask("ben", "Tell me about the evening.")
    assert turn.slip == GOSSIP and turn.reply.endswith(GOSSIP)
    assert any(GOSSIP in e.text for e in turn.new_entries)
    assert engine.ask("ben", "Anything else about the evening?").slip is None  # same bout

    clock.now += 10 * COOL_SECONDS
    assert engine.temper("ben").label == "Calm"
    for _ in range(3):
        engine.ask("ben", ACCUSE)
    assert engine.temper("ben").label == "Angry"
    assert engine.ask("ben", "And the evening?").slip is None  # nothing left to let slip


def test_no_slip_without_temper(scenario: Scenario) -> None:
    engine = GameEngine(with_gossip(scenario), FakeChatClient())
    for _ in range(5):
        assert engine.ask("ben", ACCUSE).slip is None


def test_the_bubble_tags_a_slip() -> None:
    from alibi.ui.html import bubble

    assert "Let slip in anger" in bubble("Fine. Anna paced the hall.", "Ben", "", False, slip=True)
    assert "Let slip" not in bubble("Fine.", "Ben", "", False)

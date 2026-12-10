from alibi.engine.game import SILENT_REPLIES, GameEngine
from alibi.engine.temper import COOL_SECONDS, TemperTracker
from alibi.llm.fake import FakeChatClient
from alibi.scenarios.schema import Scenario


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_temper_rises_cools_and_silences() -> None:
    clock = Clock()
    temper = TemperTracker(clock)
    assert temper.read("anna").label == "Calm"
    temper.raise_by("anna", 3.0)  # a lie broken by shown evidence
    assert temper.read("anna").label == "Irritated" and not temper.is_silent("anna")
    clock.now += COOL_SECONDS  # 3 -> 2 points: still irritated half a minute later
    assert temper.read("anna").label == "Irritated"
    temper.raise_by("anna", 3.0)
    assert temper.read("anna").label == "Angry" and not temper.is_silent("anna")
    temper.raise_by("anna", 20.0)
    state = temper.read("anna")
    assert state.silent and state.level == 1.0 and state.label == "Refuses to talk"
    assert state.seconds_left == int(2 * COOL_SECONDS) + 1
    clock.now += COOL_SECONDS  # 10 -> 9 points: still above the talking threshold
    assert temper.is_silent("anna")
    clock.now += 1.5 * COOL_SECONDS  # 9 -> 7.5 points
    assert not temper.is_silent("anna") and temper.read("anna").label == "Angry"
    clock.now += 10 * COOL_SECONDS
    assert temper.read("anna").level == 0.0 and temper.read("ben").label == "Calm"


def test_engine_silences_an_angry_suspect_without_llm_calls(scenario: Scenario) -> None:
    clock = Clock()
    client = FakeChatClient()
    engine = GameEngine(scenario, client, temper=TemperTracker(clock))
    for _ in range(5):  # repeated accusations make Anna angry, then silent
        engine.ask("anna", "You killed him, admit it! You are the murderer!")
    assert engine.temper("anna").silent
    calls = len(client.calls)
    silent = engine.ask("anna", "Where were you at nine?")
    assert silent.source == "silent" and silent.reply in SILENT_REPLIES
    assert len(client.calls) == calls  # silence costs nothing
    assert engine.ask("ben", "Where were you at nine?").source != "silent"
    clock.now += 60 * COOL_SECONDS
    assert engine.ask("anna", "Where were you at nine?").source != "silent"


def test_temper_is_off_by_default(scenario: Scenario) -> None:
    engine = GameEngine(scenario, FakeChatClient())
    for _ in range(6):
        engine.ask("anna", "You killed him, admit it! You are the murderer!")
    assert engine.temper("anna").label == "Calm"
    assert engine.ask("anna", "Where were you?").source != "silent"


def test_the_agent_hears_its_temper_and_past_accusations(scenario: Scenario) -> None:
    clock = Clock()
    client = FakeChatClient()
    engine = GameEngine(scenario, client, temper=TemperTracker(clock))
    engine.ask("anna", "Lovely carpets in this manor.")
    assert "STATE OF MIND" not in client.calls[-1][0][0].content
    engine.ask("anna", "You killed him, admit it! You are the murderer!")
    engine.ask("anna", "Tell me about your evening.")
    system = client.calls[-1][0][0].content
    assert "accused you of the murder once" in system and "irritates you" in system  # 1.5
    engine.ask("anna", "You killed him, admit it! You are the murderer!")
    engine.ask("anna", "Tell me about your evening again.")
    system = client.calls[-1][0][0].content
    assert "accused you of the murder 2 times" in system and "irritates you" in system  # 4
    engine.ask("anna", "You killed him, admit it! You are the murderer!")
    engine.ask("anna", "Tell me about your evening once more.")
    system = client.calls[-1][0][0].content
    assert "accused you of the murder 3 times" in system and "angry with" in system  # 6.5

import pytest

from alibi.llm.errors import LLMError
from alibi.llm.failover import FailoverClient
from alibi.llm.fake import FakeChatClient


class BrokenClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: object, **opts: object) -> str:
        self.calls += 1
        raise LLMError("down")


def test_first_working_provider_answers() -> None:
    broken = BrokenClient()
    client = FailoverClient([("a", broken), ("b", FakeChatClient(script=["from b"]))])
    assert client.chat([]) == "from b"
    assert broken.calls == 1


def test_failed_provider_is_skipped_during_cooldown() -> None:
    now = [0.0]
    broken = BrokenClient()
    backup = FakeChatClient(script=["1", "2", "3"])
    client = FailoverClient(
        [("a", broken), ("b", backup)], cooldown_seconds=60, clock=lambda: now[0]
    )
    client.chat([])
    now[0] = 30.0
    client.chat([])
    assert broken.calls == 1
    now[0] = 100.0
    client.chat([])
    assert broken.calls == 2


def test_all_failing_raises_and_all_cooling_are_retried() -> None:
    a, b = BrokenClient(), BrokenClient()
    client = FailoverClient([("a", a), ("b", b)], cooldown_seconds=60, clock=lambda: 0.0)
    with pytest.raises(LLMError, match="every provider failed"):
        client.chat([])
    with pytest.raises(LLMError):
        client.chat([])
    assert (a.calls, b.calls) == (2, 2)


def test_empty_client_list_is_rejected() -> None:
    with pytest.raises(ValueError):
        FailoverClient([])

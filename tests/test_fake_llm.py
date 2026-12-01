from alibi.llm.base import ChatClient, ChatMessage
from alibi.llm.fake import FakeChatClient

MESSAGES = [ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="hi")]


def test_fake_client_satisfies_protocol() -> None:
    assert isinstance(FakeChatClient(), ChatClient)


def test_script_then_responder_then_default() -> None:
    client = FakeChatClient(script=["first"], responder=lambda msgs: msgs[-1].content.upper())
    assert client.chat(MESSAGES) == "first"
    assert client.chat(MESSAGES) == "HI"
    assert FakeChatClient().chat(MESSAGES) == FakeChatClient.DEFAULT_REPLY


def test_calls_are_recorded_with_options() -> None:
    client = FakeChatClient()
    client.chat(MESSAGES, temperature=0.4, json_mode=True)
    recorded_messages, opts = client.calls[0]
    assert recorded_messages == MESSAGES
    assert opts == {"temperature": 0.4, "json_mode": True}

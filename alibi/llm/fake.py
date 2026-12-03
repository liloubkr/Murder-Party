"""Deterministic chat client for tests and offline UI work: no network, no secret."""

from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

from alibi.llm.base import ChatMessage

Responder = Callable[[list[ChatMessage]], str]


class FakeChatClient:
    """Chat client that replays scripted replies and records every call.

    Replies come from `script` in order; once it is exhausted, `responder` is used, and
    without a responder a fixed JSON reply with no claims is returned.
    """

    DEFAULT_REPLY = '{"reply": "I have nothing to add, Inspector.", "claims": []}'

    def __init__(self, script: Iterable[str] = (), responder: Responder | None = None) -> None:
        """Create the client.

        Args:
            script: Replies returned one per call, in order.
            responder: Fallback that computes a reply from the messages.
        """
        self._script = deque(script)
        self._responder = responder
        self.calls: list[tuple[list[ChatMessage], dict[str, Any]]] = []

    def chat(self, messages: list[ChatMessage], **opts: Any) -> str:
        """Record the call and return the next scripted reply."""
        self.calls.append((list(messages), dict(opts)))
        if self._script:
            return self._script.popleft()
        if self._responder is not None:
            return self._responder(messages)
        return self.DEFAULT_REPLY

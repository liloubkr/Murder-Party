"""Failover client: tries several providers in order until one answers.

A provider that just failed is skipped for `cooldown_seconds`, so a dead primary does not
add its full retry delay to every turn. When every provider is cooling down, all are tried
again rather than giving up without a call.
"""

import logging
import time
from collections.abc import Callable
from typing import Any

from alibi.llm.base import ChatClient, ChatMessage
from alibi.llm.errors import LLMError

logger = logging.getLogger(__name__)

DEFAULT_COOLDOWN_SECONDS = 120.0


class FailoverClient:
    """`ChatClient` that falls back to the next provider when one fails."""

    def __init__(
        self,
        clients: list[tuple[str, ChatClient]],
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create the client.

        Args:
            clients: `(label, client)` pairs, in order of preference.
            cooldown_seconds: How long a failed provider is skipped.
            clock: Injected so that tests control time.

        Raises:
            ValueError: If `clients` is empty.
        """
        if not clients:
            raise ValueError("at least one client is required")
        self._clients = clients
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._failed_at: dict[str, float] = {}

    def chat(self, messages: list[ChatMessage], **opts: Any) -> str:
        """Return the first reply obtained, trying providers in order.

        Raises:
            LLMError: If every provider failed.
        """
        last_error: LLMError | None = None
        for label, client in self._candidates():
            try:
                reply = client.chat(messages, **opts)
            except LLMError as error:
                logger.warning("%s failed (%s), trying the next provider", label, error)
                self._failed_at[label] = self._clock()
                last_error = error
                continue
            self._failed_at.pop(label, None)
            return reply
        raise LLMError("every provider failed") from last_error

    def _candidates(self) -> list[tuple[str, ChatClient]]:
        now = self._clock()
        ready = [
            (label, client)
            for label, client in self._clients
            if now - self._failed_at.get(label, float("-inf")) >= self._cooldown
        ]
        return ready or self._clients

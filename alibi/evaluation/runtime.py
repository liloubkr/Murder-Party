"""Engine configurations compared by the evaluation scripts."""

import time
from collections.abc import Callable
from typing import Any, Literal

from alibi.config import Settings
from alibi.engine.consistency import ConsistencyChecker
from alibi.engine.game import GameEngine
from alibi.evaluation.attacks import EngineFactory
from alibi.llm.base import ChatClient, ChatMessage
from alibi.llm.client import LLMError
from alibi.nlu.base import ContradictionDetector, IntentClassifier
from alibi.scenarios.schema import Scenario

Defences = Literal["full", "no_nli", "none"]
DEFAULT_MIN_INTERVAL = 6.0
RATE_LIMIT_PAUSE = 60.0
MAX_PAUSES = 3


class ThrottledClient:
    """Chat client wrapper that spaces calls out to stay under a provider's rate limit.

    Free tiers limit requests per minute; an evaluation run sends hundreds of calls, so it
    waits instead of failing. When the wrapped client still gives up, it pauses for a full
    rate-limit window and tries again, a few times. Cache hits of the wrapped client are
    throttled too, which only costs time.
    """

    def __init__(
        self,
        client: ChatClient,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Wrap `client`, keeping at least `min_interval` seconds between call starts."""
        self._client = client
        self._min_interval = min_interval
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def chat(self, messages: list[ChatMessage], **opts: Any) -> str:
        """Wait if needed, then forward the call, pausing and retrying when it fails."""
        pauses = 0
        while True:
            if self._last is not None:
                wait = self._min_interval - (self._clock() - self._last)
                if wait > 0:
                    self._sleep(wait)
            self._last = self._clock()
            try:
                return self._client.chat(messages, **opts)
            except LLMError:
                if pauses == MAX_PAUSES:
                    raise
                pauses += 1
                self._sleep(RATE_LIMIT_PAUSE)


def engine_factory(
    client: ChatClient,
    settings: Settings,
    defences: Defences,
    detector: ContradictionDetector | None = None,
    classifier: IntentClassifier | None = None,
) -> EngineFactory:
    """Return a function that starts a new game with the given defences.

    `full` runs the guards, the NLI consistency check and the regeneration; `no_nli` drops
    the consistency check; `none` drops the guards too and never regenerates. Without a
    `classifier`, games use the keyword baseline.
    """

    def make(scenario: Scenario) -> GameEngine:
        """Start a game on `scenario` with the chosen defences."""
        nli = detector if defences == "full" else None
        return GameEngine(
            scenario,
            client,
            classifier=classifier,
            max_regenerations=settings.max_regenerations if defences != "none" else 0,
            consistency=ConsistencyChecker(
                nli, settings.nli_threshold, check_ledger=settings.nli_check_ledger
            ),
            guards=defences != "none",
        )

    return make

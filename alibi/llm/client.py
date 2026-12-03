"""OpenAI-compatible chat client for Gemini, Groq and Ollama, with retries and a disk cache.

All providers expose the OpenAI chat-completions API, so one implementation serves all of them;
only the base URL, API key and model name change.
"""

import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any, get_args

import openai

from alibi.config import Provider, Settings
from alibi.llm.base import ChatClient, ChatMessage
from alibi.llm.cache import DiskCache, cache_key
from alibi.llm.errors import LLMError
from alibi.llm.failover import FailoverClient

logger = logging.getLogger(__name__)

RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)
ALLOWED_OPTIONS = frozenset({"temperature", "json_mode", "max_tokens"})
MAX_BACKOFF_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 3
# Ollama ignores the key but the SDK refuses an empty one.
OLLAMA_PLACEHOLDER_KEY = "ollama"


class OpenAICompatibleClient:
    """`ChatClient` backed by any OpenAI-compatible endpoint."""

    def __init__(
        self,
        sdk: Any,
        provider: str,
        model: str,
        temperature: float,
        cache: DiskCache | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the client.

        Args:
            sdk: An `openai.OpenAI` instance (or a stub with the same `chat.completions.create`).
            provider: Provider name, part of the cache key.
            model: Model identifier sent to the provider.
            temperature: Default sampling temperature.
            cache: Disk cache, or None to always call the provider.
            max_retries: Retries after the first attempt on transient errors.
            backoff_seconds: Base delay of the exponential backoff.
            sleep: Injected so that tests do not wait.
        """
        self._sdk = sdk
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self._cache = cache
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep

    def chat(self, messages: list[ChatMessage], **opts: Any) -> str:
        """Return the reply to `messages`.

        Args:
            messages: Full conversation, system prompt first.
            **opts: `temperature`, `json_mode` (bool) and `max_tokens`.

        Raises:
            TypeError: On an unknown option.
            LLMError: If the provider keeps failing or returns an empty reply.
        """
        unknown = set(opts) - ALLOWED_OPTIONS
        if unknown:
            raise TypeError(f"unknown chat options: {sorted(unknown)}")
        params = {"temperature": opts.get("temperature", self.temperature)}
        if opts.get("json_mode"):
            params["response_format"] = {"type": "json_object"}
        if "max_tokens" in opts:
            params["max_tokens"] = opts["max_tokens"]

        key = cache_key(self.provider, self.model, messages, params)
        if self._cache is not None and (cached := self._cache.get(key)) is not None:
            logger.debug("LLM cache hit %s", key[:12])
            return cached

        reply = self._complete_with_retries(messages, params)
        if self._cache is not None:
            self._cache.set(key, reply)
        return reply

    def _complete_with_retries(self, messages: list[ChatMessage], params: dict[str, Any]) -> str:
        attempt = 0
        while True:
            try:
                return self._complete(messages, params)
            except RETRYABLE_ERRORS as error:
                if _daily_quota_exhausted(error):
                    raise LLMError(f"{self.provider}: daily quota exhausted") from error
                if attempt >= self._max_retries:
                    raise LLMError(
                        f"{self.provider} failed after {attempt + 1} attempts"
                    ) from error
                delay = self._retry_delay(error, attempt)
                logger.warning(
                    "%s: %s, retry %d in %.1fs",
                    self.provider,
                    type(error).__name__,
                    attempt + 1,
                    delay,
                )
                self._sleep(delay)
                attempt += 1
            except openai.APIError as error:
                # Authentication, unknown model, bad request: retrying cannot help.
                raise LLMError(f"{self.provider}: {type(error).__name__}") from error

    def _complete(self, messages: list[ChatMessage], params: dict[str, Any]) -> str:
        response = self._sdk.chat.completions.create(
            model=self.model,
            messages=[m.model_dump() for m in messages],
            **params,
        )
        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise LLMError(f"{self.provider} returned an empty reply")
        return content

    def _retry_delay(self, error: Exception, attempt: int) -> float:
        delay = self._backoff_seconds * 2**attempt
        if isinstance(error, openai.RateLimitError):
            retry_after = error.response.headers.get("retry-after")
            if retry_after is not None:
                # Retry-After may also be an HTTP date; the exponential delay is kept then.
                with contextlib.suppress(ValueError):
                    delay = max(delay, float(retry_after))
        return min(delay, MAX_BACKOFF_SECONDS)


def build_client(settings: Settings) -> ChatClient:
    """Build the client of the configured provider, followed by its fallbacks if any.

    Raises:
        ValueError: If a model name or API key is missing, or `LLM_FALLBACKS` is malformed.
    """
    primary = build_provider_client(settings)
    fallbacks = fallback_settings(settings)
    if not fallbacks:
        return primary
    clients = [(_label(settings), primary)]
    clients += [(_label(s), build_provider_client(s)) for s in fallbacks]
    return FailoverClient(clients)


def fallback_settings(settings: Settings) -> list[Settings]:
    """Return one settings object per `LLM_FALLBACKS` entry (`provider:model`, comma-separated).

    Raises:
        ValueError: If an entry has no model or an unknown provider.
    """
    result = []
    for entry in filter(None, (e.strip() for e in settings.llm_fallbacks.split(","))):
        provider, _, model = entry.partition(":")  # Ollama models contain ':' themselves
        if provider not in get_args(Provider) or not model:
            raise ValueError(f"LLM_FALLBACKS entry must be provider:model, got {entry!r}")
        result.append(
            settings.model_copy(update={"llm_provider": provider, f"{provider}_model": model})
        )
    return result


def build_provider_client(
    settings: Settings, sdk: Any | None = None, max_retries: int = DEFAULT_MAX_RETRIES
) -> OpenAICompatibleClient:
    """Build the client of `settings.llm_provider` alone.

    Args:
        settings: Application settings.
        sdk: Optional pre-built SDK object (tests); built from `settings` when omitted.
        max_retries: Retries on transient errors.

    Raises:
        ValueError: If the model name or the provider's API key is missing.
    """
    if not settings.llm_model:
        raise ValueError(f"{settings.llm_provider.upper()}_MODEL is not set")
    if sdk is None:
        sdk = openai.OpenAI(
            api_key=_api_key(settings),
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # retries are handled here, with our own backoff and logging
        )
    return OpenAICompatibleClient(
        sdk=sdk,
        provider=settings.llm_provider,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        cache=DiskCache(settings.llm_cache_dir) if settings.llm_cache else None,
        max_retries=max_retries,
    )


def _daily_quota_exhausted(error: Exception) -> bool:
    """True for a rate limit that lasts until the daily reset: retrying cannot help."""
    return isinstance(error, openai.RateLimitError) and "PerDay" in error.response.text


def _label(settings: Settings) -> str:
    return f"{settings.llm_provider}:{settings.llm_model}"


def _api_key(settings: Settings) -> str:
    if settings.llm_provider == "ollama":
        return OLLAMA_PLACEHOLDER_KEY
    key = settings.llm_api_key
    if key is None or not key.get_secret_value():
        raise ValueError(f"{settings.llm_provider.upper()}_API_KEY is not set")
    return key.get_secret_value()

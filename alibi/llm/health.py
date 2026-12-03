"""Pre-demo check: send one tiny request to every configured provider and report.

Usage:
    python -m alibi.llm.health

Costs one request per provider (primary and `LLM_FALLBACKS`). Exits with status 1 when no
provider answers. Providers expose no "requests left" figure; an exhausted daily quota is
reported with the delay the provider gives before it resets.
"""

import logging
import re
import time
from collections.abc import Callable

import openai
from pydantic import BaseModel

from alibi.config import Settings, get_settings
from alibi.llm.base import ChatClient, ChatMessage
from alibi.llm.client import build_provider_client, fallback_settings
from alibi.llm.errors import LLMError

logger = logging.getLogger("alibi.health")

PING = [ChatMessage(role="user", content="Reply with the single word: ok")]
_RETRY_DELAY = re.compile(r'"retryDelay":\s*"(\d+)s"')

ClientBuilder = Callable[[Settings], ChatClient]


class ProviderStatus(BaseModel):
    """Outcome of the check for one provider."""

    label: str
    ok: bool
    seconds: float
    detail: str


def describe_error(error: BaseException) -> str:
    """Turn a provider failure into an actionable one-line explanation."""
    cause = error.__cause__ or error
    if isinstance(cause, openai.RateLimitError):
        body = cause.response.text
        if "PerDay" in body:
            match = _RETRY_DELAY.search(body)
            hours = f", resets in about {int(match.group(1)) / 3600:.1f} h" if match else ""
            return f"daily quota exhausted{hours}"
        return "rate limited (per-minute limit): wait a minute and retry"
    if isinstance(cause, openai.AuthenticationError | openai.PermissionDeniedError):
        return "API key rejected: check the key in .env"
    if isinstance(cause, openai.NotFoundError):
        return "model not found: check the model name in .env"
    if isinstance(cause, openai.APIConnectionError | openai.APITimeoutError):
        return "provider unreachable: check the network (or that Ollama is running)"
    if isinstance(cause, openai.InternalServerError):
        return "provider error (5xx), often a temporary overload: retry later"
    return str(error)


def _build_without_retries(settings: Settings) -> ChatClient:
    return build_provider_client(settings.model_copy(update={"llm_cache": False}), max_retries=0)


def check_providers(
    settings: Settings, build: ClientBuilder = _build_without_retries
) -> list[ProviderStatus]:
    """Ping the primary provider and every fallback, in order, without cache or retries."""
    statuses = []
    for provider_settings in [settings, *fallback_settings(settings)]:
        label = f"{provider_settings.llm_provider}:{provider_settings.llm_model or '?'}"
        start = time.perf_counter()
        try:
            build(provider_settings).chat(PING)
        except (ValueError, LLMError) as error:
            detail = str(error) if isinstance(error, ValueError) else describe_error(error)
            statuses.append(ProviderStatus(label=label, ok=False, seconds=0.0, detail=detail))
            continue
        seconds = time.perf_counter() - start
        statuses.append(ProviderStatus(label=label, ok=True, seconds=seconds, detail="ok"))
    return statuses


def main() -> int:
    """Run the check and log one line per provider; return the process exit status."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    statuses = check_providers(get_settings())
    for status in statuses:
        mark = "OK  " if status.ok else "FAIL"
        logger.info("%s %-45s %5.1fs  %s", mark, status.label, status.seconds, status.detail)
    if not any(s.ok for s in statuses):
        logger.error("no provider answers: the game cannot reach an LLM")
        return 1
    if not statuses[0].ok:
        logger.warning("primary provider down: the game will run on a fallback")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

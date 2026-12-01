import httpx2
import openai

from alibi.config import Settings
from alibi.llm.errors import LLMError
from alibi.llm.fake import FakeChatClient
from alibi.llm.health import check_providers, describe_error

REQUEST = httpx2.Request("POST", "http://test/v1/chat/completions")


def _wrapped(error: Exception) -> LLMError:
    wrapper = LLMError("failed")
    wrapper.__cause__ = error
    return wrapper


def _status_error(cls: type[openai.APIStatusError], code: int, body: str = "") -> Exception:
    response = httpx2.Response(code, request=REQUEST, text=body)
    return cls("error", response=response, body=None)


def test_describe_error_explains_common_failures() -> None:
    daily = _status_error(
        openai.RateLimitError, 429, '{"quotaId": "RequestsPerDay", "retryDelay": "7200s"}'
    )
    assert describe_error(_wrapped(daily)) == "daily quota exhausted, resets in about 2.0 h"
    minute = _status_error(openai.RateLimitError, 429, "{}")
    assert "per-minute" in describe_error(_wrapped(minute))
    assert "API key" in describe_error(_wrapped(_status_error(openai.AuthenticationError, 401)))
    assert "model not found" in describe_error(_wrapped(_status_error(openai.NotFoundError, 404)))
    unreachable = openai.APIConnectionError(request=REQUEST)
    assert "unreachable" in describe_error(_wrapped(unreachable))


def test_check_providers_reports_each_provider() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_model="main",
        gemini_api_key="k",
        llm_fallbacks="ollama:llama3.1:8b",
    )

    def down(messages: object, **opts: object) -> str:
        raise LLMError("down")

    def build(s: Settings) -> FakeChatClient:
        return FakeChatClient(responder=down) if s.llm_provider == "gemini" else FakeChatClient()

    statuses = check_providers(settings, build)
    assert [(s.label, s.ok) for s in statuses] == [
        ("gemini:main", False),
        ("ollama:llama3.1:8b", True),
    ]


def test_missing_key_is_reported_not_raised() -> None:
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_model="main")
    (status,) = check_providers(settings)
    assert not status.ok
    assert "GEMINI_API_KEY" in status.detail

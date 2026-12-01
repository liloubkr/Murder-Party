from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from alibi.config import GEMINI_BASE_URL, GROQ_BASE_URL, Settings
from alibi.llm.base import ChatMessage
from alibi.llm.cache import DiskCache
from alibi.llm.client import (
    LLMError,
    OpenAICompatibleClient,
    build_client,
    build_provider_client,
    fallback_settings,
)
from alibi.llm.failover import FailoverClient

MESSAGES = [ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="hi")]
REQUEST = httpx2.Request("POST", "http://test/v1/chat/completions")


def _rate_limit(retry_after: str | None = None) -> openai.RateLimitError:
    headers = {"retry-after": retry_after} if retry_after else {}
    response = httpx2.Response(429, request=REQUEST, headers=headers)
    return openai.RateLimitError("rate limited", response=response, body=None)


def _bad_request() -> openai.BadRequestError:
    response = httpx2.Response(400, request=REQUEST)
    return openai.BadRequestError("bad request", response=response, body=None)


class StubSDK:
    """Mimics `openai.OpenAI().chat.completions.create`; outcomes are replies or errors."""

    def __init__(self, *outcomes: str | Exception) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        message = SimpleNamespace(content=outcome)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _client(sdk: StubSDK, sleeps: list[float], **kwargs: Any) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        sdk=sdk, provider="groq", model="m", temperature=0.4, sleep=sleeps.append, **kwargs
    )


def _settings(tmp_path: Path, **values: Any) -> Settings:
    return Settings(_env_file=None, llm_cache_dir=tmp_path / "cache", **values)


def test_request_carries_model_messages_and_params() -> None:
    sdk = StubSDK('{"reply": "ok"}')
    reply = _client(sdk, []).chat(MESSAGES, json_mode=True, temperature=0.3)
    assert reply == '{"reply": "ok"}'
    request = sdk.requests[0]
    assert request["model"] == "m"
    assert request["messages"][1] == {"role": "user", "content": "hi"}
    assert request["temperature"] == 0.3
    assert request["response_format"] == {"type": "json_object"}


def test_unknown_option_is_rejected() -> None:
    with pytest.raises(TypeError, match="temprature"):
        _client(StubSDK("x"), []).chat(MESSAGES, temprature=0.3)


def test_retries_on_429_with_backoff_then_succeeds() -> None:
    sleeps: list[float] = []
    sdk = StubSDK(_rate_limit(), _rate_limit(), "done")
    assert _client(sdk, sleeps).chat(MESSAGES) == "done"
    assert sleeps == [1.0, 2.0]


def test_retry_after_header_is_honoured() -> None:
    sleeps: list[float] = []
    _client(StubSDK(_rate_limit(retry_after="7"), "done"), sleeps).chat(MESSAGES)
    assert sleeps == [7.0]


def test_timeout_is_retried_then_gives_up() -> None:
    sdk = StubSDK(*[openai.APITimeoutError(request=REQUEST)] * 3)
    with pytest.raises(LLMError, match="3 attempts"):
        _client(sdk, [], max_retries=2).chat(MESSAGES)
    assert len(sdk.requests) == 3


def test_non_transient_error_is_not_retried() -> None:
    sdk = StubSDK(_bad_request(), "never")
    with pytest.raises(LLMError, match="BadRequestError") as raised:
        _client(sdk, []).chat(MESSAGES)
    assert isinstance(raised.value.__cause__, openai.BadRequestError)
    assert len(sdk.requests) == 1


def test_empty_reply_raises() -> None:
    with pytest.raises(LLMError, match="empty"):
        _client(StubSDK(""), []).chat(MESSAGES)


def test_cache_serves_identical_call_without_network(tmp_path: Path) -> None:
    sdk = StubSDK("first", "second")
    client = _client(sdk, [], cache=DiskCache(tmp_path))
    assert client.chat(MESSAGES) == "first"
    assert client.chat(MESSAGES) == "first"
    assert len(sdk.requests) == 1
    assert client.chat(MESSAGES, temperature=0.5) == "second"


def test_cache_survives_a_new_client(tmp_path: Path) -> None:
    _client(StubSDK("stored"), [], cache=DiskCache(tmp_path)).chat(MESSAGES)
    sdk = StubSDK()
    assert _client(sdk, [], cache=DiskCache(tmp_path)).chat(MESSAGES) == "stored"
    assert sdk.requests == []


def test_build_client_groq(tmp_path: Path) -> None:
    settings = _settings(tmp_path, llm_provider="groq", groq_model="g", groq_api_key="k")
    client = build_client(settings)
    assert isinstance(client, OpenAICompatibleClient)
    assert (client.provider, client.model) == ("groq", "g")
    assert str(client._sdk.base_url).rstrip("/") == GROQ_BASE_URL
    assert client._sdk.timeout == settings.llm_timeout_seconds


def test_build_client_gemini(tmp_path: Path) -> None:
    settings = _settings(tmp_path, llm_provider="gemini", gemini_model="gm", gemini_api_key="k")
    client = build_client(settings)
    assert isinstance(client, OpenAICompatibleClient)
    assert (client.provider, client.model) == ("gemini", "gm")
    assert str(client._sdk.base_url) == GEMINI_BASE_URL


def test_build_client_ollama_needs_no_key(tmp_path: Path) -> None:
    settings = _settings(tmp_path, llm_provider="ollama", ollama_model="llama3.2:3b")
    client = build_client(settings)
    assert isinstance(client, OpenAICompatibleClient)
    assert client.model == "llama3.2:3b"
    assert str(client._sdk.base_url).startswith("http://localhost:11434/v1")


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"llm_provider": "gemini", "gemini_model": "g"}, "GEMINI_API_KEY"),
        ({"llm_provider": "gemini", "gemini_api_key": "k"}, "GEMINI_MODEL"),
        ({"llm_provider": "groq", "groq_model": "g"}, "GROQ_API_KEY"),
        ({"llm_provider": "groq", "groq_api_key": "k"}, "GROQ_MODEL"),
        ({"llm_provider": "ollama"}, "OLLAMA_MODEL"),
    ],
)
def test_build_client_reports_missing_settings(
    tmp_path: Path, values: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_client(_settings(tmp_path, **values))


def test_cache_flag_controls_disk_cache(tmp_path: Path) -> None:
    on = build_provider_client(
        _settings(tmp_path, llm_provider="ollama", ollama_model="x"), StubSDK()
    )
    off = build_provider_client(
        _settings(tmp_path, llm_provider="ollama", ollama_model="x", llm_cache=False), StubSDK()
    )
    assert isinstance(on, OpenAICompatibleClient) and on._cache is not None
    assert isinstance(off, OpenAICompatibleClient) and off._cache is None


def test_fallbacks_build_a_failover_client(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        llm_provider="gemini",
        gemini_model="primary",
        gemini_api_key="k",
        llm_fallbacks="gemini:backup, ollama:llama3.1:8b",
    )
    fallbacks = fallback_settings(settings)
    assert [(f.llm_provider, f.llm_model) for f in fallbacks] == [
        ("gemini", "backup"),
        ("ollama", "llama3.1:8b"),
    ]
    client = build_client(settings)
    assert isinstance(client, FailoverClient)
    assert [label for label, _ in client._clients] == [
        "gemini:primary",
        "gemini:backup",
        "ollama:llama3.1:8b",
    ]


@pytest.mark.parametrize("entry", ["gemini", "openai:gpt", "ollama:"])
def test_malformed_fallback_is_rejected(tmp_path: Path, entry: str) -> None:
    settings = _settings(tmp_path, llm_provider="ollama", ollama_model="x", llm_fallbacks=entry)
    with pytest.raises(ValueError, match="LLM_FALLBACKS"):
        build_client(settings)


def test_daily_quota_is_not_retried() -> None:
    response = httpx2.Response(429, request=REQUEST, text='{"quotaId": "RequestsPerDay"}')
    sdk = StubSDK(openai.RateLimitError("quota", response=response, body=None), "never")
    sleeps: list[float] = []
    with pytest.raises(LLMError, match="daily quota"):
        _client(sdk, sleeps).chat(MESSAGES)
    assert len(sdk.requests) == 1
    assert sleeps == []

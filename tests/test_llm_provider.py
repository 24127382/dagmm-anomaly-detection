import io
import json
from urllib.error import HTTPError

import pytest

from agent.llm_provider import LLMConfig, LLMProvider, LLMProviderError


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.content


def test_groq_request_uses_openai_compatible_payload_and_env_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse(b'{"choices":[{"message":{"content":"summary"}}]}')

    monkeypatch.setattr("agent.llm_provider.urlopen", fake_urlopen)
    provider = LLMProvider()
    result = provider.generate("Summarize", system_prompt="Clinical support", max_tokens=120)

    request = captured["request"]
    body = json.loads(request.data.decode("utf-8"))
    assert request.full_url == "https://api.groq.com/openai/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("Accept") == "application/json"
    assert request.get_header("User-agent") == "ecg-anomaly-detection-dashboard/1.0"
    assert body == {
        "model": "openai/gpt-oss-120b",
        "messages": [
            {"role": "system", "content": "Clinical support"},
            {"role": "user", "content": "Summarize"},
        ],
        "temperature": 0.0,
        "max_tokens": 120,
    }
    assert captured["timeout"] == 30
    assert result == "summary"


def test_groq_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    provider = LLMProvider(LLMConfig(api_key=None))

    with pytest.raises(LLMProviderError, match="GROQ_API_KEY"):
        provider.generate("Summarize")


@pytest.mark.parametrize("status_code", [401, 404, 429, 500])
def test_groq_http_errors_are_explicit(monkeypatch, status_code):
    config = LLMConfig(api_key="test-key")
    provider = LLMProvider(config)

    def http_error(*_args, **_kwargs):
        raise HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            status_code,
            "request failed",
            {},
            io.BytesIO(b'{"error":"request failed"}'),
        )

    monkeypatch.setattr("agent.llm_provider.urlopen", http_error)
    with pytest.raises(LLMProviderError, match=f"HTTP {status_code}"):
        provider.generate("Summarize")


def test_groq_timeout_error_is_explicit(monkeypatch):
    provider = LLMProvider(LLMConfig(api_key="test-key"))

    def timeout(*_args, **_kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr("agent.llm_provider.urlopen", timeout)
    with pytest.raises(LLMProviderError, match="timed out"):
        provider.generate("Summarize")

from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ChatClientLike(Protocol):
    def invoke(self, messages: list[dict[str, str]], **kwargs: Any) -> Any: ...


class LLMProviderError(RuntimeError):
    """Raised when an OpenAI-compatible chat request cannot be completed."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "groq"
    model: str = "openai/gpt-oss-120b"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = 1024
    timeout: float = 30.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
        default_model = "openai/gpt-oss-120b" if provider == "groq" else "gpt-4o-mini"
        default_base_url = "https://api.groq.com/openai/v1" if provider == "groq" else "https://api.openai.com/v1"
        if provider == "groq":
            model = os.getenv("GROQ_MODEL") or os.getenv("LLM_MODEL") or default_model
            api_key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY")
        else:
            model = os.getenv("LLM_MODEL", default_model)
            api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")

        temp_raw = os.getenv("LLM_TEMPERATURE", "0.0")
        max_tok_raw = os.getenv("LLM_MAX_TOKENS")
        timeout_raw = os.getenv("LLM_TIMEOUT", "30.0")
        return cls(
            provider=provider,
            model=model.strip(),
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL") or default_base_url,
            temperature=float(temp_raw),
            max_tokens=int(max_tok_raw) if max_tok_raw else 1024,
            timeout=float(timeout_raw),
        )


class _OpenAICompatibleHTTPClient:
    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    def invoke(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        if not self._config.api_key:
            key_name = "GROQ_API_KEY" if self._config.provider == "groq" else "OPENAI_API_KEY"
            raise LLMProviderError(f"Missing {key_name}; configure it in the server environment.")

        base_url = self._config.base_url or (
            "https://api.groq.com/openai/v1"
            if self._config.provider == "groq"
            else "https://api.openai.com/v1"
        )
        base_url = base_url.rstrip("/")
        payload: dict[str, Any] = {
            "model": kwargs.get("model", self._config.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", self._config.temperature),
        }
        max_tokens = kwargs.get("max_tokens", self._config.max_tokens)
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        request = Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self._config.api_key}",
                "User-Agent": "ecg-anomaly-detection-dashboard/1.0",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self._config.timeout) as response:
                body = response.read()
        except HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")[:1000]
            raise LLMProviderError(
                f"{self._config.provider} API returned HTTP {exc.code}: {details}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LLMProviderError(
                f"Request to {self._config.provider} timed out after {self._config.timeout:g}s."
            ) from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMProviderError(
                    f"Request to {self._config.provider} timed out after {self._config.timeout:g}s."
                ) from exc
            raise LLMProviderError(f"Could not connect to {self._config.provider}: {exc.reason}") from exc

        try:
            result = json.loads(body)
            content = result["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("The chat API returned an invalid response payload.") from exc
        if not isinstance(content, str):
            raise LLMProviderError("The chat API response did not contain text content.")
        return content


class LLMProvider:
    """Small OpenAI-compatible chat client; Groq is the default provider."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        client: ChatClientLike | None = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self._client = client

    def _build_messages(
        self,
        prompt: str,
        system_prompt: str | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        if messages:
            return messages
        built: list[dict[str, str]] = []
        if system_prompt:
            built.append({"role": "system", "content": system_prompt})
        built.append({"role": "user", "content": prompt})
        return built

    def _default_client(self) -> ChatClientLike:
        if self._client is not None:
            return self._client
        if self.config.provider not in {"groq", "openai"}:
            raise LLMProviderError(f"Unsupported LLM provider: {self.config.provider}")
        if not self.config.api_key:
            key_name = "GROQ_API_KEY" if self.config.provider == "groq" else "OPENAI_API_KEY"
            raise LLMProviderError(f"Missing {key_name}; configure it in the server environment.")
        self._client = _OpenAICompatibleHTTPClient(self.config)
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        messages: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> str:
        built_messages = self._build_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            messages=messages,
        )
        result = self._default_client().invoke(built_messages, **kwargs)
        if isinstance(result, str):
            return result
        return getattr(result, "content", str(result))

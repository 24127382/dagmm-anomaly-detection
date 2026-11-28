from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol


class ChatClientLike(Protocol):
    def invoke(self, messages: list[dict[str, str]], **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "groq"
    model: str = "llama-3.3-70b-versatile"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = 1024
    timeout: float = 30.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
        
        # Tự động chọn model & base_url mặc định theo provider
        default_model = "llama-3.3-70b-versatile" if provider == "groq" else "gpt-4o-mini"
        default_base_url = "https://api.groq.com/openai/v1" if provider == "groq" else None

        model = os.getenv("LLM_MODEL", default_model).strip()
        base_url = os.getenv("LLM_BASE_URL", default_base_url)
        api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        temp_raw = os.getenv("LLM_TEMPERATURE", "0.0")
        max_tok_raw = os.getenv("LLM_MAX_TOKENS")
        timeout_raw = os.getenv("LLM_TIMEOUT", "30.0")

        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=float(temp_raw),
            max_tokens=int(max_tok_raw) if max_tok_raw else None,
            timeout=float(timeout_raw),
        )


class LLMProvider:
    """Wrapper gọn cho LLM: hỗ trợ Groq / OpenAI qua chuẩn OpenAI SDK."""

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

        if not self.config.api_key:
            raise ValueError(
                "Missing LLM API key. Set GROQ_API_KEY / LLM_API_KEY "
                "or pass an explicit config/client."
            )

        # Groq tương thích 100% với OpenAI SDK chỉ cần truyền base_url
        if self.config.provider in ("groq", "openai"):
            from openai import OpenAI

            base_url = self.config.base_url
            if self.config.provider == "groq" and not base_url:
                base_url = "https://api.groq.com/openai/v1"

            raw_client = OpenAI(
                api_key=self.config.api_key,
                base_url=base_url,
                timeout=self.config.timeout,
            )

            class _OpenAICompatibleAdapter:
                def __init__(
                    self,
                    sdk_client: Any,
                    model: str,
                    temperature: float,
                    max_tokens: int | None,
                ) -> None:
                    self._client = sdk_client
                    self._model = model
                    self._temperature = temperature
                    self._max_tokens = max_tokens

                def invoke(self, msgs: list[dict[str, str]], **kwargs: Any) -> str:
                    params: dict[str, Any] = {
                        "model": kwargs.get("model", self._model),
                        "messages": msgs,
                        "temperature": kwargs.get("temperature", self._temperature),
                    }
                    max_tok = kwargs.get("max_tokens", self._max_tokens)
                    if max_tok is not None:
                        params["max_tokens"] = max_tok
                    resp = self._client.chat.completions.create(**params)
                    return resp.choices[0].message.content or ""

            self._client = _OpenAICompatibleAdapter(
                raw_client,
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            return self._client

        raise ValueError(f"Unsupported LLM provider: {self.config.provider}")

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
        client = self._default_client()
        result = client.invoke(built_messages, **kwargs)
        if isinstance(result, str):
            return result
        return getattr(result, "content", str(result))
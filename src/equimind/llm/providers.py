"""Production async LLM client supporting Gemini, OpenAI, Anthropic, and OpenAI-compatible APIs.

Zero fake/mock responses exist in this module. Missing credentials raise LLMNotConfiguredError,
upstream failures retry with exponential backoff before raising LLMProviderError, and invalid
JSON payloads raise LLMValidationError.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from equimind.config import Settings
from equimind.domain.schemas import TokenUsage
from equimind.exceptions import (
    LLMNotConfiguredError,
    LLMProviderError,
    LLMValidationError,
)

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping markdown code fences if present."""
    candidate = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise LLMValidationError(
                "Model response did not contain a valid JSON object."
            ) from None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMValidationError(f"Failed to parse JSON from model response: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMValidationError("Expected a JSON object from the model response.")
    return parsed


@dataclass
class LLMCompletion:
    raw_text: str
    provider: str
    model_name: str
    usage: TokenUsage
    latency_ms: float
    prompt_sha256: str
    raw_response_sha256: str


class LLMClient(Protocol):
    provider_name: str

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        model: str,
        temperature: float = 0.2,
    ) -> tuple[T, LLMCompletion]:
        """Generate a response and strictly validate it against `schema`."""
        ...


class BaseHTTPLLMClient:
    """Shared retry, backoff, hashing, and strict Pydantic schema validation logic."""

    provider_name: str = "base"

    def __init__(
        self,
        *,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._external_client = http_client

    async def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._external_client is not None:
                    resp = await self._external_client.post(
                        url,
                        headers=headers,
                        json=payload,
                        params=params,
                        timeout=self.timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                        resp = await client.post(url, headers=headers, json=payload, params=params)

                if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    retry_after_raw = resp.headers.get("retry-after")
                    delay = 0.6 * (2**attempt)
                    if resp.status_code == 429:
                        delay = 2.0 * (2**attempt)
                    if retry_after_raw:
                        with contextlib.suppress(ValueError):
                            delay = max(delay, min(float(retry_after_raw), 15.0))
                    await asyncio.sleep(min(delay, 15.0))
                    continue

                if resp.status_code >= 400:
                    raise LLMProviderError(
                        f"{self.provider_name} API returned HTTP {resp.status_code}: "
                        f"{resp.text[:400]}"
                    )

                data = resp.json()
                if not isinstance(data, dict):
                    raise LLMProviderError(
                        f"{self.provider_name} returned non-object JSON payload."
                    )
                return data
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    await asyncio.sleep(0.6 * (2**attempt))
                    continue
                raise LLMProviderError(
                    f"{self.provider_name} request failed after {self.max_retries + 1} attempts: {last_error}"
                ) from exc

        raise LLMProviderError(
            f"{self.provider_name} request failed after retries: {last_error or 'unknown error'}"
        )

    async def _call_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        json_schema: dict[str, Any],
    ) -> tuple[str, TokenUsage]:
        raise NotImplementedError

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        model: str,
        temperature: float = 0.2,
    ) -> tuple[T, LLMCompletion]:
        start = time.perf_counter()
        prompt_hash = sha256_text(f"{system_prompt}\n---\n{user_prompt}")
        raw_text, usage = await self._call_raw(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            temperature=temperature,
            json_schema=schema.model_json_schema(),
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        parsed_dict = extract_json_object(raw_text)
        try:
            validated = schema.model_validate(parsed_dict)
        except ValidationError as exc:
            raise LLMValidationError(
                f"{self.provider_name} output failed {schema.__name__} validation: {exc}"
            ) from exc

        completion = LLMCompletion(
            raw_text=raw_text,
            provider=self.provider_name,
            model_name=model,
            usage=usage,
            latency_ms=round(latency_ms, 3),
            prompt_sha256=prompt_hash,
            raw_response_sha256=sha256_text(raw_text),
        )
        return validated, completion


class GeminiClient(BaseHTTPLLMClient):
    """Google Gemini REST API client (generativelanguage.googleapis.com v1beta)."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            http_client=http_client,
        )
        self.api_key = api_key

    async def _call_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        json_schema: dict[str, Any],
    ) -> tuple[str, TokenUsage]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        schema_instruction = (
            f"{system_prompt}\n\nReturn ONLY a valid JSON object matching this JSON Schema:\n"
            f"{json.dumps(json_schema)}"
        )
        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": schema_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        data = await self._post_json(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            payload=payload,
        )
        candidates = data.get("candidates")
        if not candidates or not isinstance(candidates, list):
            raise LLMProviderError("Gemini response missing candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise LLMProviderError("Gemini returned empty candidate text.")

        usage_meta = data.get("usageMetadata", {}) or {}
        usage = TokenUsage(
            prompt_tokens=usage_meta.get("promptTokenCount"),
            completion_tokens=usage_meta.get("candidatesTokenCount"),
            total_tokens=usage_meta.get("totalTokenCount"),
        )
        return text, usage


class OpenAICompatibleClient(BaseHTTPLLMClient):
    """OpenAI Chat Completions client (also works with Ollama, vLLM, LiteLLM, Azure-proxy)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        provider_name: str = "openai",
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            http_client=http_client,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.provider_name = provider_name

    async def _call_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        json_schema: dict[str, Any],
    ) -> tuple[str, TokenUsage]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        schema_instruction = (
            f"{system_prompt}\n\nReturn ONLY a valid JSON object matching this JSON Schema:\n"
            f"{json.dumps(json_schema)}"
        )
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": schema_instruction},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = await self._post_json(url, headers=headers, payload=payload)
        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise LLMProviderError(f"{self.provider_name} response missing choices.")
        message = choices[0].get("message", {})
        text = str(message.get("content", "")).strip()
        if not text:
            raise LLMProviderError(f"{self.provider_name} returned empty message content.")

        usage_raw = data.get("usage", {}) or {}
        usage = TokenUsage(
            prompt_tokens=usage_raw.get("prompt_tokens"),
            completion_tokens=usage_raw.get("completion_tokens"),
            total_tokens=usage_raw.get("total_tokens"),
        )
        return text, usage


class AnthropicClient(BaseHTTPLLMClient):
    """Anthropic Messages API client (api.anthropic.com/v1/messages)."""

    provider_name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            http_client=http_client,
        )
        self.api_key = api_key

    async def _call_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        json_schema: dict[str, Any],
    ) -> tuple[str, TokenUsage]:
        url = "https://api.anthropic.com/v1/messages"
        schema_instruction = (
            f"{system_prompt}\n\nReturn ONLY a valid JSON object matching this JSON Schema:\n"
            f"{json.dumps(json_schema)}"
        )
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 1400,
            "temperature": temperature,
            "system": schema_instruction,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        data = await self._post_json(url, headers=headers, payload=payload)
        content = data.get("content")
        if not content or not isinstance(content, list):
            raise LLMProviderError("Anthropic response missing content blocks.")
        text = "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
        if not text:
            raise LLMProviderError("Anthropic returned empty text content.")

        usage_raw = data.get("usage", {}) or {}
        in_tok = usage_raw.get("input_tokens")
        out_tok = usage_raw.get("output_tokens")
        total = (in_tok + out_tok) if isinstance(in_tok, int) and isinstance(out_tok, int) else None
        usage = TokenUsage(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=total,
        )
        return text, usage


def build_llm_client(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> LLMClient:
    """Instantiate the real configured LLM client or raise LLMNotConfiguredError."""
    provider = settings.llm_provider
    if provider == "gemini":
        if settings.gemini_api_key is None:
            raise LLMNotConfiguredError(
                "EQUIMIND_LLM_PROVIDER=gemini requires GEMINI_API_KEY to be set. "
                "EquiMind does not return fabricated LLM responses."
            )
        return GeminiClient(
            api_key=settings.gemini_api_key.get_secret_value(),
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            http_client=http_client,
        )

    if provider == "openai":
        if settings.openai_api_key is None:
            raise LLMNotConfiguredError(
                "EQUIMIND_LLM_PROVIDER=openai requires OPENAI_API_KEY to be set. "
                "EquiMind does not return fabricated LLM responses."
            )
        return OpenAICompatibleClient(
            base_url="https://api.openai.com/v1",
            api_key=settings.openai_api_key.get_secret_value(),
            provider_name="openai",
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            http_client=http_client,
        )

    if provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise LLMNotConfiguredError(
                "EQUIMIND_LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY to be set. "
                "EquiMind does not return fabricated LLM responses."
            )
        return AnthropicClient(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            http_client=http_client,
        )

    if provider == "openai_compatible":
        base_url = settings.openai_compatible_base_url.strip()
        if not base_url:
            raise LLMNotConfiguredError(
                "EQUIMIND_LLM_PROVIDER=openai_compatible requires OPENAI_COMPATIBLE_BASE_URL."
            )
        api_key = (
            settings.openai_compatible_api_key.get_secret_value()
            if settings.openai_compatible_api_key
            else None
        )
        return OpenAICompatibleClient(
            base_url=base_url,
            api_key=api_key,
            provider_name="openai_compatible",
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            http_client=http_client,
        )

    raise LLMNotConfiguredError(f"Unsupported LLM provider: {provider}")

"""Resilient async OpenAI-compatible LLM client with concurrency limiting and retries."""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any

import httpx
from pydantic import BaseModel

from .settings import ModelSettings

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class LLMClientError(RuntimeError):
    """Raised when an LLM API call fails after exhausting retries or hits a non-retryable error."""

    def __init__(self, message: str, *, status_code: int | None = None, attempts: int = 1) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempts = attempts


class LLMResponse(BaseModel):
    """Structured result of a single chat completion call for downstream parsing and eval logging."""

    profile: str
    model: str
    content: str
    parsed_json: dict[str, Any] | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float
    attempts: int


class LLMClient:
    """Async OpenAI-compatible client with Semaphore concurrency control and exponential backoff."""

    def __init__(
        self,
        settings: ModelSettings,
        *,
        max_concurrency: int | None = None,
        base_retry_delay: float = 1.0,
        max_retry_delay: float = 20.0,
    ) -> None:
        self.settings = settings
        limit = max_concurrency if max_concurrency is not None else settings.max_concurrency
        self._semaphore = asyncio.Semaphore(limit)
        self._base_retry_delay = base_retry_delay
        self._max_retry_delay = max_retry_delay
        self._client: httpx.AsyncClient | None = None

    @property
    def max_concurrency(self) -> int:
        return self._semaphore._value  # noqa: SLF001

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            base_url = str(self.settings.base_url).rstrip("/")
            self._client = httpx.AsyncClient(
                base_url=base_url,
                headers={
                    "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(self.settings.timeout_seconds),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> LLMClient:
        self._get_client()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def _compute_backoff(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed > 0:
                    return min(parsed, self._max_retry_delay)
            except ValueError:
                pass
        exponential = self._base_retry_delay * (2**attempt)
        jitter = random.uniform(0.0, 0.5)
        return min(exponential + jitter, self._max_retry_delay)

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request under semaphore control with exponential backoff retry."""
        payload: dict[str, Any] = {
            "model": self.settings.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if extra_body:
            payload.update(extra_body)

        client = self._get_client()
        max_attempts = self.settings.max_retries + 1
        last_error: Exception | None = None
        last_status: int | None = None

        async with self._semaphore:
            started_at = time.perf_counter()
            for attempt in range(max_attempts):
                try:
                    response = await client.post("/chat/completions", json=payload)
                except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                    last_error = exc
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(self._compute_backoff(attempt))
                        continue
                    raise LLMClientError(
                        f"Network/timeout error after {attempt + 1} attempts: {exc}",
                        attempts=attempt + 1,
                    ) from exc

                last_status = response.status_code
                if response.status_code in RETRYABLE_STATUS_CODES:
                    if attempt + 1 < max_attempts:
                        delay = self._compute_backoff(attempt, response.headers.get("Retry-After"))
                        await asyncio.sleep(delay)
                        continue
                    raise LLMClientError(
                        f"HTTP {response.status_code} after {attempt + 1} attempts: {response.text[:300]}",
                        status_code=response.status_code,
                        attempts=attempt + 1,
                    )

                if response.status_code >= 400:
                    raise LLMClientError(
                        f"Non-retryable HTTP {response.status_code}: {response.text[:300]}",
                        status_code=response.status_code,
                        attempts=attempt + 1,
                    )

                data = response.json()
                latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}

                parsed_json: dict[str, Any] | None = None
                if json_mode:
                    try:
                        parsed = json.loads(content)
                        if isinstance(parsed, dict):
                            parsed_json = parsed
                    except json.JSONDecodeError:
                        parsed_json = None

                return LLMResponse(
                    profile=self.settings.profile,
                    model=data.get("model", self.settings.model_name),
                    content=content,
                    parsed_json=parsed_json,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    total_tokens=int(usage.get("total_tokens", 0)),
                    latency_ms=latency_ms,
                    attempts=attempt + 1,
                )

        raise LLMClientError(
            f"Request failed after {max_attempts} attempts: {last_error}",
            status_code=last_status,
            attempts=max_attempts,
        )

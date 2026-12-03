"""Groq upstream provider adapter supporting standard and SSE streaming chat."""

from collections.abc import AsyncIterator
import time

import httpx

from gateway.providers.base import BaseProvider, ProviderError, ProviderResult
from gateway.schemas import ChatCompletionRequest

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class GroqAdapter(BaseProvider):
    """Async httpx adapter for Groq's OpenAI-compatible chat completions API."""

    name = "groq"

    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        self._api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=GROQ_BASE_URL,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    def _build_payload(
        self,
        request: ChatCompletionRequest,
        model: str,
        stream: bool,
    ) -> dict:
        """Convert ChatCompletionRequest to a Groq JSON payload."""
        payload: dict = {
            "model": model,
            "messages": [
                m.model_dump(exclude_none=True) for m in request.messages
            ],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": stream,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.stop is not None:
            payload["stop"] = request.stop
        return payload

    def _raise_for_status(self, response: httpx.Response, body: str = "") -> None:
        """Raise a normalized ProviderError for non-2xx responses."""
        if response.status_code < 400:
            return
        detail = body or response.text
        raise ProviderError(
            provider=self.name,
            message=detail[:300],
            status_code=response.status_code,
            retryable=response.status_code in RETRYABLE_STATUS_CODES,
        )

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        model: str,
    ) -> ProviderResult:
        """Execute a non-streaming chat completion request against Groq."""
        if not self._api_key:
            raise ProviderError(
                provider=self.name,
                message="GROQ_API_KEY is not configured.",
                status_code=500,
                retryable=False,
            )

        payload = self._build_payload(request, model=model, stream=False)
        start = time.perf_counter()

        try:
            response = await self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Request timed out: {exc}",
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Network error: {exc}",
                status_code=502,
                retryable=True,
            ) from exc

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        self._raise_for_status(response)

        data = response.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return ProviderResult(
            content=choice["message"]["content"] or "",
            model=data.get("model", model),
            provider=self.name,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
            latency_ms=latency_ms,
        )

    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        model: str,
    ) -> AsyncIterator[str]:
        """Stream OpenAI-compatible SSE chunks from Groq."""
        if not self._api_key:
            raise ProviderError(
                provider=self.name,
                message="GROQ_API_KEY is not configured.",
                status_code=500,
                retryable=False,
            )

        payload = self._build_payload(request, model=model, stream=True)

        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=payload
            ) as response:
                if response.status_code >= 400:
                    raw = (await response.aread()).decode("utf-8", errors="replace")
                    self._raise_for_status(response, body=raw)

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        yield f"{line}\n\n"
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Stream timed out: {exc}",
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Stream network error: {exc}",
                status_code=502,
                retryable=True,
            ) from exc

    async def aclose(self) -> None:
        """Close the underlying httpx AsyncClient."""
        await self._client.aclose()

"""Google Gemini upstream provider adapter supporting standard and SSE streaming chat."""

from collections.abc import AsyncIterator
import json
import time
from uuid import uuid4

import httpx

from gateway.providers.base import BaseProvider, ProviderError, ProviderResult
from gateway.schemas import ChatCompletionRequest

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class GeminiAdapter(BaseProvider):
    """Async httpx adapter for Google Gemini generateContent & streamGenerateContent."""

    name = "gemini"

    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        self._api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=GEMINI_BASE_URL,
            timeout=timeout,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
        )

    def _build_payload(self, request: ChatCompletionRequest) -> dict:
        """Translate OpenAI ChatCompletionRequest into Gemini generateContent JSON."""
        system_parts: list[dict[str, str]] = []
        contents: list[dict] = []

        for msg in request.messages:
            if msg.role == "system":
                system_parts.append({"text": msg.content})
            else:
                gemini_role = "model" if msg.role == "assistant" else "user"
                contents.append(
                    {
                        "role": gemini_role,
                        "parts": [{"text": msg.content}],
                    }
                )

        generation_config: dict = {
            "temperature": request.temperature,
            "topP": request.top_p,
        }
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens
        if request.stop is not None:
            generation_config["stopSequences"] = (
                [request.stop] if isinstance(request.stop, str) else request.stop
            )

        payload: dict = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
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

    @staticmethod
    def _map_finish_reason(reason: str | None) -> str:
        """Map Gemini finishReason values to OpenAI finish_reason strings."""
        mapping = {
            "STOP": "stop",
            "MAX_TOKENS": "length",
            "SAFETY": "content_filter",
            "RECITATION": "content_filter",
        }
        return mapping.get(reason or "", "stop")

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        model: str,
    ) -> ProviderResult:
        """Execute a non-streaming chat completion request against Gemini."""
        if not self._api_key:
            raise ProviderError(
                provider=self.name,
                message="GEMINI_API_KEY is not configured.",
                status_code=500,
                retryable=False,
            )

        payload = self._build_payload(request)
        endpoint = f"/models/{model}:generateContent"
        start = time.perf_counter()

        try:
            response = await self._client.post(endpoint, json=payload)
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
        candidates = data.get("candidates", [])
        if not candidates:
            raise ProviderError(
                provider=self.name,
                message="Gemini returned no completion candidates.",
                status_code=502,
                retryable=True,
            )

        candidate = candidates[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata", {})

        prompt_tokens = usage.get("promptTokenCount", 0)
        completion_tokens = usage.get("candidatesTokenCount", 0)
        total_tokens = usage.get("totalTokenCount", prompt_tokens + completion_tokens)

        return ProviderResult(
            content=text,
            model=model,
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=self._map_finish_reason(candidate.get("finishReason")),
            latency_ms=latency_ms,
        )

    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        model: str,
    ) -> AsyncIterator[str]:
        """Stream Gemini SSE chunks translated into OpenAI chat.completion.chunk format."""
        if not self._api_key:
            raise ProviderError(
                provider=self.name,
                message="GEMINI_API_KEY is not configured.",
                status_code=500,
                retryable=False,
            )

        payload = self._build_payload(request)
        endpoint = f"/models/{model}:streamGenerateContent"
        chunk_id = f"chatcmpl-{uuid4().hex[:24]}"
        created = int(time.time())

        try:
            async with self._client.stream(
                "POST", endpoint, params={"alt": "sse"}, json=payload
            ) as response:
                if response.status_code >= 400:
                    raw = (await response.aread()).decode("utf-8", errors="replace")
                    self._raise_for_status(response, body=raw)

                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_json = line[len("data:") :].strip()
                    if not raw_json:
                        continue

                    data = json.loads(raw_json)
                    candidates = data.get("candidates", [])
                    if not candidates:
                        continue

                    candidate = candidates[0]
                    parts = candidate.get("content", {}).get("parts", [])
                    delta_text = "".join(p.get("text", "") for p in parts)
                    finish_reason = candidate.get("finishReason")

                    openai_chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": delta_text} if delta_text else {},
                                "finish_reason": (
                                    self._map_finish_reason(finish_reason)
                                    if finish_reason
                                    else None
                                ),
                            }
                        ],
                    }
                    yield f"data: {json.dumps(openai_chunk)}\n\n"

            yield "data: [DONE]\n\n"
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

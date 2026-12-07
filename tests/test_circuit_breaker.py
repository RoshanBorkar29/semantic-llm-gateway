"""Unit tests for 3-state CircuitBreaker and cross-provider fallback."""

import time

import pytest

from gateway.providers.base import BaseProvider, ProviderError, ProviderResult
from gateway.resilience import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
    execute_with_fallback,
)
from gateway.router import RouteTarget
from gateway.schemas import ChatCompletionRequest, ChatMessage


class _StubProvider(BaseProvider):
    """Test double for BaseProvider."""

    def __init__(self, name: str, exc: ProviderError | None = None) -> None:
        self.name = name
        self._exc = exc
        self.calls = 0

    async def chat_completion(
        self, request: ChatCompletionRequest, model: str
    ) -> ProviderResult:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return ProviderResult(
            content=f"ok from {self.name}",
            model=model,
            provider=self.name,
            prompt_tokens=5,
            completion_tokens=3,
            total_tokens=8,
        )

    def stream_chat_completion(self, request: ChatCompletionRequest, model: str):
        raise NotImplementedError


def _sample_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="hello")],
    )


def test_circuit_breaker_trips_open_and_recovers_via_half_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Breaker transitions CLOSED -> OPEN -> HALF_OPEN -> CLOSED."""
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    cb = CircuitBreaker("groq", failure_threshold=2, recovery_timeout=30.0)
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True

    cb.record_failure()
    assert cb.state == CircuitState.CLOSED

    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    # Advance past recovery_timeout -> HALF_OPEN allows a single probe
    now = 131.0
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True
    assert cb.allow_request() is False  # Second concurrent probe blocked

    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True


def test_circuit_breaker_reopens_on_failed_half_open_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed probe in HALF_OPEN immediately reopens the circuit."""
    now = 50.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    cb = CircuitBreaker("groq", failure_threshold=1, recovery_timeout=10.0)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    now = 61.0
    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_execute_with_fallback_skips_open_circuit_and_falls_back() -> None:
    """Retryable failure trips primary breaker and falls back to secondary."""
    registry = CircuitBreakerRegistry(failure_threshold=1, recovery_timeout=60.0)
    groq = _StubProvider(
        "groq",
        exc=ProviderError("groq", "upstream down", status_code=503, retryable=True),
    )
    gemini = _StubProvider("gemini")
    providers = {"groq": groq, "gemini": gemini}
    targets = [
        RouteTarget(provider="groq", model="llama-3.1-8b-instant"),
        RouteTarget(provider="gemini", model="gemini-2.5-flash"),
    ]

    # First call: groq fails -> trips OPEN, falls back to gemini
    exec_1 = await execute_with_fallback(
        _sample_request(), targets, providers, registry=registry
    )
    assert exec_1.result.provider == "gemini"
    assert exec_1.fallback_used is True
    assert groq.calls == 1
    assert gemini.calls == 1
    assert registry.get("groq").state == CircuitState.OPEN

    # Second call: groq is OPEN -> skipped in 0ms, groq.calls stays 1
    exec_2 = await execute_with_fallback(
        _sample_request(), targets, providers, registry=registry
    )
    assert exec_2.result.provider == "gemini"
    assert exec_2.fallback_used is True
    assert groq.calls == 1
    assert gemini.calls == 2


@pytest.mark.asyncio
async def test_execute_with_fallback_does_not_trip_on_non_retryable() -> None:
    """Non-retryable ProviderError (e.g., 400) re-raises without fallback."""
    registry = CircuitBreakerRegistry(failure_threshold=1, recovery_timeout=60.0)
    groq = _StubProvider(
        "groq",
        exc=ProviderError("groq", "bad request", status_code=400, retryable=False),
    )
    gemini = _StubProvider("gemini")
    targets = [
        RouteTarget(provider="groq", model="llama-3.1-8b-instant"),
        RouteTarget(provider="gemini", model="gemini-2.5-flash"),
    ]

    with pytest.raises(ProviderError) as exc_info:
        await execute_with_fallback(
            _sample_request(),
            targets,
            {"groq": groq, "gemini": gemini},
            registry=registry,
        )

    assert exc_info.value.status_code == 400
    assert gemini.calls == 0
    assert registry.get("groq").state == CircuitState.CLOSED

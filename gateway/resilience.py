"""3-state Circuit Breaker and automatic cross-provider fallback runner."""

from dataclasses import dataclass
from enum import Enum
import logging
import time

from gateway.providers.base import BaseProvider, ProviderError, ProviderResult
from gateway.router import RouteTarget
from gateway.schemas import ChatCompletionRequest

logger = logging.getLogger("gateway.resilience")


class CircuitState(str, Enum):
    """States of a per-provider circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Per-provider 3-state circuit breaker using monotonic time."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at = 0.0
        self._half_open_in_flight = False

    @property
    def state(self) -> CircuitState:
        """Return current circuit state, advancing OPEN -> HALF_OPEN after cooldown."""
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._opened_at >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_in_flight = False
                logger.info("Circuit [%s] transitioned OPEN -> HALF_OPEN", self.name)
        return self._state

    def allow_request(self) -> bool:
        """Return True if a request should be attempted against this provider."""
        current = self.state
        if current == CircuitState.CLOSED:
            return True
        if current == CircuitState.OPEN:
            return False
        # HALF_OPEN: allow a single probe request at a time
        if not self._half_open_in_flight:
            self._half_open_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        if self._state != CircuitState.CLOSED:
            logger.info("Circuit [%s] transitioned %s -> CLOSED", self.name, self._state.value)
        self._failure_count = 0
        self._half_open_in_flight = False
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Record a retryable failure and trip to OPEN if threshold is reached."""
        self._half_open_in_flight = False

        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()
            logger.warning("Circuit [%s] probe failed: HALF_OPEN -> OPEN", self.name)
            return

        self._failure_count += 1
        if self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()
            logger.warning(
                "Circuit [%s] tripped CLOSED -> OPEN after %d failures",
                self.name,
                self._failure_count,
            )


class CircuitBreakerRegistry:
    """Registry managing one CircuitBreaker instance per upstream provider."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, provider: str) -> CircuitBreaker:
        """Get or create the CircuitBreaker for `provider`."""
        breaker = self._breakers.get(provider)
        if breaker is None:
            breaker = CircuitBreaker(
                name=provider,
                failure_threshold=self._failure_threshold,
                recovery_timeout=self._recovery_timeout,
            )
            self._breakers[provider] = breaker
        return breaker

    def status(self) -> dict[str, str]:
        """Return current state of all tracked provider circuits."""
        return {name: cb.state.value for name, cb in self._breakers.items()}


circuit_registry = CircuitBreakerRegistry()


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Outcome of running a request through the fallback chain."""

    result: ProviderResult
    fallback_used: bool


async def execute_with_fallback(
    request: ChatCompletionRequest,
    targets: list[RouteTarget],
    providers: dict[str, BaseProvider],
    registry: CircuitBreakerRegistry = circuit_registry,
) -> ExecutionResult:
    """Try ordered RouteTargets, skipping OPEN circuits and failing over on retryable errors."""
    last_error: ProviderError | None = None
    skipped_any = False

    for index, target in enumerate(targets):
        adapter = providers.get(target.provider)
        if adapter is None:
            skipped_any = True
            continue

        breaker = registry.get(target.provider)
        if not breaker.allow_request():
            logger.warning(
                "Skipping provider '%s' (circuit OPEN); trying fallback",
                target.provider,
            )
            skipped_any = True
            continue

        try:
            result = await adapter.chat_completion(request, model=target.model)
            breaker.record_success()
            return ExecutionResult(
                result=result,
                fallback_used=(index > 0 or skipped_any),
            )
        except ProviderError as exc:
            if not exc.retryable:
                raise
            breaker.record_failure()
            last_error = exc
            logger.warning(
                "Provider '%s' (%s) failed with retryable error (%s); trying next target",
                target.provider,
                target.model,
                exc.status_code,
            )

    if last_error is not None:
        raise last_error

    raise ProviderError(
        provider="gateway",
        message="All upstream providers are unavailable (circuits OPEN).",
        status_code=503,
        retryable=True,
    )
 
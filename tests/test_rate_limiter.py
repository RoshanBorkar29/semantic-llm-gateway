"""Unit tests for TokenBucket and RateLimiter."""

import time

from fastapi import HTTPException
import pytest

from gateway.auth import RateLimiter, TokenBucket


def test_token_bucket_allows_burst_and_rejects_excess() -> None:
    """Bucket allows up to capacity tokens, then rejects with positive retry_after."""
    bucket = TokenBucket(capacity=3, refill_rate_per_sec=1.0)

    assert bucket.consume(1.0) == (True, 0.0)
    assert bucket.consume(1.0) == (True, 0.0)
    assert bucket.consume(1.0) == (True, 0.0)

    allowed, retry_after = bucket.consume(1.0)
    assert allowed is False
    assert 0.0 < retry_after <= 1.0


def test_token_bucket_refills_over_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bucket refills tokens proportionally to elapsed monotonic time."""
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    bucket = TokenBucket(capacity=5, refill_rate_per_sec=2.0)
    assert bucket.consume(5.0)[0] is True
    assert bucket.consume(1.0)[0] is False

    # Advance clock by 1.5 seconds -> refills 3.0 tokens
    now = 101.5
    assert bucket.consume(3.0) == (True, 0.0)
    assert bucket.consume(1.0)[0] is False


@pytest.mark.asyncio
async def test_rate_limiter_enforces_rpm_limit() -> None:
    """RateLimiter raises HTTP 429 with Retry-After when RPM is exhausted."""
    limiter = RateLimiter()

    await limiter.check_and_consume(
        key_id="key-rpm",
        rpm_limit=2,
        tpm_limit=10000,
        estimated_tokens=10,
    )
    await limiter.check_and_consume(
        key_id="key-rpm",
        rpm_limit=2,
        tpm_limit=10000,
        estimated_tokens=10,
    )

    with pytest.raises(HTTPException) as exc_info:
        await limiter.check_and_consume(
            key_id="key-rpm",
            rpm_limit=2,
            tpm_limit=10000,
            estimated_tokens=10,
        )

    assert exc_info.value.status_code == 429
    assert "RPM" in exc_info.value.detail
    assert int(exc_info.value.headers["Retry-After"]) >= 1


@pytest.mark.asyncio
async def test_rate_limiter_enforces_tpm_limit() -> None:
    """RateLimiter raises HTTP 429 with Retry-After when TPM is exhausted."""
    limiter = RateLimiter()

    await limiter.check_and_consume(
        key_id="key-tpm",
        rpm_limit=100,
        tpm_limit=50,
        estimated_tokens=40,
    )

    with pytest.raises(HTTPException) as exc_info:
        await limiter.check_and_consume(
            key_id="key-tpm",
            rpm_limit=100,
            tpm_limit=50,
            estimated_tokens=20,
        )

    assert exc_info.value.status_code == 429
    assert "TPM" in exc_info.value.detail
    assert int(exc_info.value.headers["Retry-After"]) >= 1

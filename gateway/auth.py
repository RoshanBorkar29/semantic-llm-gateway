"""Virtual key authentication and per-key Token-Bucket rate limiting."""

import asyncio
from dataclasses import dataclass
import hashlib
import math
import time
from uuid import UUID

from fastapi import Header, HTTPException, status

from gateway.database import get_pool


@dataclass(frozen=True, slots=True)
class VirtualKeyRecord:
    """Authenticated virtual key metadata loaded from PostgreSQL."""

    id: UUID
    name: str
    rpm_limit: int
    tpm_limit: int
    monthly_budget_usd: float | None


def hash_virtual_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of a raw virtual API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class TokenBucket:
    """Classic continuous-refill token bucket for rate limiting."""

    def __init__(self, capacity: float, refill_rate_per_sec: float) -> None:
        self.capacity = float(capacity)
        self.refill_rate_per_sec = float(refill_rate_per_sec)
        self.tokens = float(capacity)
        self.last_refill = time.monotonic()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(
            self.capacity,
            self.tokens + elapsed * self.refill_rate_per_sec,
        )
        self.last_refill = now

    def consume(self, amount: float = 1.0) -> tuple[bool, float]:
        """Attempt to consume `amount` tokens.

        Returns `(allowed, retry_after_seconds)`.
        """
        now = time.monotonic()
        self._refill(now)

        if self.tokens >= amount:
            self.tokens -= amount
            return True, 0.0

        deficit = amount - self.tokens
        if self.refill_rate_per_sec <= 0:
            return False, 60.0
        retry_after = deficit / self.refill_rate_per_sec
        return False, retry_after


class RateLimiter:
    """In-memory per-virtual-key RPM and TPM token-bucket limiter."""

    def __init__(self) -> None:
        self._rpm_buckets: dict[str, TokenBucket] = {}
        self._tpm_buckets: dict[str, TokenBucket] = {}
        self._lock = asyncio.Lock()

    def _get_or_create_buckets(
        self,
        key_id: str,
        rpm_limit: int,
        tpm_limit: int,
    ) -> tuple[TokenBucket, TokenBucket]:
        rpm_bucket = self._rpm_buckets.get(key_id)
        if rpm_bucket is None or rpm_bucket.capacity != float(rpm_limit):
            rpm_bucket = TokenBucket(
                capacity=float(rpm_limit),
                refill_rate_per_sec=rpm_limit / 60.0,
            )
            self._rpm_buckets[key_id] = rpm_bucket

        tpm_bucket = self._tpm_buckets.get(key_id)
        if tpm_bucket is None or tpm_bucket.capacity != float(tpm_limit):
            tpm_bucket = TokenBucket(
                capacity=float(tpm_limit),
                refill_rate_per_sec=tpm_limit / 60.0,
            )
            self._tpm_buckets[key_id] = tpm_bucket

        return rpm_bucket, tpm_bucket

    async def check_and_consume(
        self,
        key_id: str,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int = 1,
    ) -> None:
        """Enforce RPM and TPM limits, raising HTTP 429 if throttled."""
        async with self._lock:
            rpm_bucket, tpm_bucket = self._get_or_create_buckets(
                key_id=key_id,
                rpm_limit=rpm_limit,
                tpm_limit=tpm_limit,
            )

            rpm_ok, rpm_retry = rpm_bucket.consume(1.0)
            if not rpm_ok:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="RPM rate limit exceeded.",
                    headers={"Retry-After": str(max(1, math.ceil(rpm_retry)))},
                )

            token_cost = float(min(max(estimated_tokens, 1), tpm_limit))
            tpm_ok, tpm_retry = tpm_bucket.consume(token_cost)
            if not tpm_ok:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="TPM rate limit exceeded.",
                    headers={"Retry-After": str(max(1, math.ceil(tpm_retry)))},
                )


rate_limiter = RateLimiter()


async def authenticate_request(
    authorization: str | None = Header(default=None),
) -> VirtualKeyRecord:
    """Validate Bearer virtual key against PostgreSQL `virtual_keys` table."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header. Expected 'Bearer <key>'.",
        )

    raw_key = authorization.removeprefix("Bearer ").strip()
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Empty API key.",
        )

    key_hash = hash_virtual_key(raw_key)
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id, name, rpm_limit, tpm_limit, monthly_budget_usd
            FROM virtual_keys
            WHERE key_hash = $1 AND is_active = TRUE
            """,
            key_hash,
        )

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive virtual API key.",
        )

    return VirtualKeyRecord(
        id=row["id"],
        name=row["name"],
        rpm_limit=row["rpm_limit"],
        tpm_limit=row["tpm_limit"],
        monthly_budget_usd=(
            float(row["monthly_budget_usd"])
            if row["monthly_budget_usd"] is not None
            else None
        ),
    )

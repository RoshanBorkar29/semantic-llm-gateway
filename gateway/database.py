"""Async PostgreSQL connection pool and pgvector codec registration."""

import asyncpg
from pgvector.asyncpg import register_vector

from gateway.config import get_settings

_pool: asyncpg.Pool | None = None


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Register pgvector type codecs on each newly created pool connection."""
    await register_vector(conn)


async def init_pool(min_size: int = 2, max_size: int = 10) -> asyncpg.Pool:
    """Initialize the global asyncpg connection pool."""
    global _pool
    if _pool is not None:
        return _pool

    settings = get_settings()
    _pool = await asyncpg.create_pool(
        dsn=settings.database_url,
        min_size=min_size,
        max_size=max_size,
        init=_init_connection,
    )
    return _pool


async def close_pool() -> None:
    """Close the global asyncpg connection pool on shutdown."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def get_pool() -> asyncpg.Pool:
    """Return the active connection pool or raise if uninitialized."""
    if _pool is None:
        raise RuntimeError("Database pool is not initialized. Call init_pool() first.")
    return _pool


async def check_db_health() -> bool:
    """Verify database connectivity with a lightweight query."""
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            result = await conn.fetchval("SELECT 1")
            return result == 1
    except Exception:
        return False
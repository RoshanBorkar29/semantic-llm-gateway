"""Unit tests for two-tier semantic cache normalization, hashing, and lookup."""

from contextlib import asynccontextmanager
import json
from uuid import uuid4

import pytest

from gateway import cache as cache_module
from gateway.cache import SemanticCache, compute_prompt_hash, normalize_messages
from gateway.schemas import ChatMessage


class _FakeConn:
    """Minimal asyncpg connection mock for SemanticCache unit tests."""

    def __init__(self, l1_row=None, l2_row=None) -> None:
        self._l1_row = l1_row
        self._l2_row = l2_row
        self.executed: list[tuple[str, tuple]] = []

    async def fetchrow(self, query: str, *args):
        if "WHERE prompt_hash" in query:
            return self._l1_row
        if "ORDER BY embedding" in query:
            return self._l2_row
        return None

    async def execute(self, query: str, *args) -> None:
        self.executed.append((query, args))


class _FakePool:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self._conn


def test_normalize_messages_collapses_whitespace() -> None:
    """Normalization collapses repeated spaces/newlines across chat messages."""
    msgs = [
        ChatMessage(role="system", content="  You   are   helpful.  "),
        ChatMessage(role="user", content="What   is\n\n2+2?"),
    ]
    assert normalize_messages(msgs) == (
        "system: You are helpful.\nuser: What is 2+2?"
    )


def test_compute_prompt_hash_is_deterministic_and_model_scoped() -> None:
    """Prompt hash is deterministic and differs across models."""
    h1 = compute_prompt_hash("user: hello", "llama-3.1-8b-instant")
    h2 = compute_prompt_hash("user: hello", "llama-3.1-8b-instant")
    h3 = compute_prompt_hash("user: hello", "gemini-2.5-flash")

    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64


@pytest.mark.asyncio
async def test_semantic_cache_lookup_l1_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    """L1 exact match returns HIT_L1 with similarity 1.0 and increments hit_count."""
    cache_id = uuid4()
    payload = {"id": "chatcmpl-1", "choices": [{"message": {"content": "4"}}]}
    fake_conn = _FakeConn(
        l1_row={"id": cache_id, "response_payload": json.dumps(payload)}
    )
    monkeypatch.setattr(cache_module, "get_pool", lambda: _FakePool(fake_conn))

    cache = SemanticCache()
    hit = await cache.lookup(
        [ChatMessage(role="user", content="What is 2+2?")],
        model="auto",
    )

    assert hit is not None
    assert hit.tier == "HIT_L1"
    assert hit.similarity_score == 1.0
    assert hit.response_payload == payload
    assert len(fake_conn.executed) == 1
    assert "hit_count = hit_count + 1" in fake_conn.executed[0][0]


@pytest.mark.asyncio
async def test_semantic_cache_lookup_l2_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L2 returns HIT_L2 when similarity >= threshold, and None when below."""
    cache_id = uuid4()
    payload = {"id": "chatcmpl-2", "choices": [{"message": {"content": "Hi!"}}]}
    monkeypatch.setattr(cache_module, "embed_text", lambda text, name=None: [0.1] * 384)

    # Above threshold (0.96 >= 0.94) -> HIT_L2
    hit_conn = _FakeConn(
        l1_row=None,
        l2_row={"id": cache_id, "response_payload": payload, "similarity": 0.96},
    )
    monkeypatch.setattr(cache_module, "get_pool", lambda: _FakePool(hit_conn))
    cache = SemanticCache()
    hit = await cache.lookup(
        [ChatMessage(role="user", content="Hello there")],
        model="auto",
        similarity_threshold=0.94,
    )
    assert hit is not None
    assert hit.tier == "HIT_L2"
    assert hit.similarity_score == 0.96

    # Below threshold (0.85 < 0.94) -> None
    miss_conn = _FakeConn(
        l1_row=None,
        l2_row={"id": cache_id, "response_payload": payload, "similarity": 0.85},
    )
    monkeypatch.setattr(cache_module, "get_pool", lambda: _FakePool(miss_conn))
    miss = await cache.lookup(
        [ChatMessage(role="user", content="Completely different")],
        model="auto",
        similarity_threshold=0.94,
    )
    assert miss is None

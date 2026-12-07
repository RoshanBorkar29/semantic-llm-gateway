"""Two-tier semantic cache: L1 SHA-256 exact match + L2 pgvector cosine search."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
from typing import Literal
from uuid import UUID

from sentence_transformers import SentenceTransformer

from gateway.config import get_settings
from gateway.database import get_pool
from gateway.schemas import ChatMessage


@dataclass(frozen=True, slots=True)
class CacheHit:
    """Result returned when a prompt matches L1 or L2 cache."""

    cache_id: UUID
    tier: Literal["HIT_L1", "HIT_L2"]
    response_payload: dict
    similarity_score: float


def normalize_messages(messages: list[ChatMessage]) -> str:
    """Normalize chat messages into a canonical string for hashing and embedding."""
    lines = [
        f"{msg.role}: {' '.join(msg.content.split())}"
        for msg in messages
    ]
    return "\n".join(lines)


def compute_prompt_hash(normalized_prompt: str, model: str) -> str:
    """Compute a deterministic SHA-256 key scoped by model and normalized prompt."""
    key_material = f"{model}::{normalized_prompt}"
    return hashlib.sha256(key_material.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _get_embedder(model_name: str) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model in memory."""
    return SentenceTransformer(model_name)


def embed_text(text: str, model_name: str | None = None) -> list[float]:
    """Generate a normalized 384-dim embedding vector for `text`."""
    name = model_name or get_settings().embedding_model
    model = _get_embedder(name)
    vector = model.encode(text, normalize_embeddings=True)
    return vector.tolist()


class SemanticCache:
    """Two-tier cache backed by PostgreSQL and pgvector HNSW index."""

    async def lookup(
        self,
        messages: list[ChatMessage],
        model: str,
        similarity_threshold: float | None = None,
    ) -> CacheHit | None:
        """Check L1 exact hash first, then L2 pgvector cosine similarity."""
        settings = get_settings()
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.default_similarity_threshold
        )

        normalized_prompt = normalize_messages(messages)
        prompt_hash = compute_prompt_hash(normalized_prompt, model)
        pool = get_pool()

        async with pool.acquire() as conn:
            # --- L1: Exact SHA-256 match ---
            l1_row = await conn.fetchrow(
                """
                SELECT id, response_payload
                FROM semantic_cache
                WHERE prompt_hash = $1
                  AND (expires_at IS NULL OR expires_at > NOW())
                """,
                prompt_hash,
            )
            if l1_row is not None:
                await conn.execute(
                    "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = $1",
                    l1_row["id"],
                )
                payload = l1_row["response_payload"]
                if isinstance(payload, str):
                    payload = json.loads(payload)
                return CacheHit(
                    cache_id=l1_row["id"],
                    tier="HIT_L1",
                    response_payload=payload,
                    similarity_score=1.0,
                )

            # --- L2: Semantic pgvector cosine similarity search ---
            query_vector = await asyncio.to_thread(
                embed_text, normalized_prompt, settings.embedding_model
            )
            l2_row = await conn.fetchrow(
                """
                SELECT id,
                       response_payload,
                       1 - (embedding <=> $1) AS similarity
                FROM semantic_cache
                WHERE model = $2
                  AND (expires_at IS NULL OR expires_at > NOW())
                ORDER BY embedding <=> $1
                LIMIT 1
                """,
                query_vector,
                model,
            )
            if l2_row is not None:
                similarity = float(l2_row["similarity"])
                if similarity >= threshold:
                    await conn.execute(
                        "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = $1",
                        l2_row["id"],
                    )
                    payload = l2_row["response_payload"]
                    if isinstance(payload, str):
                        payload = json.loads(payload)
                    return CacheHit(
                        cache_id=l2_row["id"],
                        tier="HIT_L2",
                        response_payload=payload,
                        similarity_score=round(similarity, 4),
                    )

        return None

    async def store(
        self,
        messages: list[ChatMessage],
        model: str,
        response_payload: dict,
        ttl_seconds: int | None = None,
    ) -> None:
        """Persist a new prompt, embedding, and response in `semantic_cache`."""
        settings = get_settings()
        ttl = ttl_seconds if ttl_seconds is not None else settings.cache_ttl_seconds
        expires_at = (
            datetime.now(timezone.utc) + timedelta(seconds=ttl)
            if ttl > 0
            else None
        )

        normalized_prompt = normalize_messages(messages)
        prompt_hash = compute_prompt_hash(normalized_prompt, model)
        embedding = await asyncio.to_thread(
            embed_text, normalized_prompt, settings.embedding_model
        )
        payload_json = json.dumps(response_payload)

        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO semantic_cache (
                    prompt_hash,
                    model,
                    prompt_text,
                    embedding,
                    response_payload,
                    expires_at
                )
                VALUES ($1, $2, $3, $4, $5::jsonb, $6)
                ON CONFLICT (prompt_hash) DO UPDATE SET
                    response_payload = EXCLUDED.response_payload,
                    embedding = EXCLUDED.embedding,
                    expires_at = EXCLUDED.expires_at
                """,
                prompt_hash,
                model,
                normalized_prompt,
                embedding,
                payload_json,
                expires_at,
            )


semantic_cache = SemanticCache()
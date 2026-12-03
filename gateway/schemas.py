"""OpenAI-compatible request/response Pydantic models and gateway schemas."""

import time
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """Single message in a chat conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request body."""

    model_config = ConfigDict(extra="ignore")

    model: str = "auto"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    stream: bool = False
    stop: str | list[str] | None = None


class UsageInfo(BaseModel):
    """Token usage statistics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    """Single completion choice returned by the model."""

    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"


class GatewayMetadata(BaseModel):
    """Gateway-specific routing, caching, and cost telemetry."""

    cache_status: Literal["HIT_L1", "HIT_L2", "MISS"] = "MISS"
    routed_model: str
    provider: str
    similarity_score: float | None = None
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    fallback_used: bool = False


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible /v1/chat/completions response body."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid4().hex[:24]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)
    gateway_meta: GatewayMetadata | None = None


class HealthResponse(BaseModel):
    """Health check response for GET /health."""

    status: Literal["ok", "degraded"]
    database: bool
    version: str = "0.1.0"
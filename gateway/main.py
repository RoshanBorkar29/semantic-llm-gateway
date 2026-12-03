"""FastAPI application entrypoint, lifespan management, and reverse-proxy routes."""

from contextlib import asynccontextmanager
import logging
import time
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from gateway.auth import VirtualKeyRecord, authenticate_request, rate_limiter
from gateway.config import get_settings
from gateway.database import check_db_health, close_pool, get_pool, init_pool
from gateway.pricing import calculate_cost_usd, count_message_tokens
from gateway.providers.base import BaseProvider, ProviderError
from gateway.providers.gemini_adapter import GeminiAdapter
from gateway.providers.groq_adapter import GroqAdapter
from gateway.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GatewayMetadata,
    HealthResponse,
    UsageInfo,
)

settings = get_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger("gateway")

DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

providers: dict[str, BaseProvider] = {}


def _resolve_provider_and_model(requested_model: str) -> tuple[BaseProvider, str]:
    """Select upstream provider adapter and concrete model name."""
    if requested_model == "auto":
        if settings.groq_api_key:
            return providers["groq"], DEFAULT_GROQ_MODEL
        return providers["gemini"], DEFAULT_GEMINI_MODEL

    if requested_model.startswith("gemini"):
        return providers["gemini"], requested_model

    return providers["groq"], requested_model


async def _log_request(
    *,
    virtual_key_id: UUID,
    requested_model: str,
    routed_model: str,
    provider: str,
    cache_status: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cost_usd: float,
    latency_ms: float,
    status_code: int,
    error_message: str | None = None,
) -> None:
    """Persist request telemetry to PostgreSQL `request_logs` table."""
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO request_logs (
                    virtual_key_id,
                    requested_model,
                    routed_model,
                    provider,
                    cache_status,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    cost_usd,
                    latency_ms,
                    status_code,
                    error_message
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                """,
                virtual_key_id,
                requested_model,
                routed_model,
                provider,
                cache_status,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cost_usd,
                latency_ms,
                status_code,
                error_message,
            )
    except Exception as exc:
        logger.warning("Failed to write request_logs entry: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage database pool and upstream HTTP client lifecycles."""
    logger.info("Initializing PostgreSQL connection pool...")
    await init_pool()

    providers["groq"] = GroqAdapter(api_key=settings.groq_api_key)
    providers["gemini"] = GeminiAdapter(api_key=settings.gemini_api_key)
    logger.info("Gateway startup complete.")

    yield

    logger.info("Closing upstream provider clients...")
    for adapter in providers.values():
        await adapter.aclose()
    providers.clear()

    logger.info("Closing PostgreSQL connection pool...")
    await close_pool()
    logger.info("Gateway shutdown complete.")


app = FastAPI(
    title="Semantic LLM Gateway",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Verify service and PostgreSQL + pgvector connectivity."""
    db_ok = await check_db_health()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        database=db_ok,
    )


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["OpenAI Compatible"],
)
async def chat_completions(
    request: ChatCompletionRequest,
    key_record: VirtualKeyRecord = Depends(authenticate_request),
):
    """OpenAI-compatible reverse-proxy chat completions endpoint."""
    start_time = time.perf_counter()
    estimated_tokens = count_message_tokens(request.messages)

    await rate_limiter.check_and_consume(
        key_id=str(key_record.id),
        rpm_limit=key_record.rpm_limit,
        tpm_limit=key_record.tpm_limit,
        estimated_tokens=estimated_tokens,
    )

    adapter, routed_model = _resolve_provider_and_model(request.model)

    if request.stream:
        async def event_stream():
            try:
                async for chunk in adapter.stream_chat_completion(
                    request, model=routed_model
                ):
                    yield chunk
            except ProviderError as exc:
                logger.error("Streaming error from %s: %s", exc.provider, exc.message)
                yield f'data: {{"error": "{exc.message}"}}\n\n'
                yield "data: [DONE]\n\n"
            finally:
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                await _log_request(
                    virtual_key_id=key_record.id,
                    requested_model=request.model,
                    routed_model=routed_model,
                    provider=adapter.name,
                    cache_status="MISS",
                    prompt_tokens=estimated_tokens,
                    completion_tokens=0,
                    total_tokens=estimated_tokens,
                    cost_usd=calculate_cost_usd(routed_model, estimated_tokens, 0),
                    latency_ms=latency_ms,
                    status_code=200,
                )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        result = await adapter.chat_completion(request, model=routed_model)
    except ProviderError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        await _log_request(
            virtual_key_id=key_record.id,
            requested_model=request.model,
            routed_model=routed_model,
            provider=adapter.name,
            cache_status="MISS",
            prompt_tokens=estimated_tokens,
            completion_tokens=0,
            total_tokens=estimated_tokens,
            cost_usd=0.0,
            latency_ms=latency_ms,
            status_code=exc.status_code,
            error_message=exc.message,
        )
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    prompt_tokens = result.prompt_tokens or estimated_tokens
    completion_tokens = result.completion_tokens
    total_tokens = result.total_tokens or (prompt_tokens + completion_tokens)
    cost_usd = calculate_cost_usd(result.model, prompt_tokens, completion_tokens)

    await _log_request(
        virtual_key_id=key_record.id,
        requested_model=request.model,
        routed_model=result.model,
        provider=result.provider,
        cache_status="MISS",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        status_code=200,
    )

    return ChatCompletionResponse(
        model=result.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=result.content),
                finish_reason=result.finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        gateway_meta=GatewayMetadata(
            cache_status="MISS",
            routed_model=result.model,
            provider=result.provider,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        ),
    )

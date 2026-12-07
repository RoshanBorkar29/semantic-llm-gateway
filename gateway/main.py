"""FastAPI application entrypoint, lifespan management, and smart gateway routes."""

from contextlib import asynccontextmanager
import logging
import time
from uuid import UUID

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from gateway.auth import VirtualKeyRecord, authenticate_request, rate_limiter
from gateway.cache import semantic_cache
from gateway.config import get_settings
from gateway.database import check_db_health, close_pool, get_pool, init_pool
from gateway.pricing import calculate_cost_usd, count_message_tokens
from gateway.providers.base import BaseProvider, ProviderError
from gateway.providers.gemini_adapter import GeminiAdapter
from gateway.providers.groq_adapter import GroqAdapter
from gateway.resilience import circuit_registry, execute_with_fallback
from gateway.router import RouteTarget, model_router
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

providers: dict[str, BaseProvider] = {}


async def _log_request(
    *,
    virtual_key_id: UUID,
    requested_model: str,
    routed_model: str,
    provider: str,
    cache_status: str,
    similarity_score: float | None = None,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cost_usd: float,
    latency_ms: float,
    status_code: int,
    fallback_used: bool = False,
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
                    similarity_score,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    cost_usd,
                    latency_ms,
                    status_code,
                    fallback_used,
                    error_message
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                """,
                virtual_key_id,
                requested_model,
                routed_model,
                provider,
                cache_status,
                similarity_score,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cost_usd,
                latency_ms,
                status_code,
                fallback_used,
                error_message,
            )
    except Exception as exc:
        logger.warning("Failed to write request_logs entry: %s", exc)


def _pick_streaming_target(targets: list[RouteTarget]) -> tuple[BaseProvider, RouteTarget, bool]:
    """Select the first healthy streaming target based on circuit breaker state."""
    for idx, target in enumerate(targets):
        adapter = providers.get(target.provider)
        if adapter is None:
            continue
        if circuit_registry.get(target.provider).allow_request():
            return adapter, target, idx > 0
    raise HTTPException(
        status_code=503,
        detail="All upstream providers are unavailable (circuits OPEN).",
    )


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
    background_tasks: BackgroundTasks,
    key_record: VirtualKeyRecord = Depends(authenticate_request),
):
    """OpenAI-compatible smart gateway endpoint with caching, routing, and fallback."""
    start_time = time.perf_counter()
    estimated_tokens = count_message_tokens(request.messages)

    await rate_limiter.check_and_consume(
        key_id=str(key_record.id),
        rpm_limit=key_record.rpm_limit,
        tpm_limit=key_record.tpm_limit,
        estimated_tokens=estimated_tokens,
    )

    # 1. Streaming path (bypasses semantic cache, uses router + circuit breaker)
    if request.stream:
        decision = await model_router.route(request.model, request.messages, providers)
        adapter, target, fallback_used = _pick_streaming_target(decision.targets)
        breaker = circuit_registry.get(target.provider)

        async def event_stream():
            status_code = 200
            err_msg: str | None = None
            try:
                async for chunk in adapter.stream_chat_completion(
                    request, model=target.model
                ):
                    yield chunk
                breaker.record_success()
            except ProviderError as exc:
                status_code = exc.status_code
                err_msg = exc.message
                if exc.retryable:
                    breaker.record_failure()
                logger.error("Streaming error from %s: %s", exc.provider, exc.message)
                yield f'data: {{"error": "{exc.message}"}}\n\n'
                yield "data: [DONE]\n\n"
            finally:
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                await _log_request(
                    virtual_key_id=key_record.id,
                    requested_model=request.model,
                    routed_model=target.model,
                    provider=adapter.name,
                    cache_status="MISS",
                    prompt_tokens=estimated_tokens,
                    completion_tokens=0,
                    total_tokens=estimated_tokens,
                    cost_usd=calculate_cost_usd(target.model, estimated_tokens, 0),
                    latency_ms=latency_ms,
                    status_code=status_code,
                    fallback_used=fallback_used,
                    error_message=err_msg,
                )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # 2. Non-streaming: check L1 + L2 semantic cache first
    try:
        cache_hit = await semantic_cache.lookup(request.messages, model=request.model)
    except Exception as exc:
        logger.warning("Semantic cache lookup failed (%s); bypassing cache", exc)
        cache_hit = None

    if cache_hit is not None:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        cached_response = ChatCompletionResponse.model_validate(cache_hit.response_payload)
        cached_response.gateway_meta = GatewayMetadata(
            cache_status=cache_hit.tier,
            routed_model=cached_response.model,
            provider="cache",
            similarity_score=cache_hit.similarity_score,
            cost_usd=0.0,
            latency_ms=latency_ms,
            fallback_used=False,
        )
        background_tasks.add_task(
            _log_request,
            virtual_key_id=key_record.id,
            requested_model=request.model,
            routed_model=cached_response.model,
            provider="cache",
            cache_status=cache_hit.tier,
            similarity_score=cache_hit.similarity_score,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            latency_ms=latency_ms,
            status_code=200,
            fallback_used=False,
        )
        return cached_response

    # 3. Cache MISS: route via ModelRouter and execute with Circuit Breaker + Fallback
    decision = await model_router.route(request.model, request.messages, providers)
    try:
        exec_result = await execute_with_fallback(request, decision.targets, providers)
    except ProviderError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        background_tasks.add_task(
            _log_request,
            virtual_key_id=key_record.id,
            requested_model=request.model,
            routed_model=decision.targets[0].model,
            provider=exc.provider,
            cache_status="MISS",
            prompt_tokens=estimated_tokens,
            completion_tokens=0,
            total_tokens=estimated_tokens,
            cost_usd=0.0,
            latency_ms=latency_ms,
            status_code=exc.status_code,
            fallback_used=len(decision.targets) > 1,
            error_message=exc.message,
        )
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    result = exec_result.result
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    prompt_tokens = result.prompt_tokens or estimated_tokens
    completion_tokens = result.completion_tokens
    total_tokens = result.total_tokens or (prompt_tokens + completion_tokens)
    cost_usd = calculate_cost_usd(result.model, prompt_tokens, completion_tokens)

    response = ChatCompletionResponse(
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
            fallback_used=exec_result.fallback_used,
        ),
    )

    background_tasks.add_task(
        semantic_cache.store,
        request.messages,
        request.model,
        response.model_dump(exclude={"gateway_meta"}),
    )
    background_tasks.add_task(
        _log_request,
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
        fallback_used=exec_result.fallback_used,
    )

    return response

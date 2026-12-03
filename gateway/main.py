from contextlib import asynccontextmanager
import logging
import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from gateway.config import get_settings
from gateway.database import check_db_health,close_pool,init_pool

from gateway.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GatewayMetadata,
    HealthResponse,
    UsageInfo,
)
settings=get_settings()
logging.basicConfig(level=settings.log_level)
logger=logging.getLogger("gateway")

@asynccontextmanager
async def lifespan(app:FastAPI):
    logger.info("Initializing PostgreSQL connection pool....")
    await init_pool()
    logger.info("Gateway startup complete.")
    yield
    logger.info("Closing PostgreSQL connection pool...")
    
    await close_pool()

    logger.info("Gateway shutdown compleete.")

app=FastAPI(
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
@app.get("/health",response_model=HealthResponse,tags=["System"])
async def health_check()->HealthResponse:
    """Verify service and postgresql+pgvector connectivity"""
    db_ok=await check_db_health()
    return HealthResponse(
        status="ok"if db_ok else "degraded",
        database=db_ok,
    )

@app.post("/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["OpenAI Compatible"],
)
async def chat_completions(request:ChatCompletionRequest)->ChatCompletionResponse:
    start_time = time.perf_counter()
    last_user_msg = next(
        (m.content for m in reversed(request.messages) if m.role == "user"),
        "",
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return ChatCompletionResponse(
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(
                    role="assistant",
                    content=f"[Day 1 Stub] Received prompt: {last_user_msg}",
                ),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        gateway_meta=GatewayMetadata(
            cache_status="MISS",
            routed_model=request.model,
            provider="stub",
            latency_ms=latency_ms,
        ),
    )


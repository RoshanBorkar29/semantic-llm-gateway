# semantic-llm-gateway

An OpenAI-compatible AI reverse proxy with two-tier semantic caching (`SHA-256` + `pgvector`), 3-state circuit-breaker routing, token-bucket rate limiting, and asynchronous shadow-mode LLM-as-a-Judge evaluation.

## Architecture Summary

1. **Virtual Key Auth & Token-Bucket Rate Limiter** (`gateway/auth.py`): Authenticates incoming `Bearer` virtual keys against PostgreSQL and enforces per-key RPM/TPM token-bucket limits.
2. **Two-Tier Semantic Cache** (`gateway/cache.py`):
   - **L1**: Exact-match lookup via `SHA-256` hash of normalized request payload.
   - **L2**: Semantic similarity search via `sentence-transformers` embeddings and `pgvector` HNSW cosine index (`DEFAULT_SIMILARITY_THRESHOLD=0.94`).
3. **Complexity Classifier & Model Router** (`gateway/router.py`): Routes requests to fast/cost-effective or frontier models across providers (Groq, Gemini) based on prompt complexity and policy rules.
4. **Resilience & Circuit Breaker** (`gateway/resilience.py`): 3-state (`CLOSED`, `OPEN`, `HALF_OPEN`) circuit breaker per provider with automatic fallback execution.
5. **Async Shadow-Mode Evaluation** (`gateway/shadow.py`): Samples a configurable fraction (`SHADOW_SAMPLE_RATE`) of live traffic in the background, replays against a shadow model, and scores quality via LLM-as-a-Judge.
6. **Observability & Cost Tracking** (`gateway/pricing.py`, `dashboard/`): Logs token usage, latency, cache tier, and USD cost to PostgreSQL with a React + Vite + Tailwind + Recharts telemetry dashboard.

## Local Setup

### 1. Start PostgreSQL with `pgvector`

```bash
docker compose up -d
```

Verify the database is healthy:

```bash
docker compose ps
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
# Edit .env with your GROQ_API_KEY and GEMINI_API_KEY
```

### 3. Install Python Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Run the Gateway

```bash
uvicorn gateway.main:app --reload --port 8000
```

### 5. Run the Dashboard

```bash
cd dashboard
npm install
npm run dev
```

### 6. Run Tests

```bash
pytest
```

# Tomato AI Platform

Internal OpenAI-compatible LLM Gateway & Control Plane with multi-provider routing, automatic fallbacks, 3-state circuit breakers, semantic caching, PII/topic/schema guardrails, ₹ budgets, versioned prompt registry, offline evals, async Redis Streams tracing, an Admin UI, and a reference refund-resolution agent.

## Architecture (Hot Path vs. Cold Path)

```mermaid
flowchart LR
    Client["Client / Refund Agent"] -->|"POST /v1/chat/completions"| GW["Gateway (FastAPI)"]
    GW -->|"Auth + RPM + ₹ Budget"| Redis[("Redis")]
    GW -->|"PII Redaction + Blocked Topics"| Guard["Guardrails"]
    Guard -->|"Cosine >= 0.92 (non-stream)"| PG[("PostgreSQL + pgvector")]
    Guard -->|"Policy Router + 3-State CB"| Prov["OpenAI / Gemini"]
    Prov -->|"1x JSON Schema Repair"| GW
    GW -.->|"Fire-and-forget XADD tomato:traces"| Stream[("Redis Streams")]
    Stream -->|"Batched XREADGROUP"| Worker["trace-worker"]
    Worker -->|"INSERT traces + UPDATE spent_inr"| PG
    CP["Control Plane (FastAPI)"] -->|"Prompts / Evals / Metrics"| PG
    UI["Admin UI (Tailwind + Chart.js)"] --> CP
```

## Services (`docker-compose.yml`)

| Service | Port | Purpose |
| --- | --- | --- |
| `gateway` | `8000` | Data Plane (`POST /v1/chat/completions`, `/api/eval/*`) |
| `control-plane` | `8001` | Prompt Registry, Eval Runner, Metrics & Teams APIs |
| `trace-worker` | — | Async Redis Streams consumer (`tomato:traces` → `traces` & `teams.spent_inr`) |
| `postgres` | `5432` | `pgvector/pgvector:pg16` with schema in `db/init.sql` |
| `redis` | `6379` | RPM rate limits, ₹ budget cache, `tomato:traces` stream |
| `admin-ui` | `3000` | Observability, Prompt Promotion & Eval Dashboard |

## Quickstart

```bash
cp .env.example .env
# Set GEMINI_API_KEY (and optionally OPENAI_API_KEY) in .env
docker compose up --build -d
python3 scripts/seed_demo.py
```

Or preview the Admin UI / run tests locally without Docker:

```bash
npm run dev       # Serves Admin UI at http://localhost:3000
npm test          # Runs all unit & E2E gateway tests
npm run loadtest  # Runs 50-concurrent-SSE ASGI load test
```

- **Gateway:** `http://localhost:8000/health`
- **Control Plane:** `http://localhost:8001/health`
- **Admin UI:** `http://localhost:3000`

### Eval Hooks (`ENABLE_EVAL_HOOKS=true`)

```bash
# Create an eval team + API key
curl -s -X POST http://localhost:8000/api/eval/team \
  -H "Content-Type: application/json" \
  -d '{"rpm": 60, "budget_inr": 500, "blocked_topics": ["crypto"]}'

# List chaos-hook provider names
curl -s http://localhost:8000/api/eval/providers
# {"providers":["openai","gemini"]}

# Force primary failure and verify automatic fallback
curl -s -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer tmt_live_..." \
  -H "X-Tomato-Chaos: fail-provider=openai" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'
```

## Reference Refund Agent (`M8`)

```bash
TOMATO_API_KEY=tmt_live_... python3 agent/refund_agent.py \
  "Please refund order ORD-1001, the keyboard arrived damaged."
```

The agent uses `get_order` and `issue_refund` function tools over a mock orders database and routes all LLM calls exclusively through `POST /v1/chat/completions`.

## Load Test Results (`G2`)

Executed `scripts/load_test_sse.py --in-process --concurrency 50` (50 concurrent SSE streams through the FastAPI Gateway ASGI stack with zero-latency mocked provider/Redis/DB):

- **Streams:** 50 concurrent SSE
- **p50 overhead:** `4.91 ms`
- **p95 overhead:** `7.27 ms` (target `< 50.00 ms`)
- **p99 overhead:** `7.70 ms`
- **max overhead:** `7.70 ms`

Run against a live stack:

```bash
python3 scripts/load_test_sse.py --url http://localhost:8000 --api-key tmt_live_... --concurrency 50
```

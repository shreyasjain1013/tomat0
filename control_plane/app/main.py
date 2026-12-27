import asyncio
from contextlib import asynccontextmanager
import hashlib
import secrets
from typing import Any

import asyncpg
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import redis.asyncio as aioredis

from app.config import settings
from app.eval_runner import run_prompt_eval
from app.prompts import render_prompt_template

_pool: asyncpg.Pool | None = None
_redis: aioredis.Redis | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _pool, _redis
    _pool = await asyncpg.create_pool(dsn=settings.database_url, min_size=2, max_size=10)
    _redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    try:
        yield
    finally:
        if _redis is not None:
            await _redis.aclose()
        if _pool is not None:
            await _pool.close()


app = FastAPI(title="Tomato AI Control Plane", version="0.4.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("Database pool not initialized")
    return _pool


def _get_redis() -> aioredis.Redis:
    if _redis is None:
        raise RuntimeError("Redis not initialized")
    return _redis


class TeamCreate(BaseModel):
    name: str
    rpm_limit: int = Field(default=60, ge=1)
    budget_inr: float = Field(default=1000.0, ge=0.0)
    routing_policy: str = "auto"
    blocked_topics: list[str] = Field(default_factory=list)


class TeamPatch(BaseModel):
    rpm_limit: int | None = Field(default=None, ge=1)
    budget_inr: float | None = Field(default=None, ge=0.0)
    routing_policy: str | None = None
    blocked_topics: list[str] | None = None


class PromptCreate(BaseModel):
    slug: str
    template: str
    is_live: bool = False


class PromptRenderRequest(BaseModel):
    variables: dict[str, Any] = Field(default_factory=dict)


class EvalRunRequest(BaseModel):
    prompt_slug: str
    versions: list[int] = Field(default_factory=lambda: [1, 2])
    models: list[str] = Field(default_factory=lambda: ["gpt-4o-mini", "gemini-2.5-flash"])
    dataset_name: str = "refund-triage-v1"
    dataset: list[dict[str, Any]] | None = None
    api_key: str


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/teams")
async def list_teams() -> list[dict[str, Any]]:
    rows = await _get_pool().fetch(
        """
        SELECT id::text, name, rpm_limit, budget_inr::float8, spent_inr::float8,
               routing_policy, blocked_topics, created_at
        FROM teams
        ORDER BY created_at DESC
        """
    )
    return [dict(r) for r in rows]


@app.post("/api/teams", status_code=status.HTTP_201_CREATED)
async def create_team(body: TeamCreate) -> dict[str, Any]:
    raw_key = f"tmt_live_{secrets.token_urlsafe(24)}"
    key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    key_prefix = raw_key[:14]

    async with _get_pool().acquire() as conn:
        async with conn.transaction():
            team = await conn.fetchrow(
                """
                INSERT INTO teams (name, rpm_limit, budget_inr, routing_policy, blocked_topics)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id::text, name, rpm_limit, budget_inr::float8, spent_inr::float8,
                          routing_policy, blocked_topics, created_at
                """,
                body.name,
                body.rpm_limit,
                body.budget_inr,
                body.routing_policy,
                body.blocked_topics,
            )
            await conn.execute(
                "INSERT INTO api_keys (team_id, key_hash, key_prefix) VALUES ($1::uuid, $2, $3)",
                team["id"],
                key_hash,
                key_prefix,
            )
            return {**dict(team), "api_key": raw_key}


@app.patch("/api/teams/{team_id}")
async def update_team(team_id: str, body: TeamPatch) -> dict[str, Any]:
    row = await _get_pool().fetchrow(
        """
        UPDATE teams
        SET rpm_limit = COALESCE($2, rpm_limit),
            budget_inr = COALESCE($3, budget_inr),
            routing_policy = COALESCE($4, routing_policy),
            blocked_topics = COALESCE($5, blocked_topics)
        WHERE id = $1::uuid
        RETURNING id::text, name, rpm_limit, budget_inr::float8, spent_inr::float8,
                  routing_policy, blocked_topics, created_at
        """,
        team_id,
        body.rpm_limit,
        body.budget_inr,
        body.routing_policy,
        body.blocked_topics,
    )
    if not row:
        raise HTTPException(status_code=404, detail="Team not found")
    return dict(row)


@app.post("/api/prompts", status_code=status.HTTP_201_CREATED)
async def create_prompt(body: PromptCreate) -> dict[str, Any]:
    async with _get_pool().acquire() as conn:
        async with conn.transaction():
            next_version = await conn.fetchval(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM prompts WHERE slug = $1",
                body.slug,
            )
            if body.is_live:
                await conn.execute("UPDATE prompts SET is_live = FALSE WHERE slug = $1", body.slug)
            row = await conn.fetchrow(
                """
                INSERT INTO prompts (slug, version, template, is_live)
                VALUES ($1, $2, $3, $4)
                RETURNING id::text, slug, version, template, is_live, created_at
                """,
                body.slug,
                next_version,
                body.template,
                body.is_live,
            )
            return dict(row)


@app.get("/api/prompts")
async def list_prompts(slug: str | None = Query(default=None)) -> list[dict[str, Any]]:
    if slug:
        rows = await _get_pool().fetch(
            "SELECT id::text, slug, version, template, is_live, created_at FROM prompts WHERE slug = $1 ORDER BY version DESC",
            slug,
        )
    else:
        rows = await _get_pool().fetch(
            "SELECT id::text, slug, version, template, is_live, created_at FROM prompts ORDER BY slug, version DESC"
        )
    return [dict(r) for r in rows]


@app.get("/api/prompts/{slug}/live")
async def get_live_prompt(slug: str) -> dict[str, Any]:
    row = await _get_pool().fetchrow(
        "SELECT id::text, slug, version, template, is_live, created_at FROM prompts WHERE slug = $1 AND is_live = TRUE",
        slug,
    )
    if not row:
        raise HTTPException(status_code=404, detail=f"No live prompt found for '{slug}'")
    return dict(row)


@app.post("/api/prompts/{slug}/promote/{version}")
async def promote_prompt(slug: str, version: int) -> dict[str, Any]:
    async with _get_pool().acquire() as conn:
        async with conn.transaction():
            exists = await conn.fetchval(
                "SELECT 1 FROM prompts WHERE slug = $1 AND version = $2",
                slug,
                version,
            )
            if not exists:
                raise HTTPException(status_code=404, detail="Prompt version not found")
            await conn.execute("UPDATE prompts SET is_live = FALSE WHERE slug = $1", slug)
            row = await conn.fetchrow(
                """
                UPDATE prompts SET is_live = TRUE
                WHERE slug = $1 AND version = $2
                RETURNING id::text, slug, version, template, is_live, created_at
                """,
                slug,
                version,
            )
            return dict(row)


@app.post("/api/prompts/{slug}/render")
async def render_live_prompt(slug: str, body: PromptRenderRequest) -> dict[str, Any]:
    row = await _get_pool().fetchrow(
        "SELECT version, template FROM prompts WHERE slug = $1 AND is_live = TRUE",
        slug,
    )
    if not row:
        raise HTTPException(status_code=404, detail=f"No live prompt found for '{slug}'")
    return {
        "slug": slug,
        "version": row["version"],
        "rendered": render_prompt_template(row["template"], body.variables),
    }


@app.post("/api/evals/run", status_code=status.HTTP_202_ACCEPTED)
async def trigger_eval_run(body: EvalRunRequest) -> dict[str, Any]:
    asyncio.create_task(
        run_prompt_eval(
            _get_pool(),
            prompt_slug=body.prompt_slug,
            versions=body.versions,
            models=body.models,
            dataset_name=body.dataset_name,
            dataset=body.dataset,
            api_key=body.api_key,
        )
    )
    return {
        "status": "started",
        "prompt_slug": body.prompt_slug,
        "versions": body.versions,
        "models": body.models,
    }


@app.get("/api/evals")
async def list_eval_runs() -> list[dict[str, Any]]:
    rows = await _get_pool().fetch(
        """
        SELECT id::text, prompt_slug, version, model, dataset_name,
               accuracy, avg_latency_ms, total_cost_inr::float8, details, created_at
        FROM eval_runs
        ORDER BY created_at DESC
        LIMIT 50
        """
    )
    return [dict(r) for r in rows]


@app.get("/api/metrics")
async def get_metrics() -> dict[str, Any]:
    pool = _get_pool()
    summary = await pool.fetchrow(
        """
        SELECT
            COUNT(*)::int AS total_requests,
            COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms), 0)::float8 AS p50_latency_ms,
            COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)::float8 AS p95_latency_ms,
            COALESCE(AVG(CASE WHEN status_code >= 400 THEN 1.0 ELSE 0.0 END), 0)::float8 AS error_rate,
            COALESCE(AVG(CASE WHEN cache_hit THEN 1.0 ELSE 0.0 END), 0)::float8 AS cache_hit_rate,
            COALESCE(SUM(cost_inr), 0)::float8 AS total_cost_inr
        FROM traces
        """
    )
    by_team = await pool.fetch(
        """
        SELECT
            t.id::text AS team_id,
            t.name,
            t.routing_policy,
            t.rpm_limit,
            t.budget_inr::float8,
            t.spent_inr::float8,
            COUNT(tr.trace_id)::int AS requests,
            COALESCE(SUM(tr.cost_inr), 0)::float8 AS trace_cost_inr
        FROM teams t
        LEFT JOIN traces tr ON tr.team_id = t.id
        GROUP BY t.id
        ORDER BY t.spent_inr DESC
        """
    )
    return {
        "summary": dict(summary) if summary else {},
        "spend_by_team": [dict(r) for r in by_team],
    }


@app.get("/api/traces")
async def list_traces(limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
    rows = await _get_pool().fetch(
        """
        SELECT trace_id::text, team_id::text, route_policy, provider, model,
               prompt_tokens, completion_tokens, cost_inr::float8, latency_ms,
               cache_hit, fallback_used, status_code, error_message, created_at
        FROM traces
        ORDER BY created_at DESC
        LIMIT $1
        """,
        limit,
    )
    return [dict(r) for r in rows]

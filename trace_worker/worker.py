import asyncio
from collections import defaultdict
import os
import socket
import uuid

import asyncpg
import redis.asyncio as aioredis

STREAM_KEY = "tomato:traces"
GROUP_NAME = "tomato-workers"
CONSUMER_NAME = f"worker-{socket.gethostname()}-{os.getpid()}"
BATCH_SIZE = 50
BLOCK_MS = 1000

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://tomato:tomato_secret@postgres:5432/tomato")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
USD_TO_INR = float(os.getenv("USD_TO_INR", "84.0"))

MODEL_PRICING_USD: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 5.00),
}
DEFAULT_PRICING_USD = (0.15, 0.60)


def calculate_cost_inr(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_USD.get(model, DEFAULT_PRICING_USD)
    usd = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(usd * USD_TO_INR, 6)


async def ensure_consumer_group(r: aioredis.Redis) -> None:
    try:
        await r.xgroup_create(STREAM_KEY, GROUP_NAME, id="0", mkstream=True)
    except aioredis.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


async def process_batch(
    pool: asyncpg.Pool,
    r: aioredis.Redis,
    entries: list[tuple[str, dict[str, str]]],
) -> None:
    trace_rows: list[tuple[object, ...]] = []
    team_spend: dict[str, float] = defaultdict(float)
    msg_ids: list[str] = []

    for msg_id, data in entries:
        msg_ids.append(msg_id)
        trace_id = data.get("trace_id") or str(uuid.uuid4())
        team_id = data.get("team_id") or None
        route_policy = data.get("route_policy", "auto")
        provider = data.get("provider", "unknown")
        model = data.get("model", "unknown")
        prompt_tokens = int(data.get("prompt_tokens", 0))
        completion_tokens = int(data.get("completion_tokens", 0))
        latency_ms = float(data.get("latency_ms", 0.0))
        cache_hit = data.get("cache_hit") == "1"
        fallback_used = data.get("fallback_used") == "1"
        status_code = int(data.get("status_code", 200))
        error_message = data.get("error_message") or None

        cost_inr = 0.0 if cache_hit else calculate_cost_inr(model, prompt_tokens, completion_tokens)
        if team_id and cost_inr > 0:
            team_spend[team_id] += cost_inr

        trace_rows.append(
            (
                trace_id,
                team_id,
                route_policy,
                provider,
                model,
                prompt_tokens,
                completion_tokens,
                cost_inr,
                latency_ms,
                cache_hit,
                fallback_used,
                status_code,
                error_message,
            )
        )

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.executemany(
                """
                INSERT INTO traces (
                    trace_id, team_id, route_policy, provider, model,
                    prompt_tokens, completion_tokens, cost_inr, latency_ms,
                    cache_hit, fallback_used, status_code, error_message
                )
                VALUES ($1::uuid, $2::uuid, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                ON CONFLICT (trace_id) DO NOTHING
                """,
                trace_rows,
            )
            for team_id, delta_inr in team_spend.items():
                new_spent = await conn.fetchval(
                    """
                    UPDATE teams
                    SET spent_inr = spent_inr + $2
                    WHERE id = $1::uuid
                    RETURNING spent_inr
                    """,
                    team_id,
                    delta_inr,
                )
                if new_spent is not None:
                    await r.set(f"tomato:budget:spent:{team_id}", str(float(new_spent)))

    if msg_ids:
        await r.xack(STREAM_KEY, GROUP_NAME, *msg_ids)


async def run_worker() -> None:
    pool = await asyncpg.create_pool(dsn=DATABASE_URL, min_size=1, max_size=5)
    r = aioredis.from_url(REDIS_URL, decode_responses=True)
    await ensure_consumer_group(r)
    print(f"trace-worker started ({CONSUMER_NAME}), consuming {STREAM_KEY}")

    try:
        while True:
            resp = await r.xreadgroup(
                groupname=GROUP_NAME,
                consumername=CONSUMER_NAME,
                streams={STREAM_KEY: ">"},
                count=BATCH_SIZE,
                block=BLOCK_MS,
            )
            if not resp:
                continue
            for _stream_name, entries in resp:
                if entries:
                    await process_batch(pool, r, entries)
    finally:
        await r.aclose()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(run_worker())

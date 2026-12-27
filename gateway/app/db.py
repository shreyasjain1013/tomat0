from typing import Any
import asyncpg

from app.config import settings

_pool: asyncpg.Pool | None = None


async def init_db() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(dsn=settings.database_url, min_size=2, max_size=20)
    return _pool


async def close_db() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("Database pool is not initialized")
    return _pool


async def get_team_by_key_hash(key_hash: str) -> dict[str, Any] | None:
    pool = get_pool()
    row = await pool.fetchrow(
        """
        SELECT
            t.id AS team_id,
            t.name AS team_name,
            t.rpm_limit,
            t.budget_inr,
            t.spent_inr,
            t.routing_policy,
            t.blocked_topics,
            k.id AS key_id,
            k.key_prefix
        FROM api_keys k
        JOIN teams t ON t.id = k.team_id
        WHERE k.key_hash = $1 AND k.is_active = TRUE
        """,
        key_hash,
    )
    return dict(row) if row else None


async def create_eval_team(
    name: str,
    rpm_limit: int,
    budget_inr: float,
    blocked_topics: list[str],
    key_hash: str,
    key_prefix: str,
) -> dict[str, Any]:
    pool = get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            team = await conn.fetchrow(
                """
                INSERT INTO teams (name, rpm_limit, budget_inr, blocked_topics)
                VALUES ($1, $2, $3, $4)
                RETURNING id, name, rpm_limit, budget_inr, routing_policy, blocked_topics
                """,
                name,
                rpm_limit,
                budget_inr,
                blocked_topics,
            )
            await conn.execute(
                """
                INSERT INTO api_keys (team_id, key_hash, key_prefix)
                VALUES ($1, $2, $3)
                """,
                team["id"],
                key_hash,
                key_prefix,
            )
            return dict(team)

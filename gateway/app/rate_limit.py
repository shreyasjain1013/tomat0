import time
from typing import Any

from fastapi import HTTPException, status
import redis.asyncio as aioredis

from app.config import settings

_redis: aioredis.Redis | None = None


async def init_redis() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    return _redis


async def close_redis() -> None:
    global _redis
    if _redis is not None:
        await _redis.aclose()
        _redis = None


def get_redis() -> aioredis.Redis:
    if _redis is None:
        raise RuntimeError("Redis client is not initialized")
    return _redis


async def enforce_rpm_and_budget(team: dict[str, Any]) -> None:
    """Enforce per-key RPM limit and per-team ₹ budget in Redis."""
    r = get_redis()
    key_id = str(team["key_id"])
    team_id = str(team["team_id"])
    rpm_limit = int(team["rpm_limit"])
    budget_inr = float(team["budget_inr"])

    # 1. Per-key RPM check (1-minute fixed window)
    minute_bucket = int(time.time() // 60)
    rpm_key = f"tomato:rpm:{key_id}:{minute_bucket}"
    current_rpm = await r.incr(rpm_key)
    if current_rpm == 1:
        await r.expire(rpm_key, 65)

    if current_rpm > rpm_limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": {
                    "message": f"Rate limit exceeded ({rpm_limit} RPM)",
                    "type": "rate_limit_exceeded",
                    "code": "rpm_limit_exceeded",
                }
            },
        )

    # 2. Per-team ₹ budget check
    spent_key = f"tomato:budget:spent:{team_id}"
    spent_raw = await r.get(spent_key)
    if spent_raw is None:
        spent_inr = float(team.get("spent_inr") or 0.0)
        await r.set(spent_key, str(spent_inr), nx=True)
    else:
        spent_inr = float(spent_raw)

    if budget_inr <= 0 or spent_inr >= budget_inr:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": {
                    "message": f"Team budget exceeded (spent ₹{spent_inr:.4f} / ₹{budget_inr:.4f})",
                    "type": "budget_exceeded",
                    "code": "budget_exceeded",
                }
            },
        )


async def add_team_spend_redis(team_id: str, cost_inr: float) -> None:
    if cost_inr <= 0:
        return
    r = get_redis()
    await r.incrbyfloat(f"tomato:budget:spent:{team_id}", cost_inr)

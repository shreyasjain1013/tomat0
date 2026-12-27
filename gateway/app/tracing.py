import asyncio
from typing import Any
import uuid

from app.guardrails import redact_pii_text
from app.rate_limit import get_redis

TRACE_STREAM = "tomato:traces"


async def _xadd_trace(fields: dict[str, str]) -> None:
    try:
        r = get_redis()
        await r.xadd(TRACE_STREAM, fields, maxlen=100_000, approximate=True)
    except Exception:
        # Cold path must never break or block the hot path
        pass


def emit_trace(
    *,
    team_id: str | None,
    route_policy: str,
    provider: str,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: float = 0.0,
    cache_hit: bool = False,
    fallback_used: bool = False,
    status_code: int = 200,
    error_message: str | None = None,
) -> str:
    """Fire-and-forget XADD to Redis Streams for async trace-worker processing."""
    trace_id = str(uuid.uuid4())
    safe_error = redact_pii_text(error_message)[:1000] if error_message else ""
    fields: dict[str, str] = {
        "trace_id": trace_id,
        "team_id": str(team_id) if team_id else "",
        "route_policy": route_policy,
        "provider": provider,
        "model": model,
        "prompt_tokens": str(prompt_tokens),
        "completion_tokens": str(completion_tokens),
        "latency_ms": f"{latency_ms:.3f}",
        "cache_hit": "1" if cache_hit else "0",
        "fallback_used": "1" if fallback_used else "0",
        "status_code": str(status_code),
        "error_message": safe_error,
    }
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_xadd_trace(fields))
    except RuntimeError:
        pass
    return trace_id

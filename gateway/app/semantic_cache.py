import asyncio
from functools import lru_cache
import hashlib
import json
import math
from typing import Any

from app.config import settings
from app.db import get_pool
from app.rate_limit import get_redis
from app.schemas import ChatCompletionRequest

try:
    from fastembed import TextEmbedding
except ImportError:  # pragma: no cover
    TextEmbedding = None


@lru_cache(maxsize=1)
def _get_embedder() -> Any:
    if TextEmbedding is None:
        return None
    return TextEmbedding(model_name=settings.embedding_model)


def _fallback_embedding(text: str, dim: int = 384) -> list[float]:
    """Deterministic unit-normalized 384-d fallback when fastembed is unavailable."""
    vec = [0.0] * dim
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed_text_sync(text: str) -> list[float]:
    embedder = _get_embedder()
    if embedder is None:
        return _fallback_embedding(text)
    vectors = list(embedder.embed([text]))
    return [float(x) for x in vectors[0]]


async def embed_text(text: str) -> list[float]:
    return await asyncio.to_thread(embed_text_sync, text)


def _format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def should_bypass_cache(body: ChatCompletionRequest) -> bool:
    if body.stream:
        return True
    if body.tools:
        return True
    if body.temperature is not None and body.temperature > 0.4:
        return True
    return False


def build_cache_key_text(messages: list[dict[str, Any]], response_format: dict[str, Any] | None = None) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, sort_keys=True)
        parts.append(f"{role}: {content}")
    if response_format:
        parts.append(f"response_format: {json.dumps(response_format, sort_keys=True)}")
    return "\n".join(parts)


async def _record_cache_metric(team_id: str, hit: bool) -> None:
    try:
        r = get_redis()
        pipe = r.pipeline()
        pipe.incr(f"tomato:cache:total:{team_id}")
        pipe.incr("tomato:cache:total:all")
        if hit:
            pipe.incr(f"tomato:cache:hits:{team_id}")
            pipe.incr("tomato:cache:hits:all")
        await pipe.execute()
    except Exception:
        pass


async def lookup_semantic_cache(
    team_id: str,
    embedding: list[float],
) -> dict[str, Any] | None:
    pool = get_pool()
    vec_literal = _format_pgvector(embedding)
    row = await pool.fetchrow(
        """
        SELECT response_json, (1 - (embedding <=> $2::vector)) AS similarity
        FROM semantic_cache
        WHERE team_id = $1::uuid AND expires_at > NOW()
        ORDER BY embedding <=> $2::vector
        LIMIT 1
        """,
        team_id,
        vec_literal,
    )
    if row and float(row["similarity"]) >= settings.cache_similarity_threshold:
        await _record_cache_metric(team_id, hit=True)
        cached = row["response_json"]
        if isinstance(cached, str):
            return json.loads(cached)
        return dict(cached)

    await _record_cache_metric(team_id, hit=False)
    return None


async def store_semantic_cache(
    team_id: str,
    embedding: list[float],
    request_model: str,
    response_json: dict[str, Any],
) -> None:
    pool = get_pool()
    vec_literal = _format_pgvector(embedding)
    await pool.execute(
        """
        INSERT INTO semantic_cache (team_id, embedding, request_model, response_json, expires_at)
        VALUES ($1::uuid, $2::vector, $3, $4::jsonb, NOW() + make_interval(secs => $5))
        """,
        team_id,
        vec_literal,
        request_model,
        json.dumps(response_json),
        settings.cache_ttl_seconds,
    )

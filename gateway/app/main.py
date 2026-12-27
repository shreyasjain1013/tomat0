import asyncio
from contextlib import asynccontextmanager
import json
import time
from typing import Any
import uuid

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import generate_api_key, require_team
from app.circuit_breaker import CircuitBreakerRegistry
from app.config import settings
from app.db import close_db, create_eval_team, init_db
from app.guardrails import (
    build_repair_payload,
    check_blocked_topics,
    redact_messages,
    validate_response_format,
)
from app.pricing import calculate_cost_inr
from app.providers import (
    BaseProvider,
    ProviderError,
    create_gemini_provider,
    create_openai_provider,
)
from app.rate_limit import add_team_spend_redis, close_redis, enforce_rpm_and_budget, init_redis
from app.router import resolve_candidate_routes
from app.schemas import ChatCompletionRequest, EvalTeamCreateRequest
from app.semantic_cache import (
    build_cache_key_text,
    embed_text,
    lookup_semantic_cache,
    should_bypass_cache,
    store_semantic_cache,
)
from app.tracing import emit_trace

PROVIDER_NAMES = ["openai", "gemini"]
MAX_RETRIES_PER_PROVIDER = 2
BASE_BACKOFF_SECONDS = 0.15

_http_client: httpx.AsyncClient | None = None
_providers: dict[str, BaseProvider] = {}
_circuit_breaker = CircuitBreakerRegistry(failure_threshold=3, recovery_timeout_s=30.0)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _http_client, _providers
    await init_db()
    await init_redis()
    _http_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
    _providers = {
        "openai": create_openai_provider(_http_client),
        "gemini": create_gemini_provider(_http_client),
    }
    try:
        yield
    finally:
        if _http_client is not None:
            await _http_client.aclose()
        await close_redis()
        await close_db()


app = FastAPI(title="Tomato AI Gateway", version="0.4.0", lifespan=lifespan)


def _parse_chaos_fail_provider(header_value: str | None) -> str | None:
    if not header_value:
        return None
    for part in header_value.split(","):
        part = part.strip()
        if part.startswith("fail-provider="):
            return part.removeprefix("fail-provider=").strip()
    return None


async def _call_with_retry(
    provider: BaseProvider,
    payload: dict[str, Any],
    stream: bool,
) -> dict[str, Any] | tuple[bytes, Any]:
    last_exc: ProviderError | None = None
    for attempt in range(MAX_RETRIES_PER_PROVIDER + 1):
        try:
            if stream:
                stream_iter = provider.stream_chat_completion(payload)
                try:
                    first_chunk = await anext(stream_iter)
                except StopAsyncIteration:
                    first_chunk = b"data: [DONE]\n\n"
                return first_chunk, stream_iter
            return await provider.chat_completion(payload)
        except ProviderError as exc:
            last_exc = exc
            if not exc.retryable or attempt >= MAX_RETRIES_PER_PROVIDER:
                raise
            await asyncio.sleep(BASE_BACKOFF_SECONDS * (2**attempt))
    assert last_exc is not None
    raise last_exc


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    team: dict[str, Any] = Depends(require_team),
    x_tomato_chaos: str | None = Header(default=None, alias="X-Tomato-Chaos"),
):
    started_at = time.perf_counter()
    team_id = str(team["team_id"])
    route_policy = str(team.get("routing_policy", "auto"))

    try:
        await enforce_rpm_and_budget(team)
        check_blocked_topics(body.messages, team.get("blocked_topics"))
    except HTTPException as exc:
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        emit_trace(
            team_id=team_id,
            route_policy=route_policy,
            provider="gateway",
            model=body.model,
            latency_ms=elapsed_ms,
            status_code=exc.status_code,
            error_message=str(exc.detail),
        )
        raise

    sanitized_messages = redact_messages(body.messages)

    # Semantic cache lookup (bypass on stream, tools, or temperature > 0.4)
    bypass_cache = should_bypass_cache(body)
    prompt_embedding: list[float] | None = None
    if not bypass_cache:
        cache_text = build_cache_key_text(sanitized_messages, body.response_format)
        prompt_embedding = await embed_text(cache_text)
        cached = await lookup_semantic_cache(team_id, prompt_embedding)
        if cached is not None:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            cached_model = cached.get("model", body.model)
            trace_id = emit_trace(
                team_id=team_id,
                route_policy=route_policy,
                provider="cache",
                model=cached_model,
                latency_ms=elapsed_ms,
                cache_hit=True,
                status_code=200,
            )
            return JSONResponse(
                content=cached,
                headers={
                    "X-Tomato-Cache": "HIT",
                    "X-Tomato-Provider": "cache",
                    "X-Tomato-Model": cached_model,
                    "X-Tomato-Fallback": "false",
                    "X-Tomato-Trace-Id": trace_id,
                },
            )

    candidates = resolve_candidate_routes(body.model, team)
    chaos_fail = _parse_chaos_fail_provider(x_tomato_chaos)
    base_payload = body.model_dump(exclude_none=True)
    base_payload["messages"] = sanitized_messages

    errors: list[str] = []
    for idx, (provider_name, target_model) in enumerate(candidates):
        fallback_used = idx > 0
        provider = _providers.get(provider_name)
        if provider is None:
            errors.append(f"{provider_name}: unknown provider")
            continue

        if chaos_fail == provider_name:
            await _circuit_breaker.record_failure(provider_name)
            errors.append(f"{provider_name}: chaos hook forced failure")
            continue

        if not await _circuit_breaker.can_execute(provider_name):
            errors.append(f"{provider_name}: circuit breaker OPEN")
            continue

        payload = {**base_payload, "model": target_model}
        try:
            outcome = await _call_with_retry(provider, payload, body.stream)
            await _circuit_breaker.record_success(provider_name)
        except ProviderError as exc:
            await _circuit_breaker.record_failure(provider_name)
            errors.append(f"{provider_name} ({exc.status_code}): {exc.message}")
            continue

        cache_status = "BYPASS" if bypass_cache else "MISS"
        resp_headers = {
            "X-Tomato-Cache": cache_status,
            "X-Tomato-Provider": provider_name,
            "X-Tomato-Model": target_model,
            "X-Tomato-Fallback": str(fallback_used).lower(),
        }

        if body.stream:
            first_chunk, stream_iter = outcome

            async def event_generator():
                prompt_toks = 0
                completion_toks = 0
                usage_recorded = False
                yield first_chunk
                try:
                    async for chunk in stream_iter:
                        if not usage_recorded and b'"usage"' in chunk:
                            try:
                                text = chunk.decode("utf-8", errors="ignore").strip()
                                if text.startswith("data: ") and not text.endswith("[DONE]"):
                                    parsed = json.loads(text[6:])
                                    usage = parsed.get("usage")
                                    if usage:
                                        prompt_toks = int(usage.get("prompt_tokens", 0))
                                        completion_toks = int(usage.get("completion_tokens", 0))
                                        cost = calculate_cost_inr(target_model, prompt_toks, completion_toks)
                                        await add_team_spend_redis(team_id, cost)
                                        usage_recorded = True
                            except Exception:
                                pass
                        yield chunk
                finally:
                    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                    emit_trace(
                        team_id=team_id,
                        route_policy=route_policy,
                        provider=provider_name,
                        model=target_model,
                        prompt_tokens=prompt_toks,
                        completion_tokens=completion_toks,
                        latency_ms=elapsed_ms,
                        cache_hit=False,
                        fallback_used=fallback_used,
                        status_code=200,
                    )

            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    **resp_headers,
                },
            )

        # Output JSON schema validation + 1x automatic repair retry
        total_prompt_tokens = int((outcome.get("usage") or {}).get("prompt_tokens", 0))
        total_completion_tokens = int((outcome.get("usage") or {}).get("completion_tokens", 0))

        is_valid, validation_err = validate_response_format(outcome, body.response_format)
        if not is_valid:
            bad_content = str(
                ((outcome.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            )
            repair_payload = build_repair_payload(payload, bad_content, validation_err or "Invalid JSON")
            try:
                repaired = await _call_with_retry(provider, repair_payload, stream=False)
                rep_usage = repaired.get("usage") or {}
                total_prompt_tokens += int(rep_usage.get("prompt_tokens", 0))
                total_completion_tokens += int(rep_usage.get("completion_tokens", 0))
                outcome = repaired
                is_valid, validation_err = validate_response_format(outcome, body.response_format)
            except ProviderError as exc:
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                emit_trace(
                    team_id=team_id,
                    route_policy=route_policy,
                    provider=provider_name,
                    model=target_model,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    latency_ms=elapsed_ms,
                    fallback_used=fallback_used,
                    status_code=502,
                    error_message=f"JSON schema repair call failed: {exc.message}",
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={
                        "error": {
                            "message": f"JSON schema repair call failed: {exc.message}",
                            "type": "schema_validation_error",
                        }
                    },
                ) from exc

            if not is_valid:
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                emit_trace(
                    team_id=team_id,
                    route_policy=route_policy,
                    provider=provider_name,
                    model=target_model,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    latency_ms=elapsed_ms,
                    fallback_used=fallback_used,
                    status_code=502,
                    error_message=f"Output failed response_format validation after repair: {validation_err}",
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={
                        "error": {
                            "message": f"Output failed response_format validation after repair: {validation_err}",
                            "type": "schema_validation_error",
                        }
                    },
                )

        cost = calculate_cost_inr(target_model, total_prompt_tokens, total_completion_tokens)
        await add_team_spend_redis(team_id, cost)

        if not bypass_cache and prompt_embedding is not None:
            try:
                await store_semantic_cache(team_id, prompt_embedding, target_model, outcome)
            except Exception:
                pass

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        trace_id = emit_trace(
            team_id=team_id,
            route_policy=route_policy,
            provider=provider_name,
            model=target_model,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            latency_ms=elapsed_ms,
            cache_hit=False,
            fallback_used=fallback_used,
            status_code=200,
        )
        return JSONResponse(
            content=outcome,
            headers={**resp_headers, "X-Tomato-Trace-Id": trace_id},
        )

    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
    err_summary = "All candidate providers failed: " + "; ".join(errors)
    emit_trace(
        team_id=team_id,
        route_policy=route_policy,
        provider="none",
        model=body.model,
        latency_ms=elapsed_ms,
        fallback_used=len(candidates) > 1,
        status_code=502,
        error_message=err_summary,
    )
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail={"error": {"message": err_summary, "type": "upstream_error"}},
    )


@app.post("/api/eval/team")
async def eval_create_team(request: Request, payload: EvalTeamCreateRequest | None = None):
    if not settings.enable_eval_hooks:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    if payload is None:
        raw_body = await request.body()
        payload = (
            EvalTeamCreateRequest.model_validate_json(raw_body)
            if raw_body.strip()
            else EvalTeamCreateRequest()
        )

    raw_key, key_hash, key_prefix = generate_api_key()
    team_name = f"eval-team-{uuid.uuid4().hex[:8]}"
    await create_eval_team(
        name=team_name,
        rpm_limit=payload.rpm if payload.rpm is not None else 60,
        budget_inr=payload.budget_inr if payload.budget_inr is not None else 1000.0,
        blocked_topics=payload.blocked_topics or [],
        key_hash=key_hash,
        key_prefix=key_prefix,
    )
    return {"api_key": raw_key}


@app.get("/api/eval/providers")
async def eval_list_providers():
    if not settings.enable_eval_hooks:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    return {"providers": PROVIDER_NAMES}

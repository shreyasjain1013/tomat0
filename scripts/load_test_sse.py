"""Load test (G2): 50 concurrent SSE streams verifying gateway overhead p95 < 50 ms."""

import argparse
import asyncio
import math
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


async def run_live_load_test(url: str, api_key: str, concurrency: int) -> list[float]:
    async def _one(client: httpx.AsyncClient, i: int) -> float:
        t0 = time.perf_counter()
        async with client.stream(
            "POST",
            f"{url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": f"Load test ping #{i}"}],
            },
        ) as resp:
            resp.raise_for_status()
            async for _line in resp.aiter_lines():
                break
        return (time.perf_counter() - t0) * 1000.0

    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
        return await asyncio.gather(*[_one(client, i) for i in range(concurrency)])


async def run_in_process_benchmark(concurrency: int) -> list[float]:
    """Measure pure Gateway FastAPI/ASGI overhead with zero-latency mocked provider & Redis/DB."""
    gateway_dir = str(Path(__file__).resolve().parents[1] / "gateway")
    if gateway_dir not in sys.path:
        sys.path.insert(0, gateway_dir)

    for mod in ("asyncpg", "redis", "redis.asyncio"):
        if mod not in sys.modules:
            sys.modules[mod] = ModuleType(mod)
    if not hasattr(sys.modules["redis.asyncio"], "Redis"):
        sys.modules["redis.asyncio"].Redis = object  # type: ignore[attr-defined]

    import app.main as gw_main
    from app.auth import require_team
    from app.providers.base import BaseProvider

    class _ZeroLatencyProvider(BaseProvider):
        name = "openai"
        default_model = "gpt-4o-mini"

        async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {"id": "bench", "model": self.default_model, "choices": []}

        async def stream_chat_completion(self, payload: dict[str, Any]):
            yield b'data: {"id":"bench","choices":[{"delta":{"content":"ok"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    async def _noop_enforce(_team: dict[str, Any]) -> None:
        return None

    async def _mock_team() -> dict[str, Any]:
        return {
            "team_id": "00000000-0000-0000-0000-000000000001",
            "key_id": "00000000-0000-0000-0000-000000000002",
            "rpm_limit": 10000,
            "budget_inr": 10000.0,
            "spent_inr": 0.0,
            "routing_policy": "auto",
            "blocked_topics": [],
        }

    gw_main._providers = {"openai": _ZeroLatencyProvider(), "gemini": _ZeroLatencyProvider()}
    gw_main.enforce_rpm_and_budget = _noop_enforce  # type: ignore[assignment]
    gw_main.emit_trace = lambda **_kw: "bench-trace"  # type: ignore[assignment]
    gw_main.app.dependency_overrides[require_team] = _mock_team

    transport = httpx.ASGITransport(app=gw_main.app)

    async def _one(client: httpx.AsyncClient, i: int) -> float:
        t0 = time.perf_counter()
        async with client.stream(
            "POST",
            "http://testserver/v1/chat/completions",
            headers={"Authorization": "Bearer tmt_live_bench"},
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": f"Benchmark #{i}"}],
            },
        ) as resp:
            resp.raise_for_status()
            async for _ in resp.aiter_bytes():
                pass
        return (time.perf_counter() - t0) * 1000.0

    async with httpx.AsyncClient(transport=transport) as client:
        # Warm up 1 request
        await _one(client, -1)
        return await asyncio.gather(*[_one(client, i) for i in range(concurrency)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Tomato Gateway 50-SSE Load Test")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--in-process", action="store_true", help="Benchmark Gateway ASGI overhead in-process")
    args = parser.parse_args()

    if args.in_process or not args.api_key:
        mode = "in-process (zero-latency mock provider)"
        latencies = asyncio.run(run_in_process_benchmark(args.concurrency))
    else:
        mode = f"live ({args.url})"
        latencies = asyncio.run(run_live_load_test(args.url, args.api_key, args.concurrency))

    latencies.sort()
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)
    print(f"Mode:        {mode}")
    print(f"Streams:     {len(latencies)} concurrent SSE")
    print(f"p50:         {p50:.2f} ms")
    print(f"p95:         {p95:.2f} ms (target < 50.00 ms)")
    print(f"p99:         {p99:.2f} ms")
    print(f"max:         {latencies[-1]:.2f} ms")
    assert p95 < 50.0, f"p95 overhead {p95:.2f} ms exceeded 50 ms!"
    print("PASS: Gateway SSE overhead p95 < 50 ms")


if __name__ == "__main__":
    main()

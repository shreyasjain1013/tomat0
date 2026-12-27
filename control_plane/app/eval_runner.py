import json
import time
from typing import Any

import asyncpg
import httpx

from app.config import settings
from app.prompts import render_prompt_template

MODEL_PRICING_USD: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-flash": (0.075, 0.30),
}

DEFAULT_EVAL_DATASET: list[dict[str, Any]] = [
    {
        "variables": {"customer_issue": "Item arrived damaged after 2 days", "order_status": "delivered"},
        "expected": "approved",
    },
    {
        "variables": {"customer_issue": "Changed my mind 45 days after delivery", "order_status": "delivered"},
        "expected": "denied",
    },
    {
        "variables": {"customer_issue": "Wrong size shipped yesterday", "order_status": "delivered"},
        "expected": "approved",
    },
]


def _cost_inr(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_r, out_r = MODEL_PRICING_USD.get(model, (0.15, 0.60))
    return round(((prompt_tokens * in_r + completion_tokens * out_r) / 1_000_000.0) * settings.usd_to_inr, 6)


async def run_prompt_eval(
    pool: asyncpg.Pool,
    *,
    prompt_slug: str,
    versions: list[int],
    models: list[str],
    dataset_name: str,
    dataset: list[dict[str, Any]] | None,
    api_key: str,
) -> None:
    """Background eval runner comparing prompt versions across models via the Gateway."""
    cases = dataset or DEFAULT_EVAL_DATASET

    async with httpx.AsyncClient(timeout=httpx.Timeout(45.0)) as client:
        for version in versions:
            row = await pool.fetchrow(
                "SELECT template FROM prompts WHERE slug = $1 AND version = $2",
                prompt_slug,
                version,
            )
            if not row:
                continue
            template = str(row["template"])

            for model in models:
                latencies: list[float] = []
                total_cost = 0.0
                correct = 0
                details: list[dict[str, Any]] = []

                for case in cases:
                    rendered = render_prompt_template(template, case.get("variables") or {})
                    expected = str(case.get("expected", "")).strip().lower()
                    t0 = time.perf_counter()
                    output_text = ""
                    cost = 0.0
                    status_code = 200
                    try:
                        resp = await client.post(
                            f"{settings.gateway_url}/v1/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}"},
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": rendered}],
                                "temperature": 0.0,
                            },
                        )
                        status_code = resp.status_code
                        if resp.status_code == 200:
                            data = resp.json()
                            output_text = str(
                                ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                            )
                            usage = data.get("usage") or {}
                            cost = _cost_inr(
                                model,
                                int(usage.get("prompt_tokens", 0)),
                                int(usage.get("completion_tokens", 0)),
                            )
                    except Exception as exc:
                        status_code = 500
                        output_text = str(exc)

                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    latencies.append(elapsed_ms)
                    total_cost += cost
                    passed = bool(expected and expected in output_text.lower() and status_code == 200)
                    if passed:
                        correct += 1
                    details.append(
                        {
                            "expected": expected,
                            "output": output_text[:300],
                            "passed": passed,
                            "latency_ms": round(elapsed_ms, 2),
                            "cost_inr": cost,
                            "status_code": status_code,
                        }
                    )

                accuracy = (correct / len(cases)) if cases else 0.0
                avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
                await pool.execute(
                    """
                    INSERT INTO eval_runs (
                        prompt_slug, version, model, dataset_name,
                        accuracy, avg_latency_ms, total_cost_inr, details
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
                    """,
                    prompt_slug,
                    version,
                    model,
                    dataset_name,
                    round(accuracy, 4),
                    round(avg_latency, 2),
                    round(total_cost, 6),
                    json.dumps(details),
                )

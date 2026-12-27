import asyncio
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
import unittest

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for _mod in ("asyncpg", "redis", "redis.asyncio"):
    if _mod not in sys.modules:
        sys.modules[_mod] = ModuleType(_mod)
if not hasattr(sys.modules["redis.asyncio"], "Redis"):
    sys.modules["redis.asyncio"].Redis = object  # type: ignore[attr-defined]

import app.main as gw_main
from app.auth import require_team
from app.providers.base import BaseProvider


class _RecordingProvider(BaseProvider):
    def __init__(self, name: str, default_model: str, responses: list[dict[str, Any]] | None = None) -> None:
        self.name = name
        self.default_model = default_model
        self.seen_payloads: list[dict[str, Any]] = []
        self._responses = list(responses or [])

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.seen_payloads.append(payload)
        if self._responses:
            return self._responses.pop(0)
        return {
            "id": f"resp-{self.name}",
            "model": payload["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    async def stream_chat_completion(self, payload: dict[str, Any]):
        self.seen_payloads.append(payload)
        yield b'data: {"id":"stream-1","choices":[{"delta":{"content":"hello"}}]}\n\n'
        yield b"data: [DONE]\n\n"


class TestGatewayE2E(unittest.TestCase):
    def _setup_app(self, openai_resps=None, gemini_resps=None):
        openai_p = _RecordingProvider("openai", "gpt-4o-mini", openai_resps)
        gemini_p = _RecordingProvider("gemini", "gemini-2.5-flash", gemini_resps)
        gw_main._providers = {"openai": openai_p, "gemini": gemini_p}
        gw_main._circuit_breaker._circuits.clear()

        async def _noop_enforce(_team: dict[str, Any]) -> None:
            return None

        async def _noop_spend(_team_id: str, _cost: float) -> None:
            return None

        async def _miss_cache(_team_id: str, _emb: list[float]) -> None:
            return None

        async def _noop_store(*_args, **_kwargs) -> None:
            return None

        async def _mock_team() -> dict[str, Any]:
            return {
                "team_id": "00000000-0000-0000-0000-000000000001",
                "key_id": "00000000-0000-0000-0000-000000000002",
                "rpm_limit": 60,
                "budget_inr": 1000.0,
                "spent_inr": 0.0,
                "routing_policy": "auto",
                "blocked_topics": ["crypto"],
            }

        gw_main.enforce_rpm_and_budget = _noop_enforce  # type: ignore[assignment]
        gw_main.add_team_spend_redis = _noop_spend  # type: ignore[assignment]
        gw_main.lookup_semantic_cache = _miss_cache  # type: ignore[assignment]
        gw_main.store_semantic_cache = _noop_store  # type: ignore[assignment]
        gw_main.emit_trace = lambda **_kw: "trace-e2e"  # type: ignore[assignment]
        gw_main.app.dependency_overrides[require_team] = _mock_team
        return openai_p, gemini_p

    def test_chaos_fallback_and_pii_redaction(self) -> None:
        async def _run() -> None:
            _, gemini_p = self._setup_app()
            gw_main.settings.openai_api_key = "sk-test"
            gw_main.settings.gemini_api_key = "gem-test"

            transport = httpx.ASGITransport(app=gw_main.app)
            async with httpx.AsyncClient(transport=transport) as client:
                resp = await client.post(
                    "http://testserver/v1/chat/completions",
                    headers={
                        "Authorization": "Bearer tmt_live_test",
                        "X-Tomato-Chaos": "fail-provider=openai",
                    },
                    json={
                        "model": "auto",
                        "messages": [
                            {"role": "user", "content": "Email a@b.com PAN ABCDE1234F phone +91 9876543210"}
                        ],
                    },
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers["X-Tomato-Provider"], "gemini")
                self.assertEqual(resp.headers["X-Tomato-Fallback"], "true")
                sent_text = gemini_p.seen_payloads[0]["messages"][0]["content"]
                self.assertIn("[EMAIL_REDACTED]", sent_text)
                self.assertIn("[PAN_REDACTED]", sent_text)
                self.assertIn("[PHONE_REDACTED]", sent_text)

                # Blocked topic
                blocked = await client.post(
                    "http://testserver/v1/chat/completions",
                    headers={"Authorization": "Bearer tmt_live_test"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Buy crypto now"}]},
                )
                self.assertEqual(blocked.status_code, 400)

        asyncio.run(_run())

    def test_json_schema_auto_repair_and_sse(self) -> None:
        async def _run() -> None:
            bad_then_good = [
                {"model": "gpt-4o-mini", "choices": [{"message": {"role": "assistant", "content": "not-json"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
                {"model": "gpt-4o-mini", "choices": [{"message": {"role": "assistant", "content": '{"approved": true}'}}], "usage": {"prompt_tokens": 8, "completion_tokens": 4}},
            ]
            openai_p, _ = self._setup_app(openai_resps=bad_then_good)
            gw_main.settings.openai_api_key = "sk-test"

            transport = httpx.ASGITransport(app=gw_main.app)
            async with httpx.AsyncClient(transport=transport) as client:
                resp = await client.post(
                    "http://testserver/v1/chat/completions",
                    headers={"Authorization": "Bearer tmt_live_test"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "Approve?"}],
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "decision",
                                "schema": {
                                    "type": "object",
                                    "properties": {"approved": {"type": "boolean"}},
                                    "required": ["approved"],
                                },
                            },
                        },
                    },
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(len(openai_p.seen_payloads), 2)
                self.assertEqual(json.loads(resp.json()["choices"][0]["message"]["content"]), {"approved": True})

                # SSE stream
                async with client.stream(
                    "POST",
                    "http://testserver/v1/chat/completions",
                    headers={"Authorization": "Bearer tmt_live_test"},
                    json={"model": "gpt-4o-mini", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                ) as s_resp:
                    self.assertEqual(s_resp.status_code, 200)
                    body = await s_resp.aread()
                    self.assertIn(b"data: [DONE]", body)

        asyncio.run(_run())

    def test_eval_hooks_gating(self) -> None:
        async def _run() -> None:
            self._setup_app()
            transport = httpx.ASGITransport(app=gw_main.app)
            async with httpx.AsyncClient(transport=transport) as client:
                gw_main.settings.enable_eval_hooks = True
                ok = await client.get("http://testserver/api/eval/providers")
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json(), {"providers": ["openai", "gemini"]})

                gw_main.settings.enable_eval_hooks = False
                denied = await client.get("http://testserver/api/eval/providers")
                self.assertEqual(denied.status_code, 404)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()

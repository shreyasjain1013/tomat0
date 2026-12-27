import sys
from pathlib import Path
from types import ModuleType
import unittest

from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for _mod in ("asyncpg", "redis", "redis.asyncio"):
    if _mod not in sys.modules:
        sys.modules[_mod] = ModuleType(_mod)
if not hasattr(sys.modules["redis.asyncio"], "Redis"):
    sys.modules["redis.asyncio"].Redis = object  # type: ignore[attr-defined]

from app.guardrails import (
    build_repair_payload,
    check_blocked_topics,
    redact_messages,
    redact_pii_text,
    validate_response_format,
)
from app.schemas import ChatCompletionRequest
from app.semantic_cache import embed_text_sync, should_bypass_cache


class TestPhase3(unittest.TestCase):
    def test_pii_redaction(self) -> None:
        text = (
            "Call +91 9876543210 or 9876543210, email alice.bob@example.co.in, "
            "PAN ABCDE1234F, Aadhaar 1234 5678 9012 and 987654321012."
        )
        redacted = redact_pii_text(text)
        self.assertNotIn("9876543210", redacted)
        self.assertNotIn("alice.bob@example.co.in", redacted)
        self.assertNotIn("ABCDE1234F", redacted)
        self.assertNotIn("1234 5678 9012", redacted)
        self.assertNotIn("987654321012", redacted)
        self.assertIn("[PHONE_REDACTED]", redacted)
        self.assertIn("[EMAIL_REDACTED]", redacted)
        self.assertIn("[PAN_REDACTED]", redacted)
        self.assertEqual(redacted.count("[AADHAAR_REDACTED]"), 2)

        msgs = redact_messages([{"role": "user", "content": "My PAN is ABCDE1234F"}])
        self.assertEqual(msgs[0]["content"], "My PAN is [PAN_REDACTED]")

    def test_blocked_topics(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            check_blocked_topics(
                [{"role": "user", "content": "How do I buy crypto derivatives?"}],
                ["crypto", "gambling"],
            )
        self.assertEqual(ctx.exception.status_code, 400)

        check_blocked_topics(
            [{"role": "user", "content": "Tell me about refund policy"}],
            ["crypto", "gambling"],
        )

    def test_json_schema_validation_and_repair(self) -> None:
        fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": "refund_decision",
                "schema": {
                    "type": "object",
                    "properties": {"approved": {"type": "boolean"}},
                    "required": ["approved"],
                },
            },
        }
        bad = {"choices": [{"message": {"content": "not json"}}]}
        ok, err = validate_response_format(bad, fmt)
        self.assertFalse(ok)
        self.assertIsNotNone(err)

        repair = build_repair_payload({"messages": [{"role": "user", "content": "hi"}], "response_format": fmt}, "not json", err or "")
        self.assertEqual(repair["temperature"], 0.0)
        self.assertEqual(repair["messages"][-1]["role"], "user")

        good = {"choices": [{"message": {"content": '{"approved": true}'}}]}
        ok2, err2 = validate_response_format(good, fmt)
        self.assertTrue(ok2)
        self.assertIsNone(err2)

    def test_cache_bypass_and_embedding_dim(self) -> None:
        self.assertTrue(should_bypass_cache(ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], stream=True)))
        self.assertTrue(should_bypass_cache(ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], tools=[{"type": "function"}])))
        self.assertTrue(should_bypass_cache(ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], temperature=0.7)))
        self.assertFalse(should_bypass_cache(ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], temperature=0.2)))

        vec = embed_text_sync("Where is my refund?")
        self.assertEqual(len(vec), 384)


if __name__ == "__main__":
    unittest.main()

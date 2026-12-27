import asyncio
import sys
from pathlib import Path
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.circuit_breaker import CircuitBreakerRegistry, CircuitState
from app.pricing import calculate_cost_inr
from app.router import resolve_candidate_routes


class TestPhase2(unittest.TestCase):
    def test_circuit_breaker_transitions(self) -> None:
        async def _run() -> None:
            cb = CircuitBreakerRegistry(failure_threshold=3, recovery_timeout_s=0.05)
            self.assertTrue(await cb.can_execute("openai"))
            await cb.record_failure("openai")
            await cb.record_failure("openai")
            self.assertEqual(cb.get_status("openai")["state"], CircuitState.CLOSED.value)
            await cb.record_failure("openai")
            self.assertEqual(cb.get_status("openai")["state"], CircuitState.OPEN.value)
            self.assertFalse(await cb.can_execute("openai"))

            await asyncio.sleep(0.06)
            self.assertTrue(await cb.can_execute("openai"))
            self.assertEqual(cb.get_status("openai")["state"], CircuitState.HALF_OPEN.value)
            await cb.record_failure("openai")
            self.assertEqual(cb.get_status("openai")["state"], CircuitState.OPEN.value)

            await asyncio.sleep(0.06)
            self.assertTrue(await cb.can_execute("openai"))
            await cb.record_success("openai")
            self.assertEqual(cb.get_status("openai")["state"], CircuitState.CLOSED.value)

        asyncio.run(_run())

    def test_policy_routing(self) -> None:
        self.assertEqual(
            resolve_candidate_routes("auto", {"routing_policy": "cheapest"})[0],
            ("gemini", "gemini-2.5-flash"),
        )
        self.assertEqual(
            resolve_candidate_routes("auto", {"routing_policy": "quality"})[0],
            ("openai", "gpt-4o-mini"),
        )
        self.assertEqual(
            resolve_candidate_routes("gpt-4o-mini", {"routing_policy": "cheapest"}),
            [("openai", "gpt-4o-mini"), ("gemini", "gemini-2.5-flash")],
        )
        self.assertEqual(
            resolve_candidate_routes("unknown-model", {"routing_policy": "fastest"})[0],
            ("gemini", "gemini-2.5-flash"),
        )

    def test_pricing_inr(self) -> None:
        cost = calculate_cost_inr("gpt-4o-mini", 1000, 500)
        self.assertGreater(cost, 0)


if __name__ == "__main__":
    unittest.main()

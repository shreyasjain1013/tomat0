import json
import sys
from pathlib import Path
from types import ModuleType
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "control_plane"))
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "trace_worker"))

for _mod in ("asyncpg", "redis", "redis.asyncio"):
    if _mod not in sys.modules:
        sys.modules[_mod] = ModuleType(_mod)
if not hasattr(sys.modules["redis.asyncio"], "Redis"):
    sys.modules["redis.asyncio"].Redis = object  # type: ignore[attr-defined]

from app.prompts import render_prompt_template
from refund_agent import execute_tool, get_order, issue_refund
from worker import calculate_cost_inr


class TestPhase4And5(unittest.TestCase):
    def test_prompt_template_rendering(self) -> None:
        tpl = "Issue: {{customer_issue}} | Status: {{ order_status }} | Missing: {{unknown}}"
        rendered = render_prompt_template(tpl, {"customer_issue": "Damaged", "order_status": "delivered"})
        self.assertEqual(rendered, "Issue: Damaged | Status: delivered | Missing: {{unknown}}")

    def test_trace_worker_cost_calculation(self) -> None:
        cost_gpt = calculate_cost_inr("gpt-4o-mini", 1000, 500)
        cost_gem = calculate_cost_inr("gemini-2.5-flash", 1000, 500)
        self.assertGreater(cost_gpt, cost_gem)
        self.assertGreater(cost_gem, 0)

    def test_refund_agent_tools(self) -> None:
        order = get_order("ORD-1001")
        self.assertEqual(order["status"], "delivered")

        res_ok = json.loads(
            execute_tool("issue_refund", json.dumps({"order_id": "ORD-1001", "reason": "Damaged", "amount_inr": 4999}))
        )
        self.assertEqual(res_ok["status"], "refunded")

        res_ineligible = issue_refund("ORD-1002", "Changed mind", 1899.0)
        self.assertEqual(res_ineligible["status"], "ineligible")


if __name__ == "__main__":
    unittest.main()

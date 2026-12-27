"""Reference Refund-Resolution Agent (M8).

Talks exclusively through the Tomato AI Gateway (/v1/chat/completions)
with OpenAI-compatible function tools (get_order, issue_refund).
"""

import argparse
import json
import os
from typing import Any

import httpx

GATEWAY_URL = os.getenv("TOMATO_GATEWAY_URL", "http://localhost:8000")
API_KEY = os.getenv("TOMATO_API_KEY", "")

# Mock Orders Database
ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer": "Aarav Sharma",
        "item": "Wireless Mechanical Keyboard",
        "amount_inr": 4999.0,
        "status": "delivered",
        "days_since_delivery": 3,
        "refunded": False,
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer": "Priya Nair",
        "item": "USB-C Hub",
        "amount_inr": 1899.0,
        "status": "delivered",
        "days_since_delivery": 42,
        "refunded": False,
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer": "Rohan Verma",
        "item": "4K Monitor",
        "amount_inr": 24999.0,
        "status": "in_transit",
        "days_since_delivery": 0,
        "refunded": False,
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order by order_id in the orders database.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund for an eligible order (delivered within 14 days).",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "amount_inr": {"type": "number"},
                },
                "required": ["order_id", "reason", "amount_inr"],
            },
        },
    },
]


def get_order(order_id: str) -> dict[str, Any]:
    order = ORDERS_DB.get(order_id)
    if not order:
        return {"error": f"Order {order_id} not found"}
    return order


def issue_refund(order_id: str, reason: str, amount_inr: float) -> dict[str, Any]:
    order = ORDERS_DB.get(order_id)
    if not order:
        return {"error": f"Order {order_id} not found"}
    if order["refunded"]:
        return {"status": "already_refunded", "order_id": order_id}
    if order["status"] != "delivered" or order["days_since_delivery"] > 14:
        return {
            "status": "ineligible",
            "order_id": order_id,
            "reason": "Refunds are only allowed within 14 days of delivery.",
        }
    refund_amount = min(float(amount_inr), float(order["amount_inr"]))
    order["refunded"] = True
    order["refund_amount_inr"] = refund_amount
    order["refund_reason"] = reason
    return {"status": "refunded", "order_id": order_id, "amount_inr": refund_amount, "reason": reason}


def execute_tool(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json or "{}")
    if name == "get_order":
        result = get_order(args["order_id"])
    elif name == "issue_refund":
        result = issue_refund(args["order_id"], args["reason"], float(args["amount_inr"]))
    else:
        result = {"error": f"Unknown tool: {name}"}
    return json.dumps(result)


def run_refund_agent(user_query: str, model: str = "auto", api_key: str = API_KEY) -> dict[str, Any]:
    if not api_key:
        raise ValueError("TOMATO_API_KEY is required")

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a refund-resolution agent. Always inspect the order with get_order first. "
                "Only call issue_refund if the order is delivered and days_since_delivery <= 14."
            ),
        },
        {"role": "user", "content": user_query},
    ]
    traces: list[dict[str, str]] = []

    with httpx.Client(timeout=httpx.Timeout(45.0)) as client:
        for _ in range(5):
            resp = client.post(
                f"{GATEWAY_URL}/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": messages,
                    "tools": TOOLS,
                    "tool_choice": "auto",
                },
            )
            resp.raise_for_status()
            traces.append(
                {
                    "trace_id": resp.headers.get("X-Tomato-Trace-Id", ""),
                    "provider": resp.headers.get("X-Tomato-Provider", ""),
                    "model": resp.headers.get("X-Tomato-Model", ""),
                }
            )
            msg = resp.json()["choices"][0]["message"]
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return {"answer": msg.get("content", ""), "traces": traces}

            for tc in tool_calls:
                fn = tc["function"]
                tool_output = execute_tool(fn["name"], fn.get("arguments", "{}"))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": tool_output,
                    }
                )

    return {"answer": "Max tool iterations reached.", "traces": traces}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tomato Reference Refund Agent")
    parser.add_argument("query", nargs="?", default="Please refund order ORD-1001, the keyboard arrived damaged.")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--api-key", default=API_KEY)
    args = parser.parse_args()
    output = run_refund_agent(args.query, model=args.model, api_key=args.api_key)
    print(json.dumps(output, indent=2))

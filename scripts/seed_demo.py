"""Seed demo team, versioned prompts (v1 & v2), and sample eval run."""

import argparse
import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Tomato AI demo data")
    parser.add_argument("--gateway", default="http://localhost:8000")
    parser.add_argument("--control-plane", default="http://localhost:8001")
    args = parser.parse_args()

    with httpx.Client(timeout=15.0) as client:
        # 1. Create a demo team via Control Plane
        team_resp = client.post(
            f"{args.control_plane}/api/teams",
            json={
                "name": "refund-ops",
                "rpm_limit": 60,
                "budget_inr": 500.0,
                "routing_policy": "auto",
                "blocked_topics": ["crypto", "gambling"],
            },
        )
        team_resp.raise_for_status()
        team = team_resp.json()
        print("Created team:", team["name"], "API Key:", team["api_key"])

        # 2. Create v1 and v2 prompts for refund-triage
        v1 = client.post(
            f"{args.control_plane}/api/prompts",
            json={
                "slug": "refund-triage",
                "template": "Decide if refund is approved or denied for: {{customer_issue}} (status: {{order_status}}).",
                "is_live": True,
            },
        ).json()
        v2 = client.post(
            f"{args.control_plane}/api/prompts",
            json={
                "slug": "refund-triage",
                "template": (
                    "Policy: Approve refunds only for damaged/wrong items within 14 days of delivery; "
                    "otherwise deny. Reply with 'approved' or 'denied'.\n"
                    "Issue: {{customer_issue}}\nStatus: {{order_status}}"
                ),
                "is_live": False,
            },
        ).json()
        print(f"Created prompts: {v1['slug']} v{v1['version']} (live={v1['is_live']}), v{v2['version']} (live={v2['is_live']})")

        # 3. Trigger background eval comparing v1 vs v2
        eval_resp = client.post(
            f"{args.control_plane}/api/evals/run",
            json={
                "prompt_slug": "refund-triage",
                "versions": [v1["version"], v2["version"]],
                "models": ["gpt-4o-mini", "gemini-2.5-flash"],
                "dataset_name": "refund-triage-v1",
                "api_key": team["api_key"],
            },
        )
        eval_resp.raise_for_status()
        print("Triggered eval run:", eval_resp.json())


if __name__ == "__main__":
    main()

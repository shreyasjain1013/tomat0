from typing import Any

from app.config import settings

POLICY_ROUTES: dict[str, list[tuple[str, str]]] = {
    "cheapest": [("gemini", "gemini-2.5-flash"), ("openai", "gpt-4o-mini")],
    "fastest": [("gemini", "gemini-2.5-flash"), ("openai", "gpt-4o-mini")],
    "quality": [("openai", "gpt-4o-mini"), ("gemini", "gemini-2.5-flash")],
    "auto": [("openai", "gpt-4o-mini"), ("gemini", "gemini-2.5-flash")],
}


def resolve_candidate_routes(requested_model: str, team: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ordered (provider, model) candidates for primary + fallback routing."""
    lowered = requested_model.lower()
    if lowered.startswith(("gpt-", "o1", "o3", "o4")):
        return [("openai", requested_model), ("gemini", "gemini-2.5-flash")]
    if lowered.startswith("gemini-"):
        return [("gemini", requested_model), ("openai", "gpt-4o-mini")]

    policy = team.get("routing_policy", "auto")
    routes = list(POLICY_ROUTES.get(policy, POLICY_ROUTES["auto"]))

    # If only one provider key is configured, prefer it first for policy-based routing.
    configured = {
        "openai": bool(settings.openai_api_key),
        "gemini": bool(settings.gemini_api_key),
    }
    if any(configured.values()):
        routes.sort(key=lambda item: 0 if configured.get(item[0], False) else 1)
    return routes

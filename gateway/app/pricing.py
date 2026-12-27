from app.config import settings

# Cost per 1M tokens in USD: (input_usd_per_1m, output_usd_per_1m)
MODEL_PRICING_USD: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 5.00),
}

DEFAULT_PRICING_USD = (0.15, 0.60)


def calculate_cost_inr(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_USD.get(model, DEFAULT_PRICING_USD)
    usd = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(usd * settings.usd_to_inr, 6)

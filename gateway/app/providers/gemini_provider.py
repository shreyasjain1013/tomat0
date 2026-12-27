import httpx

from app.config import settings
from app.providers.base import OpenAICompatibleProvider


def create_gemini_provider(client: httpx.AsyncClient) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=settings.gemini_api_key,
        default_model="gemini-2.5-flash",
        client=client,
    )

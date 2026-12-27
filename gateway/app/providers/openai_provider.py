import httpx

from app.config import settings
from app.providers.base import OpenAICompatibleProvider


def create_openai_provider(client: httpx.AsyncClient) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="openai",
        base_url="https://api.openai.com/v1",
        api_key=settings.openai_api_key,
        default_model="gpt-4o-mini",
        client=client,
    )

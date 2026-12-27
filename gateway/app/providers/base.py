from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any
import httpx


class ProviderError(Exception):
    def __init__(self, provider: str, status_code: int, message: str) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.message = message
        self.retryable = status_code == 429 or status_code >= 500


class BaseProvider(ABC):
    name: str
    default_model: str

    @abstractmethod
    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute a non-streaming chat completion request."""

    @abstractmethod
    def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        """Execute a streaming SSE chat completion request."""


class OpenAICompatibleProvider(BaseProvider):
    """Shared async client for OpenAI-compatible chat completion endpoints."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        default_model: str,
        client: httpx.AsyncClient,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.default_model = default_model
        self.client = client

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError(self.name, 503, f"API key not configured for provider '{self.name}'")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = {**payload, "stream": False}
        try:
            resp = await self.client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=body,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, 504, f"{self.name} request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, 502, f"{self.name} transport error: {exc}") from exc

        if resp.status_code >= 400:
            raise ProviderError(self.name, resp.status_code, resp.text)
        return resp.json()

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        body = {**payload, "stream": True}
        body.setdefault("stream_options", {"include_usage": True})
        headers = self._headers()

        try:
            async with self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=body,
            ) as resp:
                if resp.status_code >= 400:
                    err_body = await resp.aread()
                    raise ProviderError(self.name, resp.status_code, err_body.decode("utf-8", errors="replace"))
                async for line in resp.aiter_lines():
                    if line:
                        yield f"{line}\n\n".encode("utf-8")
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, 504, f"{self.name} stream timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, 502, f"{self.name} stream transport error: {exc}") from exc

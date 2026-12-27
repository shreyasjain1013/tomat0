from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[dict[str, Any]]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None


class EvalTeamCreateRequest(BaseModel):
    rpm: int | None = Field(default=60, ge=1)
    budget_inr: float | None = Field(default=1000.0, ge=0.0)
    blocked_topics: list[str] | None = Field(default_factory=list)

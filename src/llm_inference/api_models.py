import time
import uuid

from typing import Any

from pydantic import BaseModel


class Message(BaseModel):
    role: str
    content: str | list[dict[str, Any]]


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int = 50
    max_completion_tokens: int | None = None
    temperature: float = 1.0
    top_p: float | None = None
    stream: bool = False
    stop: str | list[str] | None = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatMessage(BaseModel):
    role: str
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


class DeltaMessage(BaseModel):
    role: str | None = None
    content: str | None = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "llm-inference"


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


class ErrorResponse(BaseModel):
    message: str
    type: str = "invalid_request_error"
    code: int | None = None


class ErrorBody(BaseModel):
    error: ErrorResponse


def make_id() -> str:
    suffix = uuid.uuid4().hex[:12]
    return f"chatcmpl-{suffix}"


def make_timestamp() -> int:
    return int(time.time())

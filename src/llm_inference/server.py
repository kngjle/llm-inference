import asyncio
from collections.abc import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from llm_inference.api_models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    DeltaMessage,
    ErrorBody,
    ErrorResponse,
    Message,
    ModelInfo,
    ModelList,
    StreamChoice,
    Usage,
    make_id,
    make_timestamp,
)
from llm_inference.chat_template import apply_chat_template, load_chat_template
from llm_inference.llm import LLM


def create_app(model_name: str, device: str | None = None) -> FastAPI:
    llm = LLM(model_name, device=device)
    repo_id = _resolve_repo_id_for_template(model_name)
    chat_template = load_chat_template(repo_id)

    app = FastAPI(title="LLM Inference API", version="0.1.0")

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model_name}

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/v1/models")
    async def list_models():
        return ModelList(
            data=[
                ModelInfo(
                    id=model_name,
                    created=make_timestamp(),
                )
            ]
        )

    @app.get("/v1/models/{model_id}")
    async def get_model(model_id: str):
        if model_id != model_name:
            raise HTTPException(
                status_code=404,
                detail=ErrorBody(
                    error=ErrorResponse(message=f"Model '{model_id}' not found", code=404)
                ).model_dump(),
            )
        return ModelInfo(id=model_name, created=make_timestamp())

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest):
        if body.model != model_name:
            raise HTTPException(
                status_code=404,
                detail=ErrorBody(
                    error=ErrorResponse(message=f"Model '{body.model}' not found", code=404)
                ).model_dump(),
            )

        prompt = apply_chat_template(
            _normalize_messages(body.messages),
            chat_template,
        )

        if body.stream:
            return await _stream_response(llm, body, prompt)

        return _non_stream_response(llm, body, prompt)

    return app


def _resolve_repo_id_for_template(model_name: str) -> str:
    from llm_inference.hub.config import resolve_repo_id

    repo_id = resolve_repo_id(model_name)
    if repo_id == model_name:
        return model_name
    return repo_id


def _normalize_messages(messages: list[Message]) -> list[dict]:
    result = []
    for m in messages:
        d = m.model_dump()
        if isinstance(d["content"], list):
            texts = []
            for part in d["content"]:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text", ""))
            d["content"] = "".join(texts)
        result.append(d)
    return result


def _resolve_max_tokens(body: ChatCompletionRequest) -> int:
    if body.max_completion_tokens is not None:
        return body.max_completion_tokens
    return body.max_tokens


def _non_stream_response(
    llm: LLM, body: ChatCompletionRequest, prompt: str
) -> ChatCompletionResponse:
    prompt_tokens = len(llm.tokenizer.encode(prompt))
    output = llm.generate(
        prompt,
        max_tokens=_resolve_max_tokens(body),
        temperature=body.temperature,
        top_p=body.top_p,
        stop=body.stop,
    )
    completion_tokens = len(llm.tokenizer.encode(output)) - prompt_tokens
    if completion_tokens < 0:
        completion_tokens = 0

    resp_id = make_id()
    now = make_timestamp()

    return ChatCompletionResponse(
        id=resp_id,
        created=now,
        model=body.model,
        choices=[
            Choice(
                message=ChatMessage(role="assistant", content=output),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


async def _stream_response(
    llm: LLM, body: ChatCompletionRequest, prompt: str
) -> StreamingResponse:
    resp_id = make_id()
    now = make_timestamp()

    async def event_generator() -> AsyncGenerator[str, None]:
        yield _sse_data(
            ChatCompletionChunk(
                id=resp_id,
                created=now,
                model=body.model,
                choices=[
                    StreamChoice(delta=DeltaMessage(role="assistant"), finish_reason=None)
                ],
            )
        )

        full_text = ""
        for delta in llm.generate_stream(
            prompt,
            max_tokens=_resolve_max_tokens(body),
            temperature=body.temperature,
            top_p=body.top_p,
            stop=body.stop,
        ):
            full_text += delta
            yield _sse_data(
                ChatCompletionChunk(
                    id=resp_id,
                    created=now,
                    model=body.model,
                    choices=[
                        StreamChoice(delta=DeltaMessage(content=delta), finish_reason=None)
                    ],
                )
            )
            await asyncio.sleep(0)

        yield _sse_data(
            ChatCompletionChunk(
                id=resp_id,
                created=now,
                model=body.model,
                choices=[StreamChoice(delta=DeltaMessage(), finish_reason="stop")],
            )
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _sse_data(chunk: ChatCompletionChunk) -> str:
    return f"data: {chunk.model_dump_json()}\n\n"

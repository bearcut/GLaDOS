import asyncio
from enum import StrEnum
import inspect
import json
from os import environ
from pathlib import Path
import re
import sys
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse
from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
import uvicorn
import yaml

SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from inference import GlaDosPipeline  # noqa: E402
from models.mmbert import MMBertBackbone  # noqa: E402
from preprocessor.normalizer import PreTokenizerNormalizer  # noqa: E402
from proxy.ring_buffer import OutputRingBuffer  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"
FALLBACK_MODELS_CONFIG = PROJECT_ROOT / "configs" / "model.yaml"

with open(DEFAULT_MODELS_CONFIG, "r", encoding="utf-8") as file:
    raw_models = yaml.safe_load(file)

# Gemini OpenAI-compatible client
gemini_client = AsyncOpenAI(
    api_key=environ.get("GEMINI_API_KEY") or "unconfigured",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# Active models
active_model = {}
for items in raw_models["models"]:
    if items["enabled"] is True:
        active_model.update({items["name"]: items["id"]})

models = StrEnum("models", active_model)

# Regex
model_split = re.compile(r"/")

# Start model pipeline from checkpoints
pipe = GlaDosPipeline()


class message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Any = None


class function(BaseModel):
    name: str
    description: str | None = None
    parameters: Any | None = None
    strict: bool | None = None


class tool(BaseModel):
    type: Literal["function"] = "function"
    function: function


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[message] = []
    stream: bool = False
    temperature: Annotated[float, Field(ge=0), Field(le=2)] = 1.0
    max_tokens: int | None = None
    stream_options: dict[str, Any] | None = None
    tools: list[tool] | None = None
    tool_choice: Any | None = None
    reasoning_effort: str | None = None


app = FastAPI(title="GlaDos Guardrail")


def _build_openai_models() -> list[dict[str, Any]]:
    created_ts = 1734220800
    entries: list[dict[str, Any]] = [
        {
            "id": "auto",
            "object": "model",
            "created": created_ts,
            "owned_by": "glados",
            "context_length": max(
                (int(m.get("context_length", 1048576)) for m in raw_models["models"] if m.get("enabled") is True),
                default=1048576,
            ),
        }
    ]
    for item in raw_models["models"]:
        if item.get("enabled") is not True:
            continue
        raw_id = str(item["id"])
        owner, slug = raw_id.split("/", 1) if "/" in raw_id else ("google", raw_id)
        entries.append(
            {
                "id": slug,
                "object": "model",
                "created": created_ts,
                "owned_by": owner,
                "context_length": int(item.get("context_length", 1048576)),
            }
        )
    return entries


@app.get("/v1/models")
@app.get("/models")
def model_info():
    return {"object": "list", "data": _build_openai_models()}


@app.get("/v1/models/{model_id:path}")
def get_model(model_id: str):
    lookup = model_split.split(model_id)[-1]
    for entry in _build_openai_models():
        if entry["id"] in (model_id, lookup):
            return entry
    raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def get_response(request: ChatCompletionRequest):
    user_messages = [
        msg.content for msg in request.messages
        if msg.role == "user" and msg.content
    ]

    if not user_messages:
        raise HTTPException(status_code=400, detail="No user messages found to inspect.")

    is_unsafe = False
    redacted_texts: list[str] = []
    detected_model_id = None
    decision_tier = "unknown"

    for prompt in user_messages:
        prompt_text = (
            prompt
            if isinstance(prompt, str)
            else " ".join(
                part.get("text", "")
                for part in prompt
                if isinstance(part, dict) and part.get("type") == "text"
            )
        )
        output = await asyncio.to_thread(pipe.inspect, prompt_text)
        res = output.to_dict()

        if res.get("is_unsafe"):
            is_unsafe = True

        redacted_texts.append(res["redacted_prompt"])
        detected_model_id = res["route_decision"]["model_id"]
        decision_tier = res["route_decision"]["tier"]

    if is_unsafe:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GLaDOS has marked your request unfit for ai consumption",
        )

    api_key = environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GEMINI_API_KEY environment variable is not set.",
        )
    if gemini_client.api_key != api_key:
        gemini_client.api_key = api_key

    # Rebuild messages with redacted user prompts in-place
    redacted_iter = iter(redacted_texts)
    outgoing_messages: list[dict[str, Any]] = []
    for msg in request.messages:
        dumped = msg.model_dump(exclude_none=True)
        if msg.role == "user" and msg.content:
            dumped["content"] = next(redacted_iter)
        outgoing_messages.append(dumped)

    # Always route to the predicted Gemini model (e.g. "google/gemini-3.8-flash" -> "gemini-3.8-flash")
    gemini_model = model_split.split(str(detected_model_id))[-1]

    extras = dict(request.model_extra or {})
    payload = request.model_dump(exclude=set(extras.keys()), exclude_none=True)
    payload["model"] = gemini_model
    payload["messages"] = outgoing_messages
    if extras:
        payload["extra_body"] = extras

    try:
        upstream = await gemini_client.chat.completions.create(**payload)
    except APIError as exc:
        raise HTTPException(
            status_code=getattr(exc, "status_code", None) or 502,
            detail=exc.body if getattr(exc, "body", None) is not None else str(exc),
        ) from exc

    glados_headers = {
        "X-GLaDOS-Model": gemini_model,
        "X-GLaDOS-Tier": str(decision_tier),
    }

    if request.stream:
        async def stream_response():
            try:
                async for chunk in upstream:
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                yield "data: [DONE]\n\n"
            except APIError as exc:
                err_payload = {
                    "error": {
                        "message": str(exc),
                        "type": "upstream_error",
                        "code": getattr(exc, "status_code", None) or 502,
                    }
                }
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                close_fn = getattr(upstream, "close", None)
                if close_fn is not None:
                    closed = close_fn()
                    if inspect.isawaitable(closed):
                        await closed

        return StreamingResponse(
            stream_response(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                **glados_headers,
            },
        )

    return JSONResponse(content=upstream.model_dump(), headers=glados_headers)


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()

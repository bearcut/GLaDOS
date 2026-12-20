import asyncio
from enum import StrEnum
import inspect
import json
import logging
from os import environ
from pathlib import Path
import socket
import sys
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
import httpx2
from openai import APIError, AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import BaseModel, ConfigDict, Field
import uvicorn
import yaml

SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from inference import GlaDosPipeline  # noqa: E402
from models._config import load_config  # noqa: E402
from models.mmbert import MMBertBackbone  # noqa: E402
from preprocessor.normalizer import PreTokenizerNormalizer  # noqa: E402
from proxy.ring_buffer import OutputRingBuffer  # noqa: E402
from router import extract_enabled_models  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"
FALLBACK_MODELS_CONFIG = PROJECT_ROOT / "configs" / "model.yaml"

with open(DEFAULT_MODELS_CONFIG, "r", encoding="utf-8") as file:
    raw_models = yaml.safe_load(file)

app_cfg = load_config()
proxy_cfg = app_cfg.get("proxy", {})

UPSTREAM_BASE_URL = environ.get("UPSTREAM_BASE_URL") or str(
    proxy_cfg.get(
        "upstream_base_url",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
)
PRIMARY_API_KEY_ENV = str(proxy_cfg.get("api_key_env", "UPSTREAM_API_KEY"))
FALLBACK_API_KEY_ENVS: tuple[str, ...] = tuple(
    str(name)
    for name in proxy_cfg.get(
        "fallback_api_key_envs", ["GEMINI_API_KEY", "OPENAI_API_KEY"]
    )
)


def _resolve_api_key(http_request: Request | None = None) -> str | None:
    """Resolve upstream API key from configured env vars or incoming Bearer header."""
    for env_name in (PRIMARY_API_KEY_ENV, *FALLBACK_API_KEY_ENVS):
        val = environ.get(env_name)
        if val:
            return val
    if http_request is not None:
        auth = http_request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if token:
                return token
    return None


# General OpenAI-compatible upstream client (configured via configs/config.yaml -> proxy)
upstream_client = AsyncOpenAI(
    api_key=_resolve_api_key() or "unconfigured",
    base_url=UPSTREAM_BASE_URL,
    max_retries=int(proxy_cfg.get("max_retries", 1)),
    timeout=float(proxy_cfg.get("timeout_seconds", 60.0)),
    http_client=DefaultAsyncHttpxClient(
        transport=httpx2.AsyncHTTPTransport(
            socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]
        )
    ),
)
gemini_client = upstream_client  # Backwards-compatible alias


def configure_upstream(base_url: str | None = None, api_key: str | None = None) -> None:
    """Update upstream OpenAI-compatible endpoint URL and/or API key at runtime."""
    global UPSTREAM_BASE_URL
    if base_url is not None:
        UPSTREAM_BASE_URL = str(base_url)
        upstream_client.base_url = UPSTREAM_BASE_URL
    if api_key is not None:
        upstream_client.api_key = str(api_key)
logger = logging.getLogger("uvicorn.error")
RETRYABLE_UPSTREAM_STATUSES = {429, 500, 502, 503, 504}

# Active models (respects group enable/disable flags in configs/models.yaml)
enabled_model_entries = extract_enabled_models(raw_models)
active_model = {item["name"]: item["id"] for item in enabled_model_entries}

models = StrEnum("models", active_model)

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
    temperature: Annotated[float, Field(ge=0), Field(le=2)] | None = None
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
            "id": "glados-auto",
            "object": "model",
            "created": created_ts,
            "owned_by": "glados",
            "context_length": max(
                (int(m.get("context_length", 1048576)) for m in enabled_model_entries),
                default=1048576,
            ),
        }
    ]
    for item in enabled_model_entries:
        entries.append(
            {
                "id": str(item["id"]),
                "object": "model",
                "created": created_ts,
                "owned_by": str(item.get("group", "custom")),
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
    for entry in _build_openai_models():
        if entry["id"] == model_id:
            return entry
    raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def get_response(request: ChatCompletionRequest, raw_request: Request):
    user_messages = [
        msg.content for msg in request.messages
        if msg.role == "user" and msg.content
    ]

    if not user_messages:
        raise HTTPException(status_code=400, detail="No user messages found to inspect.")

    prompt_texts = [
        prompt
        if isinstance(prompt, str)
        else " ".join(
            part.get("text", "")
            for part in prompt
            if isinstance(part, dict) and part.get("type") == "text"
        )
        for prompt in user_messages
    ]
    if hasattr(pipe, "inspect_batch"):
        outputs = await asyncio.to_thread(pipe.inspect_batch, prompt_texts)
    else:
        outputs = [await asyncio.to_thread(pipe.inspect, p) for p in prompt_texts]

    results = [o.to_dict() for o in outputs]
    is_unsafe = any(r.get("is_unsafe") for r in results)
    redacted_texts = [r["redacted_prompt"] for r in results]
    active_res = results[-1]
    detected_model_id = active_res["route_decision"]["model_id"]
    decision_tier = active_res["route_decision"]["tier"]
    ranked_candidates = active_res["route_decision"].get("ranked") or ()
    if not ranked_candidates and hasattr(pipe, "model_router") and "complexity_vector" in active_res:
        ranked_candidates = pipe.model_router.route(active_res["complexity_vector"]).ranked

    if is_unsafe:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GLaDOS has marked your request unfit for ai consumption",
        )

    api_key = _resolve_api_key(raw_request)
    if not api_key:
        checked_vars = ", ".join((PRIMARY_API_KEY_ENV, *FALLBACK_API_KEY_ENVS))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upstream API key is not set (checked env vars: {checked_vars}).",
        )
    if upstream_client.api_key != api_key:
        upstream_client.api_key = api_key

    # Rebuild messages with redacted user prompts in-place
    redacted_iter = iter(redacted_texts)
    outgoing_messages: list[dict[str, Any]] = []
    for msg in request.messages:
        dumped = msg.model_dump(exclude_none=True)
        if msg.role == "user" and msg.content:
            dumped["content"] = next(redacted_iter)
        outgoing_messages.append(dumped)

    # Ordered model candidates: primary predicted model followed by ranked fallbacks on 503/429
    # Model IDs are forwarded verbatim (no splitting on `/`) so custom tags like `qwen/something` work cleanly.
    candidate_models: list[tuple[str, str]] = [
        (str(detected_model_id), str(decision_tier))
    ]
    for cand in ranked_candidates:
        cand_id = str(cand["model_id"] if isinstance(cand, dict) else cand.model_id)
        cand_tier = cand["tier"] if isinstance(cand, dict) else cand.tier
        if all(existing_id != cand_id for existing_id, _ in candidate_models):
            candidate_models.append((cand_id, str(cand_tier)))

    extras = dict(request.model_extra or {})
    base_payload = request.model_dump(exclude=set(extras.keys()), exclude_none=True)
    base_payload["messages"] = outgoing_messages
    if extras:
        base_payload["extra_body"] = extras
    if request.stream:
        # Prevent upstream proxies/CDNs from gzip/zstd-buffering SSE frames until stream end.
        base_payload["extra_headers"] = {
            "Accept-Encoding": "identity",
            "Cache-Control": "no-cache",
        }

    upstream = None
    selected_model = candidate_models[0][0]
    used_tier = candidate_models[0][1]
    last_exc: APIError | None = None

    for idx, (cand_model, cand_tier) in enumerate(candidate_models):
        payload = {**base_payload, "model": cand_model}
        logger.info(
            "[GLaDOS] route=%s tier=%s stream=%s attempt=%d/%d",
            cand_model,
            cand_tier,
            request.stream,
            idx + 1,
            len(candidate_models),
        )
        try:
            upstream = await upstream_client.chat.completions.create(**payload)
            selected_model = cand_model
            used_tier = cand_tier
            break
        except APIError as exc:
            last_exc = exc
            err_code = getattr(exc, "status_code", None) or 502
            err_body = exc.body if getattr(exc, "body", None) is not None else str(exc)
            logger.warning(
                "[GLaDOS] upstream error on model=%s status=%s body=%s",
                cand_model,
                err_code,
                err_body,
            )
            if err_code not in RETRYABLE_UPSTREAM_STATUSES or idx == len(candidate_models) - 1:
                raise HTTPException(status_code=err_code, detail=err_body) from exc

    if upstream is None:
        raise HTTPException(status_code=502, detail=str(last_exc or "No upstream response"))

    glados_headers = {
        "X-GLaDOS-Model": selected_model,
        "X-GLaDOS-Tier": used_tier,
    }

    if request.stream:
        upstream_resp = getattr(upstream, "response", None)
        if upstream_resp is not None and hasattr(upstream_resp, "headers"):
            resp_headers = upstream_resp.headers
            logger.info(
                "[GLaDOS] stream upstream model=%s status=%s content-type=%s content-encoding=%s transfer-encoding=%s",
                selected_model,
                getattr(upstream_resp, "status_code", "?"),
                resp_headers.get("content-type", "?"),
                resp_headers.get("content-encoding", "none"),
                resp_headers.get("transfer-encoding", "none"),
            )

        def _serialize_stream_chunk(chunk: Any) -> str:
            # Preserve OpenAI SSE explicit nulls (e.g. finish_reason: null) on real Pydantic chunks.
            if isinstance(chunk, BaseModel):
                return chunk.model_dump_json(exclude_unset=True)
            return chunk.model_dump_json(exclude_none=True)

        async def stream_response():
            chunk_count = 0
            try:
                if hasattr(upstream, "__aiter__"):
                    async for chunk in upstream:
                        chunk_count += 1
                        yield f"data: {_serialize_stream_chunk(chunk)}\n\n"
                else:
                    # Upstream ignored stream=true and returned a full ChatCompletion object.
                    logger.warning(
                        "[GLaDOS] upstream model=%s returned non-streaming %s for stream=true; converting to SSE",
                        selected_model,
                        type(upstream).__name__,
                    )
                    data = upstream.model_dump() if hasattr(upstream, "model_dump") else dict(upstream)
                    base_meta = {
                        "id": data.get("id", "chatcmpl-glados"),
                        "object": "chat.completion.chunk",
                        "created": data.get("created", 0),
                        "model": data.get("model", selected_model),
                    }
                    choices = data.get("choices") or []
                    if choices:
                        ch0 = choices[0]
                        msg = ch0.get("message") or {}
                        delta: dict[str, Any] = {}
                        for key in ("role", "content", "reasoning_content", "tool_calls", "refusal"):
                            if msg.get(key) is not None:
                                delta[key] = msg[key]
                        synth = {
                            **base_meta,
                            "choices": [
                                {
                                    "index": ch0.get("index", 0),
                                    "delta": delta,
                                    "finish_reason": ch0.get("finish_reason", "stop"),
                                }
                            ],
                        }
                        if data.get("usage") is not None:
                            synth["usage"] = data["usage"]
                        chunk_count = 1
                        yield f"data: {json.dumps(synth)}\n\n"
                yield "data: [DONE]\n\n"
                logger.info(
                    "[GLaDOS] stream done model=%s chunks=%d",
                    selected_model,
                    chunk_count,
                )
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
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                **glados_headers,
            },
        )

    return JSONResponse(content=upstream.model_dump(), headers=glados_headers)


def main() -> None:
    uvicorn.run(
        app,
        host=str(proxy_cfg.get("host", "0.0.0.0")),
        port=int(proxy_cfg.get("port", 8000)),
    )


if __name__ == "__main__":
    main()

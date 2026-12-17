"""Lightweight OpenAI-compatible mock upstream LLM server for proxy load benchmarks."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any
import uuid

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from router import extract_enabled_models  # noqa: E402
import yaml  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"


def _load_fake_model_entries() -> list[dict[str, Any]]:
    created_ts = 1734220800
    if not DEFAULT_MODELS_CONFIG.exists():
        return [
            {
                "id": "mock-llm",
                "object": "model",
                "created": created_ts,
                "owned_by": "mock",
            }
        ]
    with open(DEFAULT_MODELS_CONFIG, "r", encoding="utf-8") as fh:
        raw_models = yaml.safe_load(fh) or {}
    return [
        {
            "id": str(item["id"]),
            "object": "model",
            "created": created_ts,
            "owned_by": str(item.get("group", "mock")),
        }
        for item in extract_enabled_models(raw_models)
    ]


def create_fake_upstream_app(
    delay_ms: float = 0.0,
    stream_chunks: int = 6,
    chunk_delay_ms: float = 0.0,
) -> FastAPI:
    """Build a mock OpenAI `/v1` FastAPI app supporting JSON and SSE streaming."""
    app = FastAPI(title="Fake OpenAI Upstream")
    model_entries = _load_fake_model_entries()
    app.state.request_count = 0

    @app.get("/v1/models")
    @app.get("/models")
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": model_entries}

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def chat_completions(payload: dict[str, Any]):
        app.state.request_count += 1
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)

        model = str(payload.get("model") or "mock-llm")
        messages = payload.get("messages") or []
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages if isinstance(m, dict))
        prompt_tokens = max(1, prompt_chars // 4)
        created = int(time.time())
        req_id = f"chatcmpl-fake-{uuid.uuid4().hex[:12]}"
        reply_text = f"Mock response from {model}."

        if payload.get("stream"):
            num_chunks = max(1, int(stream_chunks))
            words = [f"tok{i}" for i in range(num_chunks)]

            async def _sse_gen():
                for idx, word in enumerate(words):
                    if chunk_delay_ms > 0:
                        await asyncio.sleep(chunk_delay_ms / 1000.0)
                    delta = {
                        "role": "assistant",
                        "content": word if idx == 0 else f" {word}",
                    } if idx == 0 else {"content": f" {word}"}
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": delta, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                stop_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(stop_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _sse_gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )

        completion_tokens = max(1, len(reply_text.split()))
        return JSONResponse(
            content={
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )

    return app


class LocalUvicornServer:
    """Context-managed local Uvicorn server running any FastAPI/ASGI app on a free port."""

    def __init__(self, app: FastAPI, host: str = "127.0.0.1", port: int = 0) -> None:
        self.app = app
        self.host = host
        self.requested_port = int(port)
        self.port: int = self.requested_port
        self._sock: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def origin(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout_s: float = 15.0) -> "LocalUvicornServer":
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind((self.host, self.requested_port))
        sock.listen(128)
        sock.setblocking(False)
        self.port = int(sock.getsockname()[1])
        self._sock = sock

        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="error",
            access_log=False,
        )
        server = uvicorn.Server(config)
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._server = server

        def _run() -> None:
            asyncio.run(server.serve(sockets=[sock]))

        thread = threading.Thread(
            target=_run, daemon=True, name=f"uvicorn-{self.port}"
        )
        thread.start()
        self._thread = thread

        deadline = time.perf_counter() + timeout_s
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("LocalUvicornServer exited before starting.")
            if time.perf_counter() > deadline:
                raise TimeoutError("Timed out waiting for LocalUvicornServer startup.")
            time.sleep(0.01)
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._sock is not None:
            with suppress(OSError):
                self._sock.close()
        self._server = None
        self._thread = None
        self._sock = None

    def __enter__(self) -> "LocalUvicornServer":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()


class FakeUpstreamServer(LocalUvicornServer):
    """Context-managed local Uvicorn server hosting `create_fake_upstream_app`."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        delay_ms: float = 0.0,
        stream_chunks: int = 6,
        chunk_delay_ms: float = 0.0,
    ) -> None:
        app = create_fake_upstream_app(
            delay_ms=delay_ms,
            stream_chunks=stream_chunks,
            chunk_delay_ms=chunk_delay_ms,
        )
        super().__init__(app=app, host=host, port=port)

    @property
    def base_url(self) -> str:
        return f"{self.origin}/v1"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run mock OpenAI-compatible LLM server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    parser.add_argument("--stream-chunks", type=int, default=6)
    parser.add_argument("--chunk-delay-ms", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    app = create_fake_upstream_app(
        delay_ms=args.delay_ms,
        stream_chunks=args.stream_chunks,
        chunk_delay_ms=args.chunk_delay_ms,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

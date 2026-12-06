"""Shared pytest fixtures: temporary 127.0.0.1 mock Ollama & OpenAI servers."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, Tuple

import pytest


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            payload = {
                "models": [
                    {
                        "name": "llama3.2:latest",
                        "size": 2147483648,
                        "details": {
                            "parameter_size": "3B",
                            "quantization_level": "Q4_K_M",
                            "family": "llama",
                        },
                    },
                    {
                        "name": "qwen2.5:7b",
                        "size": 4294967296,
                        "details": {
                            "parameter_size": "7B",
                            "quantization_level": "Q4_K_M",
                            "family": "qwen2",
                        },
                    },
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/api/ps":
            payload = {
                "models": [
                    {
                        "name": "llama3.2:latest",
                        "model": "llama3.2:latest",
                        "size": 2147483648,
                        "size_vram": 2147483648,
                    }
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        if self.path != "/api/generate":
            self.send_error(404, "Not Found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        model = body.get("model", "")
        prompt = body.get("prompt", "")

        if model == "broken-model":
            self.send_error(500, "Model failure simulated")
            return

        if model == "json-error-model":
            raw = (json.dumps({"error": "model 'json-error-model' not found"}) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if body.get("keep_alive") == 0 and body.get("stream") is False:
            raw = json.dumps({"model": model, "done": True, "done_reason": "unload"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()

        chunks = [
            f"[{model}] ",
            "Mock response ",
            f"for: {prompt[:24]}",
        ]
        for piece in chunks:
            time.sleep(0.015)
            line = json.dumps({"model": model, "response": piece, "done": False}) + "\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        if model == "estimated-model":
            final = json.dumps({"model": model, "response": "", "done": True}) + "\n"
        else:
            final = (
                json.dumps(
                    {
                        "model": model,
                        "response": "",
                        "done": True,
                        "eval_count": 24,
                        "eval_duration": 200_000_000,  # 0.2s -> 120 tok/s
                    }
                )
                + "\n"
            )
        self.wfile.write(final.encode("utf-8"))
        self.wfile.flush()


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    captured_auth: list = []

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        auth = self.headers.get("Authorization")
        if auth:
            self.__class__.captured_auth.append(auth)

        if self.path == "/v1/models":
            payload = {
                "object": "list",
                "data": [
                    {"id": "llamacpp-qwen-7b", "object": "model", "owned_by": "llamacpp"},
                    {"id": "llamacpp-json-only", "object": "model", "owned_by": "llamacpp"},
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/api/ps":
            payload = {
                "models": [
                    {
                        "name": "llama3.2:latest",
                        "model": "llama3.2:latest",
                        "size": 2147483648,
                        "size_vram": 2147483648,
                    }
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404, "Not Found")
            return

        auth = self.headers.get("Authorization")
        if auth:
            self.__class__.captured_auth.append(auth)

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        model = body.get("model", "")
        messages = body.get("messages") or []
        prompt_text = messages[-1].get("content", "") if messages else ""

        if model == "openai-json-error":
            raw = json.dumps({"error": {"message": "simulated openai error"}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if model == "llamacpp-predicted-ms":
            payload = {
                "id": "chatcmpl-ms",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "```python\nprint('ok')\n```",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "timings": {"predicted_n": 20, "predicted_ms": 250.0},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if model == "llamacpp-json-only":
            payload = {
                "id": "chatcmpl-1",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Non-stream reply from {model}: {prompt_text[:20]}",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 18, "total_tokens": 26},
                "timings": {"predicted_n": 18, "predicted_per_second": 64.5},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()

        deltas = [f"[{model}] ", "SSE stream ", "output OK."]
        for d in deltas:
            time.sleep(0.015)
            event = {"choices": [{"delta": {"content": d}}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
            self.wfile.flush()

        final_event = {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 15},
            "timings": {"predicted_n": 15, "predicted_per_second": 95.25},
        }
        self.wfile.write(f"data: {json.dumps(final_event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture()
def mock_ollama_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def mock_openai_url() -> Iterator[Tuple[str, list]]:
    _MockOpenAIHandler.captured_auth = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", _MockOpenAIHandler.captured_auth
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def offline_url() -> str:
    return f"http://127.0.0.1:{find_free_port()}"

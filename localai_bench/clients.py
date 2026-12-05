"""HTTP clients for Ollama and OpenAI-compatible (llama.cpp) local inference servers."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import httpx

from .config import DEFAULT_BENCH_TIMEOUT_SECONDS, DEFAULT_PROBE_TIMEOUT_SECONDS
from .redact import redact_text, sanitize_url

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Estimate token count when a server does not report exact token metrics."""
    if not text:
        return 0
    return max(1, round(len(text) / 4.0))


def _normalize_base_url(base_url: str) -> str:
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("Endpoint URL must not be empty")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) endpoint URL: {sanitize_url(cleaned)}")
    return cleaned


def _build_headers(api_key: Optional[str]) -> Dict[str, str]:
    headers = {"Accept": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    return headers


def probe_endpoint(
    name: str,
    provider: str,
    base_url: str,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Probe an Ollama or OpenAI-compatible endpoint and list available models."""
    prov = (provider or "ollama").strip().lower()
    safe_url = sanitize_url(base_url)
    start = time.perf_counter()

    try:
        normalized = _normalize_base_url(base_url)
    except ValueError as exc:
        return {
            "name": name,
            "provider": prov,
            "base_url": safe_url,
            "online": False,
            "latency_ms": 0.0,
            "models": [],
            "error": redact_text(str(exc)),
        }

    headers = _build_headers(api_key)
    models: List[Dict[str, Any]] = []

    try:
        with httpx.Client(timeout=timeout) as client:
            if prov == "ollama":
                resp = client.get(f"{normalized}/api/tags", headers=headers)
                resp.raise_for_status()
                payload = resp.json()
                for item in payload.get("models", []) or []:
                    if not isinstance(item, dict):
                        continue
                    details = item.get("details") or {}
                    models.append(
                        {
                            "name": str(item.get("name", "")),
                            "size_bytes": item.get("size"),
                            "parameter_size": details.get("parameter_size"),
                            "quantization": details.get("quantization_level"),
                            "family": details.get("family"),
                        }
                    )
            elif prov in ("openai", "llamacpp", "llama.cpp"):
                prov = "openai"
                resp = client.get(f"{normalized}/v1/models", headers=headers)
                resp.raise_for_status()
                payload = resp.json()
                for item in payload.get("data", []) or []:
                    if not isinstance(item, dict):
                        continue
                    models.append(
                        {
                            "name": str(item.get("id", "")),
                            "owned_by": item.get("owned_by"),
                            "size_bytes": None,
                            "parameter_size": None,
                            "quantization": None,
                            "family": None,
                        }
                    )
            else:
                raise ValueError(f"Unsupported provider '{prov}'")

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "name": name,
            "provider": prov,
            "base_url": safe_url,
            "online": True,
            "latency_ms": latency_ms,
            "models": [m for m in models if m.get("name")],
            "error": None,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        err_msg = redact_text(str(exc)) or exc.__class__.__name__
        logger.debug("Probe offline for %s (%s): %s", safe_url, prov, err_msg)
        return {
            "name": name,
            "provider": prov,
            "base_url": safe_url,
            "online": False,
            "latency_ms": latency_ms,
            "models": [],
            "error": err_msg,
        }


def generate_prompt(
    provider: str,
    base_url: str,
    model: str,
    prompt: str,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 256,
    timeout: float = DEFAULT_BENCH_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Execute a single prompt against Ollama or OpenAI-compatible server and measure throughput."""
    prov = (provider or "ollama").strip().lower()
    if prov in ("llamacpp", "llama.cpp"):
        prov = "openai"
    safe_url = sanitize_url(base_url)

    try:
        normalized = _normalize_base_url(base_url)
    except ValueError as exc:
        return _error_result(prov, safe_url, model, redact_text(str(exc)), 0.0)

    headers = _build_headers(api_key)
    headers["Content-Type"] = "application/json"

    start = time.perf_counter()
    first_token_at: Optional[float] = None
    chunks: List[str] = []
    reported_tokens: Optional[int] = None
    reported_tps: Optional[float] = None

    try:
        with httpx.Client(timeout=timeout) as client:
            if prov == "ollama":
                body = {
                    "model": model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                }
                with client.stream(
                    "POST", f"{normalized}/api/generate", headers=headers, json=body
                ) as resp:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        data = json.loads(raw_line)
                        if data.get("error"):
                            raise RuntimeError(str(data["error"]))
                        piece = data.get("response") or ""
                        if piece:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            chunks.append(piece)
                        if data.get("done"):
                            eval_count = data.get("eval_count")
                            eval_duration = data.get("eval_duration")
                            if isinstance(eval_count, (int, float)) and eval_count > 0:
                                reported_tokens = int(eval_count)
                                if isinstance(eval_duration, (int, float)) and eval_duration > 0:
                                    reported_tps = float(eval_count) / (float(eval_duration) / 1e9)
            elif prov == "openai":
                body = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": True,
                }
                with client.stream(
                    "POST", f"{normalized}/v1/chat/completions", headers=headers, json=body
                ) as resp:
                    resp.raise_for_status()
                    content_type = (resp.headers.get("content-type") or "").lower()
                    if "text/event-stream" in content_type:
                        for raw_line in resp.iter_lines():
                            if not raw_line:
                                continue
                            line = raw_line.strip()
                            if not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if payload_str == "[DONE]":
                                break
                            data = json.loads(payload_str)
                            if data.get("error"):
                                err_obj = data["error"]
                                msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                                raise RuntimeError(str(msg or "Server error"))
                            piece = _extract_openai_piece(data)
                            if piece:
                                if first_token_at is None:
                                    first_token_at = time.perf_counter()
                                chunks.append(piece)
                            reported_tokens, reported_tps = _extract_openai_metrics(
                                data, reported_tokens, reported_tps
                            )
                    else:
                        raw_bytes = resp.read()
                        data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                        if data.get("error"):
                            err_obj = data["error"]
                            msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                            raise RuntimeError(str(msg or "Server error"))
                        piece = _extract_openai_piece(data)
                        if piece:
                            first_token_at = time.perf_counter()
                            chunks.append(piece)
                        reported_tokens, reported_tps = _extract_openai_metrics(
                            data, reported_tokens, reported_tps
                        )
            else:
                raise ValueError(f"Unsupported provider '{prov}'")

        end = time.perf_counter()
        total_ms = max(round((end - start) * 1000.0, 2), 0.01)
        ttft_ms = (
            round((first_token_at - start) * 1000.0, 2)
            if first_token_at is not None
            else total_ms
        )

        output_text = redact_text("".join(chunks))
        total_seconds = max(total_ms / 1000.0, 1e-6)

        if reported_tokens is not None and reported_tokens > 0:
            tokens_out = reported_tokens
            token_source = "reported"
        else:
            tokens_out = estimate_tokens(output_text)
            token_source = "estimated"

        if reported_tps is not None and reported_tps > 0:
            tokens_per_sec = round(reported_tps, 2)
        else:
            tokens_per_sec = round(tokens_out / total_seconds, 2)

        chars_per_sec = round(len(output_text) / total_seconds, 2)

        return {
            "provider": prov,
            "endpoint_url": safe_url,
            "model": model,
            "output_text": output_text,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "tokens_out": tokens_out,
            "tokens_per_sec": tokens_per_sec,
            "chars_per_sec": chars_per_sec,
            "token_source": token_source,
            "status": "ok",
            "error": None,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        err_msg = redact_text(str(exc)) or exc.__class__.__name__
        logger.debug("Benchmark error for %s (%s): %s", model, safe_url, err_msg)
        return _error_result(prov, safe_url, model, err_msg, elapsed_ms)


def _extract_openai_piece(data: Dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    delta = choice.get("delta")
    if isinstance(delta, dict) and delta.get("content"):
        return str(delta["content"])
    message = choice.get("message")
    if isinstance(message, dict) and message.get("content"):
        return str(message["content"])
    if choice.get("text"):
        return str(choice["text"])
    return ""


def _extract_openai_metrics(
    data: Dict[str, Any],
    current_tokens: Optional[int],
    current_tps: Optional[float],
) -> tuple:
    tokens = current_tokens
    tps = current_tps
    usage = data.get("usage")
    if isinstance(usage, dict):
        comp = usage.get("completion_tokens")
        if isinstance(comp, (int, float)) and comp > 0:
            tokens = int(comp)
    timings = data.get("timings")
    if isinstance(timings, dict):
        pred_n = timings.get("predicted_n")
        pred_tps = timings.get("predicted_per_second")
        pred_ms = timings.get("predicted_ms")
        if isinstance(pred_n, (int, float)) and pred_n > 0:
            tokens = int(pred_n)
        if isinstance(pred_tps, (int, float)) and pred_tps > 0:
            tps = float(pred_tps)
        elif (
            isinstance(pred_n, (int, float))
            and pred_n > 0
            and isinstance(pred_ms, (int, float))
            and pred_ms > 0
        ):
            tps = float(pred_n) / (float(pred_ms) / 1000.0)
    return tokens, tps


def _error_result(
    provider: str,
    safe_url: str,
    model: str,
    error_msg: str,
    elapsed_ms: float,
) -> Dict[str, Any]:
    return {
        "provider": provider,
        "endpoint_url": safe_url,
        "model": model,
        "output_text": "",
        "ttft_ms": None,
        "total_ms": elapsed_ms,
        "tokens_out": 0,
        "tokens_per_sec": 0.0,
        "chars_per_sec": 0.0,
        "token_source": "none",
        "status": "error",
        "error": error_msg,
    }

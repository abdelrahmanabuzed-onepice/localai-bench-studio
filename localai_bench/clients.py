"""HTTP clients for Ollama and OpenAI-compatible (llama.cpp) local inference servers."""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import httpx

from .config import (
    DEFAULT_BENCH_TIMEOUT_SECONDS,
    DEFAULT_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_PROBE_TIMEOUT_SECONDS,
    MAX_STREAM_OUTPUT_CHARS,
)
from .redact import redact_text, sanitize_url, validate_endpoint_url

logger = logging.getLogger(__name__)
_MAX_JSON_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_STREAM_WIRE_BYTES = 16 * 1024 * 1024


def _iter_bounded_lines(
    resp: Any,
    max_wire_bytes: int,
    *,
    context: str = "HTTP stream response",
):
    """Yield streamed response lines while bounding raw wire volume against memory-exhaustion DoS."""
    seen_bytes = 0
    for raw_line in resp.iter_lines():
        line_bytes = len(raw_line.encode("utf-8", errors="ignore")) if isinstance(raw_line, str) else len(raw_line)
        seen_bytes += line_bytes + 1
        if seen_bytes > max_wire_bytes:
            raise ValueError(f"{context} stream exceeded {max_wire_bytes} wire byte limit")
        yield raw_line


def _read_bounded_response_bytes(
    resp: Any,
    max_bytes: int,
    *,
    context: str = "HTTP JSON response",
) -> bytes:
    """Stream response bytes up to *max_bytes* to prevent unbounded RAM growth."""
    chunks: List[bytes] = []
    total = 0
    if callable(getattr(resp, "iter_bytes", None)):
        for chunk in resp.iter_bytes():
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"{context} exceeded {max_bytes} byte limit")
            chunks.append(chunk)
        return b"".join(chunks)
    raw = resp.read()
    if len(raw) > max_bytes:
        raise ValueError(f"{context} exceeded {max_bytes} byte limit")
    return raw


def _fetch_json_dict(
    client: Any,
    method: str,
    url: str,
    *,
    headers: Dict[str, str],
    json_body: Optional[Dict[str, Any]] = None,
    max_bytes: Optional[int] = None,
    context: str = "HTTP JSON response",
) -> Dict[str, Any]:
    """Perform an HTTP request with bounded byte reading and strict JSON-object validation."""
    limit = _MAX_JSON_RESPONSE_BYTES if max_bytes is None else max_bytes
    if callable(getattr(client, "stream", None)):
        stream_kwargs: Dict[str, Any] = {"headers": headers}
        if json_body is not None:
            stream_kwargs["json"] = json_body
        with client.stream(method, url, **stream_kwargs) as resp:
            resp.raise_for_status()
            if callable(getattr(resp, "iter_bytes", None)) or callable(getattr(resp, "read", None)):
                raw = _read_bounded_response_bytes(resp, limit, context=context)
                payload = json.loads(raw.decode("utf-8", errors="replace"))
            else:
                payload = resp.json()
    else:
        call = getattr(client, method.lower())
        call_kwargs: Dict[str, Any] = {"headers": headers}
        if json_body is not None:
            call_kwargs["json"] = json_body
        resp = call(url, **call_kwargs)
        resp.raise_for_status()
        payload = resp.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected non-object JSON response from {context}")
    return payload


def _is_arabic_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x0870 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def estimate_tokens(text: str) -> int:
    """Estimate token count accounting for denser Arabic BPE script alongside English."""
    if not text:
        return 0
    arabic_chars = sum(1 for ch in text if _is_arabic_char(ch))
    other_chars = len(text) - arabic_chars
    return max(1, round((arabic_chars / 2.0) + (other_chars / 4.0)))


def _normalize_base_url(base_url: str) -> str:
    return validate_endpoint_url(base_url)


def _build_client_timeout(timeout: float) -> httpx.Timeout:
    """Bound TCP connect phase cleanly while respecting caller total/read budget."""
    if isinstance(timeout, bool):
        raise ValueError("Timeout must be a finite positive numeric value")
    total_raw = float(timeout)
    if not math.isfinite(total_raw) or total_raw <= 0:
        raise ValueError("Timeout must be a finite positive numeric value")
    total = total_raw
    connect_limit = min(DEFAULT_CONNECT_TIMEOUT_SECONDS, total)
    return httpx.Timeout(total, connect=connect_limit)


def _append_chunk_bounded(
    chunks: List[str],
    piece: str,
    total_chars: int,
    max_output_chars: int,
) -> tuple[int, bool]:
    """Append streamed text up to max_output_chars without unbounded RAM growth."""
    if not piece:
        return total_chars, False
    if max_output_chars <= 0:
        chunks.append(piece)
        return total_chars + len(piece), False
    remaining = max_output_chars - total_chars
    if remaining <= 0:
        return total_chars, True
    if len(piece) > remaining:
        chunks.append(piece[:remaining])
        return max_output_chars, True
    chunks.append(piece)
    return total_chars + len(piece), False


def _build_headers(api_key: Optional[str]) -> Dict[str, str]:
    headers = {"Accept": "application/json"}
    if api_key is not None:
        if not isinstance(api_key, str):
            raise ValueError("API key must be a string")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in api_key):
            raise ValueError("API key contains forbidden control characters")
        if api_key.strip():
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

    models: List[Dict[str, Any]] = []
    running_models: List[Dict[str, Any]] = []
    vram_allocated_mb = 0.0

    try:
        headers = _build_headers(api_key)
        with httpx.Client(timeout=_build_client_timeout(timeout), follow_redirects=False) as client:
            if prov == "ollama":
                payload = _fetch_json_dict(
                    client,
                    "GET",
                    f"{normalized}/api/tags",
                    headers=headers,
                    context="Ollama /api/tags",
                )
                raw_models = payload.get("models") if isinstance(payload.get("models"), list) else []
                for item in raw_models:
                    if not isinstance(item, dict):
                        continue
                    raw_details = item.get("details")
                    details = raw_details if isinstance(raw_details, dict) else {}
                    models.append(
                        {
                            "name": str(item.get("name", "")),
                            "size_bytes": item.get("size"),
                            "parameter_size": details.get("parameter_size"),
                            "quantization": details.get("quantization_level"),
                            "family": details.get("family"),
                        }
                    )
                try:
                    ps_payload = _fetch_json_dict(
                        client,
                        "GET",
                        f"{normalized}/api/ps",
                        headers=headers,
                        context="Ollama /api/ps",
                    )
                    ps_models = ps_payload.get("models") if isinstance(ps_payload.get("models"), list) else []
                    for rm in ps_models:
                        if not isinstance(rm, dict):
                            continue
                        try:
                            raw_size = float(rm.get("size") or 0)
                            size_b = raw_size if math.isfinite(raw_size) and raw_size >= 0 else 0.0
                        except (TypeError, ValueError):
                            size_b = 0.0
                        try:
                            raw_vram = float(rm.get("size_vram") or 0)
                            vram_b = raw_vram if math.isfinite(raw_vram) and raw_vram >= 0 else 0.0
                        except (TypeError, ValueError):
                            vram_b = 0.0
                        vram_mb = round(vram_b / (1024 * 1024), 1)
                        vram_allocated_mb += vram_mb
                        offload_pct = round((vram_b / size_b) * 100.0, 1) if size_b > 0 else 0.0
                        running_models.append(
                            {
                                "name": str(rm.get("name") or rm.get("model") or ""),
                                "size_mb": round(size_b / (1024 * 1024), 1),
                                "size_vram_mb": vram_mb,
                                "gpu_offload_pct": offload_pct,
                            }
                        )
                except Exception as ps_exc:
                    logger.debug("Optional Ollama /api/ps telemetry skipped: %s", redact_text(str(ps_exc)))
            elif prov in ("openai", "llamacpp", "llama.cpp"):
                prov = "openai"
                payload = _fetch_json_dict(
                    client,
                    "GET",
                    f"{normalized}/v1/models",
                    headers=headers,
                    context="OpenAI /v1/models",
                )
                raw_data = payload.get("data") if isinstance(payload.get("data"), list) else []
                for item in raw_data:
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
            "running_models": [rm for rm in running_models if rm.get("name")],
            "vram_allocated_mb": round(vram_allocated_mb, 1),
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
    max_output_chars: int = MAX_STREAM_OUTPUT_CHARS,
) -> Dict[str, Any]:
    """Execute a single prompt against Ollama or OpenAI-compatible server and measure throughput."""
    prov = (provider or "ollama").strip().lower()
    if prov in ("llamacpp", "llama.cpp"):
        prov = "openai"
    safe_url = sanitize_url(base_url)

    from .redact import has_control_chars

    if not isinstance(model, str) or has_control_chars(model) or not model.strip():
        return _error_result(prov, safe_url, str(model or ""), "Model name must be non-empty without control characters", 0.0)
    model = model.strip()

    try:
        normalized = _normalize_base_url(base_url)
    except ValueError as exc:
        return _error_result(prov, safe_url, model, redact_text(str(exc)), 0.0)

    start = time.perf_counter()
    first_token_at: Optional[float] = None
    chunks: List[str] = []
    reasoning_chunks: List[str] = []
    total_chars = 0
    reasoning_chars_raw = 0
    truncated = False
    reported_tokens: Optional[int] = None
    reported_tps: Optional[float] = None
    prompt_tokens: Optional[int] = None
    prompt_tps: Optional[float] = None

    try:
        headers = _build_headers(api_key)
        headers["Content-Type"] = "application/json"
        with httpx.Client(timeout=_build_client_timeout(timeout), follow_redirects=False) as client:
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
                    for raw_line in _iter_bounded_lines(
                        resp, _MAX_STREAM_WIRE_BYTES, context="Ollama /api/generate"
                    ):
                        if not raw_line:
                            continue
                        data = json.loads(raw_line)
                        if not isinstance(data, dict):
                            continue
                        if data.get("error"):
                            raise RuntimeError(str(data["error"]))
                        thinking_piece = data.get("thinking") or ""
                        if isinstance(thinking_piece, str) and thinking_piece:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            reasoning_chars_raw, _ = _append_chunk_bounded(
                                reasoning_chunks, thinking_piece, reasoning_chars_raw, max_output_chars
                            )
                        piece = data.get("response") or ""
                        if piece:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            total_chars, hit_cap = _append_chunk_bounded(
                                chunks, piece, total_chars, max_output_chars
                            )
                            if hit_cap:
                                truncated = True
                                break
                        if data.get("done"):
                            pe_count = data.get("prompt_eval_count")
                            pe_dur = data.get("prompt_eval_duration")
                            if _is_positive_finite(pe_count):
                                prompt_tokens = int(pe_count)
                                if _is_positive_finite(pe_dur):
                                    prompt_tps = round(float(pe_count) / (float(pe_dur) / 1e9), 2)
                            eval_count = data.get("eval_count")
                            eval_duration = data.get("eval_duration")
                            if (
                                isinstance(eval_count, (int, float))
                                and not isinstance(eval_count, bool)
                                and math.isfinite(eval_count)
                                and eval_count > 0
                            ):
                                reported_tokens = int(eval_count)
                                if (
                                    isinstance(eval_duration, (int, float))
                                    and not isinstance(eval_duration, bool)
                                    and math.isfinite(eval_duration)
                                    and eval_duration > 0
                                ):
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
                        for raw_line in _iter_bounded_lines(
                            resp, _MAX_STREAM_WIRE_BYTES, context="OpenAI /v1/chat/completions"
                        ):
                            if not raw_line:
                                continue
                            line = raw_line.strip()
                            if not line or line.startswith(":") or not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if not payload_str or payload_str.startswith(":"):
                                continue
                            if payload_str == "[DONE]":
                                break
                            try:
                                data = json.loads(payload_str)
                            except json.JSONDecodeError:
                                continue
                            if not isinstance(data, dict):
                                continue
                            if data.get("error"):
                                err_obj = data["error"]
                                msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                                raise RuntimeError(str(msg or "Server error"))
                            reasoning_piece = _extract_openai_reasoning(data)
                            if reasoning_piece:
                                if first_token_at is None:
                                    first_token_at = time.perf_counter()
                                reasoning_chars_raw, _ = _append_chunk_bounded(
                                    reasoning_chunks, reasoning_piece, reasoning_chars_raw, max_output_chars
                                )
                            piece = _extract_openai_piece(data)
                            if piece:
                                if first_token_at is None:
                                    first_token_at = time.perf_counter()
                                total_chars, hit_cap = _append_chunk_bounded(
                                    chunks, piece, total_chars, max_output_chars
                                )
                                if hit_cap:
                                    truncated = True
                                    break
                            reported_tokens, reported_tps = _extract_openai_metrics(
                                data, reported_tokens, reported_tps
                            )
                            prompt_tokens, prompt_tps = _extract_openai_prompt_metrics(
                                data, prompt_tokens, prompt_tps
                            )
                    else:
                        raw_bytes = _read_bounded_response_bytes(
                            resp, _MAX_JSON_RESPONSE_BYTES, context="OpenAI /v1/chat/completions"
                        )
                        data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                        if not isinstance(data, dict):
                            raise ValueError("Unexpected non-object JSON response from OpenAI /v1/chat/completions")
                        if data.get("error"):
                            err_obj = data["error"]
                            msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                            raise RuntimeError(str(msg or "Server error"))
                        reasoning_piece = _extract_openai_reasoning(data)
                        if reasoning_piece:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            reasoning_chars_raw, _ = _append_chunk_bounded(
                                reasoning_chunks, reasoning_piece, reasoning_chars_raw, max_output_chars
                            )
                        piece = _extract_openai_piece(data)
                        if piece:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            total_chars, truncated = _append_chunk_bounded(
                                chunks, piece, total_chars, max_output_chars
                            )
                        reported_tokens, reported_tps = _extract_openai_metrics(
                            data, reported_tokens, reported_tps
                        )
                        prompt_tokens, prompt_tps = _extract_openai_prompt_metrics(
                            data, prompt_tokens, prompt_tps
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

        redacted_reasoning = redact_text("".join(reasoning_chunks))
        output_text = redact_text("".join(chunks)) if chunks else redacted_reasoning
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
            "prompt_tokens": prompt_tokens,
            "prompt_tps": prompt_tps,
            "reasoning_chars": len(redacted_reasoning),
            "output_truncated": truncated,
            "status": "ok",
            "error": None,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        err_msg = redact_text(str(exc)) or exc.__class__.__name__
        logger.debug("Benchmark error for %s (%s): %s", model, safe_url, err_msg)
        return _error_result(prov, safe_url, model, err_msg, elapsed_ms)


def unload_ollama_model(
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Request immediate VRAM release for a loaded Ollama model via keep_alive=0."""
    from .redact import has_control_chars

    if not isinstance(model, str) or has_control_chars(model):
        raise ValueError("Model name contains forbidden control characters")
    clean_model = model.strip()
    if not clean_model:
        raise ValueError("Model name must not be empty")
    normalized = _normalize_base_url(base_url)
    safe_url = sanitize_url(normalized)
    headers = _build_headers(api_key)
    headers["Content-Type"] = "application/json"
    with httpx.Client(timeout=_build_client_timeout(timeout), follow_redirects=False) as client:
        _fetch_json_dict(
            client,
            "POST",
            f"{normalized}/api/generate",
            headers=headers,
            json_body={"model": clean_model, "keep_alive": 0, "stream": False},
            context="Ollama unload /api/generate",
        )
    return {"unloaded": True, "model": clean_model, "base_url": safe_url}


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


def _extract_openai_reasoning(data: Dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    delta = choice.get("delta")
    if isinstance(delta, dict):
        val = delta.get("reasoning_content") or delta.get("reasoning")
        if val:
            return str(val)
    message = choice.get("message")
    if isinstance(message, dict):
        val = message.get("reasoning_content") or message.get("reasoning")
        if val:
            return str(val)
    return ""


def _is_positive_finite(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
        and float(val) > 0
    )


def _extract_openai_metrics(
    data: Dict[str, Any],
    current_tokens: Optional[int],
    current_tps: Optional[float],
) -> tuple[Optional[int], Optional[float]]:
    tokens = current_tokens
    tps = current_tps
    usage = data.get("usage")
    if isinstance(usage, dict):
        comp = usage.get("completion_tokens")
        if _is_positive_finite(comp):
            tokens = int(comp)
    timings = data.get("timings")
    if isinstance(timings, dict):
        pred_n = timings.get("predicted_n")
        pred_tps = timings.get("predicted_per_second")
        pred_ms = timings.get("predicted_ms")
        if _is_positive_finite(pred_n):
            tokens = int(pred_n)
        if _is_positive_finite(pred_tps):
            tps = float(pred_tps)
        elif _is_positive_finite(pred_n) and _is_positive_finite(pred_ms):
            tps = float(pred_n) / (float(pred_ms) / 1000.0)
    return tokens, tps


def _extract_openai_prompt_metrics(
    data: Dict[str, Any],
    current_prompt_tokens: Optional[int] = None,
    current_prompt_tps: Optional[float] = None,
) -> tuple[Optional[int], Optional[float]]:
    p_tokens = current_prompt_tokens
    p_tps = current_prompt_tps
    usage = data.get("usage")
    if isinstance(usage, dict):
        ptok = usage.get("prompt_tokens")
        if _is_positive_finite(ptok):
            p_tokens = int(ptok)
    timings = data.get("timings")
    if isinstance(timings, dict):
        prompt_n = timings.get("prompt_n")
        prompt_per_s = timings.get("prompt_per_second")
        prompt_ms = timings.get("prompt_ms")
        if _is_positive_finite(prompt_n):
            p_tokens = int(prompt_n)
        if _is_positive_finite(prompt_per_s):
            p_tps = round(float(prompt_per_s), 2)
        elif _is_positive_finite(prompt_n) and _is_positive_finite(prompt_ms):
            p_tps = round(float(prompt_n) / (float(prompt_ms) / 1000.0), 2)
    return p_tokens, p_tps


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
        "prompt_tokens": None,
        "prompt_tps": None,
        "reasoning_chars": 0,
        "output_truncated": False,
        "status": "error",
        "error": error_msg,
    }

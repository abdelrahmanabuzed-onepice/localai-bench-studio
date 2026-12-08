"""Benchmark runner and side-by-side prompt comparison matrix builder."""

from __future__ import annotations

import logging
import math
import threading
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .clients import generate_prompt
from .config import (
    DEFAULT_BENCH_TIMEOUT_SECONDS,
    MAX_CONCURRENT_BENCHMARKS,
    MAX_RAM_USAGE_PCT,
    MAX_STREAM_OUTPUT_CHARS,
    WARN_RAM_USAGE_PCT,
)
from .redact import redact_text, sanitize_data, sanitize_url
from .storage import BenchmarkStore
from .system_info import get_system_snapshot

logger = logging.getLogger(__name__)
_BENCH_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_BENCHMARKS)


class BenchmarkGuardError(RuntimeError):
    """Raised when memory headroom or concurrency guard blocks a new benchmark run."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def check_memory_headroom(
    max_ram_pct: float = MAX_RAM_USAGE_PCT,
    warn_ram_pct: float = WARN_RAM_USAGE_PCT,
    snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate host RAM pressure before starting inference workloads."""
    if isinstance(max_ram_pct, bool) or isinstance(warn_ram_pct, bool):
        raise ValueError("Memory headroom thresholds must be finite numeric percentages")
    max_pct = float(max_ram_pct)
    warn_pct = float(warn_ram_pct)
    if not (math.isfinite(max_pct) and math.isfinite(warn_pct)):
        raise ValueError("Memory headroom thresholds must be finite numeric percentages")

    snap = snapshot if snapshot is not None else get_system_snapshot()
    ram_pct = snap.get("ram_percent")
    avail_gb = snap.get("ram_available_gb")
    pct_val: Optional[float] = None
    if ram_pct is not None and not isinstance(ram_pct, bool):
        try:
            cand = float(ram_pct)
            if math.isfinite(cand):
                pct_val = cand
        except (TypeError, ValueError):
            pct_val = None

    if pct_val is None:
        return {
            "ok": True,
            "level": "unknown",
            "ram_percent": None,
            "ram_available_gb": None,
            "warn_ram_pct": warn_pct,
            "threshold_pct": max_pct,
        }

    if pct_val >= max_pct:
        level = "critical"
        ok = False
    elif pct_val >= warn_pct:
        level = "warn"
        ok = True
    else:
        level = "ok"
        ok = True
    return {
        "ok": ok,
        "level": level,
        "ram_percent": round(pct_val, 1),
        "ram_available_gb": avail_gb,
        "warn_ram_pct": warn_pct,
        "threshold_pct": max_pct,
    }


def _percentile(values: List[float], pct: float) -> Optional[float]:
    """Compute linear-interpolated percentile from a numeric sequence."""
    finite_vals: List[float] = []
    for v in values:
        if isinstance(v, bool):
            continue
        fv = float(v)
        if math.isfinite(fv):
            finite_vals.append(fv)
    if not finite_vals:
        return None
    ordered = sorted(finite_vals)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


def build_comparison_matrix(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build per-prompt side-by-side matrix and per-model aggregate stats."""
    by_prompt: Dict[str, Dict[str, Any]] = {}
    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for res in results:
        pid = str(res.get("prompt_id") or "prompt")
        if pid not in by_prompt:
            by_prompt[pid] = {
                "prompt_id": pid,
                "prompt_label": res.get("prompt_label") or pid,
                "prompt_text": res.get("prompt_text") or "",
                "entries": [],
                "fastest_tps_model": None,
                "fastest_tps_key": None,
                "lowest_ttft_model": None,
                "lowest_total_ms_model": None,
            }
        by_prompt[pid]["entries"].append(res)

        model_key = f"{res.get('provider', '')}::{res.get('model', '')}::{res.get('endpoint_url', '')}"
        by_model[model_key].append(res)

    def _finite_metric(val):
        if val is None or isinstance(val, bool):
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if (num == num and abs(num) != float("inf")) else None

    prompts_matrix: List[Dict[str, Any]] = []
    for pdata in by_prompt.values():
        ok_entries = [e for e in pdata["entries"] if e.get("status") == "ok"]
        if ok_entries:
            best_tps = max(ok_entries, key=lambda e: _finite_metric(e.get("tokens_per_sec")) or 0.0)
            pdata["fastest_tps_model"] = best_tps.get("model")
            pdata["fastest_tps_key"] = (
                f"{best_tps.get('provider', '')}::{best_tps.get('model', '')}::{best_tps.get('endpoint_url', '')}"
            )

            ttft_entries = [e for e in ok_entries if _finite_metric(e.get("ttft_ms")) is not None]
            if ttft_entries:
                best_ttft = min(ttft_entries, key=lambda e: _finite_metric(e["ttft_ms"]) or 0.0)
                pdata["lowest_ttft_model"] = best_ttft.get("model")

            total_valid = [e for e in ok_entries if _finite_metric(e.get("total_ms")) is not None]
            best_total = min(total_valid or ok_entries, key=lambda e: _finite_metric(e.get("total_ms")) or 0.0)
            pdata["lowest_total_ms_model"] = best_total.get("model")
        prompts_matrix.append(pdata)

    model_summary: List[Dict[str, Any]] = []
    for items in by_model.values():
        first = items[0]
        ok_items = [i for i in items if i.get("status") == "ok"]
        ttft_vals = [v for i in ok_items for v in (_finite_metric(i.get("ttft_ms")),) if v is not None]
        total_vals = [v for i in ok_items for v in (_finite_metric(i.get("total_ms")),) if v is not None]
        tps_vals = [
            0.0 if i.get("tokens_per_sec") is None else v
            for i in ok_items
            for v in (_finite_metric(i.get("tokens_per_sec")),)
            if i.get("tokens_per_sec") is None or v is not None
        ]
        p_tps_vals = [
            v
            for i in ok_items
            for v in (_finite_metric(i.get("prompt_tps")),)
            if v is not None
        ]
        model_summary.append(
            {
                "provider": first.get("provider"),
                "model": first.get("model"),
                "endpoint_url": first.get("endpoint_url"),
                "runs": len(items),
                "ok_count": len(ok_items),
                "error_count": len(items) - len(ok_items),
                "success_rate_pct": round((len(ok_items) / len(items)) * 100.0, 1) if items else 0.0,
                "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 2) if ttft_vals else None,
                "p50_ttft_ms": _percentile(ttft_vals, 50.0),
                "p95_ttft_ms": _percentile(ttft_vals, 95.0),
                "avg_total_ms": (
                    round(sum(total_vals) / len(total_vals), 2)
                    if total_vals
                    else None
                ),
                "p50_total_ms": _percentile(total_vals, 50.0),
                "p95_total_ms": _percentile(total_vals, 95.0),
                "avg_prompt_tps": round(sum(p_tps_vals) / len(p_tps_vals), 2) if p_tps_vals else None,
                "avg_tokens_per_sec": (
                    round(sum(tps_vals) / len(tps_vals), 2)
                    if tps_vals
                    else 0.0
                ),
                "min_tokens_per_sec": round(min(tps_vals), 2) if tps_vals else 0.0,
                "max_tokens_per_sec": round(max(tps_vals), 2) if tps_vals else 0.0,
                "avg_chars_per_sec": (
                    round(
                        sum(_finite_metric(i.get("chars_per_sec")) or 0.0 for i in ok_items) / len(ok_items),
                        2,
                    )
                    if ok_items
                    else 0.0
                ),
            }
        )

    viable = [m for m in model_summary if m["ok_count"] > 0]
    recommended = None
    if viable:
        best = max(
            viable,
            key=lambda m: (
                m["success_rate_pct"],
                m["avg_tokens_per_sec"],
                -(m["avg_ttft_ms"] if m["avg_ttft_ms"] is not None else 1e9),
            ),
        )
        recommended = {
            "provider": best["provider"],
            "model": best["model"],
            "success_rate_pct": best["success_rate_pct"],
            "avg_tokens_per_sec": best["avg_tokens_per_sec"],
            "p95_total_ms": best["p95_total_ms"],
        }

    return {
        "prompts": prompts_matrix,
        "model_summary": model_summary,
        "recommended_model": recommended,
    }


def run_benchmark(
    targets: List[Dict[str, Any]],
    prompts: List[Dict[str, Any]],
    title: str = "Benchmark Run",
    temperature: float = 0.2,
    max_tokens: int = 256,
    timeout: float = DEFAULT_BENCH_TIMEOUT_SECONDS,
    store: Optional[BenchmarkStore] = None,
    max_ram_pct: Optional[float] = None,
    max_output_chars: int = MAX_STREAM_OUTPUT_CHARS,
) -> Dict[str, Any]:
    """Run one or more prompts across one or more target models and optionally persist to SQLite."""
    if not targets:
        raise ValueError("At least one model target is required")
    if not prompts:
        raise ValueError("At least one prompt is required")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(float(temperature)) or float(temperature) < 0 or float(temperature) > 2.0:
        raise ValueError("temperature must be a finite number between 0 and 2.0")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(float(timeout)) or float(timeout) <= 0:
        raise ValueError("timeout must be a finite positive number")
    if max_ram_pct is not None and (isinstance(max_ram_pct, bool) or not isinstance(max_ram_pct, (int, float)) or not math.isfinite(float(max_ram_pct))):
        raise ValueError("max_ram_pct must be a finite numeric percentage")

    acquired = _BENCH_SEMAPHORE.acquire(timeout=min(5.0, max(0.1, float(timeout))))
    if not acquired:
        raise BenchmarkGuardError(
            "Benchmark concurrency limit reached; wait for the active benchmark run to finish.",
            status_code=503,
        )

    try:
        system_snapshot = sanitize_data(get_system_snapshot())
        ram_limit = MAX_RAM_USAGE_PCT if max_ram_pct is None else float(max_ram_pct)
        headroom = check_memory_headroom(
            max_ram_pct=ram_limit,
            warn_ram_pct=min(WARN_RAM_USAGE_PCT, ram_limit),
            snapshot=system_snapshot,
        )
        if not headroom["ok"]:
            raise BenchmarkGuardError(
                f"Host RAM usage ({headroom['ram_percent']}%) reached safety threshold "
                f"({headroom['threshold_pct']}%); aborting benchmark to protect stability.",
                status_code=503,
            )
        if headroom["level"] == "warn":
            logger.warning(
                "High host RAM usage detected before benchmark: %.1f%%",
                headroom["ram_percent"],
            )
        system_snapshot["memory_guard"] = headroom

        results: List[Dict[str, Any]] = []
        seen_prompt_ids = set()

        for idx, prompt_item in enumerate(prompts, start=1):
            base_pid = redact_text(str(prompt_item.get("id") or f"prompt_{idx}").strip() or f"prompt_{idx}")
            prompt_id = base_pid
            suffix = 2
            while prompt_id in seen_prompt_ids:
                prompt_id = f"{base_pid}_{suffix}"
                suffix += 1
            seen_prompt_ids.add(prompt_id)

            prompt_label = redact_text(str(prompt_item.get("label") or f"Prompt {idx}"))
            prompt_text = str(prompt_item.get("text") or "").strip()
            if not prompt_text:
                raise ValueError(f"Prompt '{prompt_label}' must not be empty")

            for target in targets:
                provider = str(target.get("provider") or "ollama")
                base_url = str(target.get("base_url") or "")
                model = str(target.get("model") or "").strip()
                api_key = target.get("api_key")
                if not model:
                    raise ValueError("Each benchmark target must specify a non-empty model name")

                gen = generate_prompt(
                    provider=provider,
                    base_url=base_url,
                    model=model,
                    prompt=prompt_text,
                    api_key=api_key,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    max_output_chars=max_output_chars,
                )
                gen["prompt_id"] = prompt_id
                gen["prompt_label"] = prompt_label
                gen["prompt_text"] = redact_text(prompt_text)
                results.append(gen)

        safe_config = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "targets": [
                {
                    "provider": str(t.get("provider") or "ollama"),
                    "base_url": sanitize_url(str(t.get("base_url") or "")),
                    "model": str(t.get("model") or ""),
                }
                for t in targets
            ],
        }

        run_id: Optional[int] = None
        created_at = datetime.now(timezone.utc).isoformat()
        if store is not None:
            run_id = store.save_run(
                title=title,
                system_snapshot=system_snapshot,
                config=safe_config,
                results=results,
            )
            saved = store.get_run(run_id)
            if saved:
                created_at = saved["created_at"]

        matrix = build_comparison_matrix(results)
        return sanitize_data(
            {
                "id": run_id,
                "created_at": created_at,
                "title": redact_text((title or "").strip()) or "Benchmark Run",
                "system": system_snapshot,
                "config": safe_config,
                "results": results,
                "comparison": matrix,
            }
        )
    finally:
        _BENCH_SEMAPHORE.release()

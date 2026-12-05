"""Benchmark runner and side-by-side prompt comparison matrix builder."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .clients import generate_prompt
from .config import DEFAULT_BENCH_TIMEOUT_SECONDS
from .redact import redact_text, sanitize_data, sanitize_url
from .storage import BenchmarkStore
from .system_info import get_system_snapshot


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

    prompts_matrix: List[Dict[str, Any]] = []
    for pdata in by_prompt.values():
        ok_entries = [e for e in pdata["entries"] if e.get("status") == "ok"]
        if ok_entries:
            best_tps = max(ok_entries, key=lambda e: float(e.get("tokens_per_sec") or 0.0))
            pdata["fastest_tps_model"] = best_tps.get("model")
            pdata["fastest_tps_key"] = (
                f"{best_tps.get('provider', '')}::{best_tps.get('model', '')}::{best_tps.get('endpoint_url', '')}"
            )

            ttft_entries = [e for e in ok_entries if e.get("ttft_ms") is not None]
            if ttft_entries:
                best_ttft = min(ttft_entries, key=lambda e: float(e["ttft_ms"]))
                pdata["lowest_ttft_model"] = best_ttft.get("model")

            best_total = min(ok_entries, key=lambda e: float(e.get("total_ms") or 0.0))
            pdata["lowest_total_ms_model"] = best_total.get("model")
        prompts_matrix.append(pdata)

    model_summary: List[Dict[str, Any]] = []
    for items in by_model.values():
        first = items[0]
        ok_items = [i for i in items if i.get("status") == "ok"]
        ttft_vals = [float(i["ttft_ms"]) for i in ok_items if i.get("ttft_ms") is not None]
        model_summary.append(
            {
                "provider": first.get("provider"),
                "model": first.get("model"),
                "endpoint_url": first.get("endpoint_url"),
                "runs": len(items),
                "ok_count": len(ok_items),
                "error_count": len(items) - len(ok_items),
                "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 2) if ttft_vals else None,
                "avg_total_ms": (
                    round(sum(float(i["total_ms"]) for i in ok_items) / len(ok_items), 2)
                    if ok_items
                    else None
                ),
                "avg_tokens_per_sec": (
                    round(sum(float(i["tokens_per_sec"]) for i in ok_items) / len(ok_items), 2)
                    if ok_items
                    else 0.0
                ),
                "avg_chars_per_sec": (
                    round(sum(float(i["chars_per_sec"]) for i in ok_items) / len(ok_items), 2)
                    if ok_items
                    else 0.0
                ),
            }
        )

    return {
        "prompts": prompts_matrix,
        "model_summary": model_summary,
    }


def run_benchmark(
    targets: List[Dict[str, Any]],
    prompts: List[Dict[str, Any]],
    title: str = "Benchmark Run",
    temperature: float = 0.2,
    max_tokens: int = 256,
    timeout: float = DEFAULT_BENCH_TIMEOUT_SECONDS,
    store: Optional[BenchmarkStore] = None,
) -> Dict[str, Any]:
    """Run one or more prompts across one or more target models and optionally persist to SQLite."""
    if not targets:
        raise ValueError("At least one model target is required")
    if not prompts:
        raise ValueError("At least one prompt is required")

    system_snapshot = sanitize_data(get_system_snapshot())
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

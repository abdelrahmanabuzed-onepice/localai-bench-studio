"""Markdown and JSON benchmark report exporters with secret/IP redaction."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Union

from .benchmark import build_comparison_matrix
from .redact import redact_text, sanitize_data


def _md_cell(value: Any) -> str:
    return str(value if value is not None else "").replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _safe_fence(text: str) -> str:
    runs = re.findall(r"`+", text or "")
    max_len = max((len(r) for r in runs), default=0)
    return "`" * max(4, max_len + 1)


def _prepare_run_payload(run_data: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(run_data)
    if "comparison" not in payload:
        payload["comparison"] = build_comparison_matrix(payload.get("results") or [])
    return sanitize_data(payload)


def export_json(run_data: Dict[str, Any]) -> str:
    """Serialize a benchmark run and comparison matrix as redacted JSON."""
    sanitized = _prepare_run_payload(run_data)
    return json.dumps(sanitized, indent=2, ensure_ascii=False)


def export_markdown(run_data: Dict[str, Any]) -> str:
    """Render a benchmark run and comparison matrix as redacted Markdown."""
    data = _prepare_run_payload(run_data)
    system = data.get("system") or {}
    comparison = data.get("comparison") or {}
    model_summary = comparison.get("model_summary") or []
    prompts = comparison.get("prompts") or []

    lines = [
        f"# {data.get('title') or 'LocalAI Bench Studio Report'}",
        "",
        f"- **Run ID:** `{data.get('id') if data.get('id') is not None else 'ephemeral'}`",
        f"- **Created (UTC):** `{data.get('created_at', '')}`",
        "",
        "## Host System Snapshot",
        "",
        f"- **OS:** {system.get('os', 'unknown')} {system.get('os_release', '')} ({system.get('machine', '')})",
        f"- **Python:** {system.get('python_version', 'unknown')}",
        f"- **CPU:** {system.get('cpu_count_logical', '?')} logical cores"
        + (
            f" ({system.get('cpu_percent')}% util)"
            if system.get("cpu_percent") is not None
            else ""
        ),
        (
            f"- **RAM:** {system.get('ram_used_gb')}/{system.get('ram_total_gb')} GB ({system.get('ram_percent')}%)"
            if system.get("ram_total_gb") is not None
            else "- **RAM:** unavailable"
        ),
        "",
        "## Model Summary",
        "",
        "| Provider | Model | Endpoint | Avg TTFT (ms) | Avg Total (ms) | Avg Tok/s | Avg Chars/s | OK / Runs |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in model_summary:
        ttft = row.get("avg_ttft_ms")
        total = row.get("avg_total_ms")
        lines.append(
            f"| {_md_cell(row.get('provider', ''))} "
            f"| `{_md_cell(row.get('model', ''))}` "
            f"| `{_md_cell(row.get('endpoint_url', ''))}` "
            f"| {ttft if ttft is not None else '-'} "
            f"| {total if total is not None else '-'} "
            f"| {row.get('avg_tokens_per_sec', 0.0)} "
            f"| {row.get('avg_chars_per_sec', 0.0)} "
            f"| {row.get('ok_count', 0)} / {row.get('runs', 0)} |"
        )

    lines.extend(["", "## Side-by-Side Prompt Comparison", ""])

    for p in prompts:
        lines.append(f"### Prompt: {p.get('prompt_label', p.get('prompt_id', 'Prompt'))}")
        lines.append("")
        prompt_quote = "\n".join(f"> {line}" for line in str(p.get("prompt_text", "")).splitlines() or [""])
        lines.append(prompt_quote)
        lines.append("")
        if p.get("fastest_tps_model"):
            lines.append(f"- **Fastest Throughput:** `{p['fastest_tps_model']}`")
        if p.get("lowest_ttft_model"):
            lines.append(f"- **Lowest TTFT:** `{p['lowest_ttft_model']}`")
        lines.append("")
        lines.append(
            "| Provider | Model | Status | TTFT (ms) | Total (ms) | Tokens | Tok/s | Chars/s | Source |"
        )
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for entry in p.get("entries") or []:
            ttft_val = entry.get("ttft_ms")
            lines.append(
                f"| {_md_cell(entry.get('provider', ''))} "
                f"| `{_md_cell(entry.get('model', ''))}` "
                f"| {_md_cell(entry.get('status', ''))} "
                f"| {ttft_val if ttft_val is not None else '-'} "
                f"| {entry.get('total_ms', 0.0)} "
                f"| {entry.get('tokens_out', 0)} "
                f"| {entry.get('tokens_per_sec', 0.0)} "
                f"| {entry.get('chars_per_sec', 0.0)} "
                f"| {_md_cell(entry.get('token_source', ''))} |"
            )
        lines.append("")
        for entry in p.get("entries") or []:
            lines.append(f"#### Output — `{entry.get('model', '')}` ({entry.get('provider', '')})")
            if entry.get("status") == "ok":
                out_text = entry.get("output_text") or ""
                fence = _safe_fence(out_text)
                lines.append("")
                lines.append(f"{fence}text")
                lines.append(out_text)
                lines.append(fence)
            else:
                lines.append("")
                lines.append(f"Error: `{entry.get('error') or 'unknown error'}`")
            lines.append("")

    return redact_text("\n".join(lines).rstrip() + "\n")


def export_csv(run_data: Dict[str, Any]) -> str:
    """Serialize benchmark run entries as redacted, CSV-injection-safe CSV."""
    data = _prepare_run_payload(run_data)
    buf = io.StringIO()
    fieldnames = [
        "run_id",
        "provider",
        "model",
        "endpoint_url",
        "prompt_label",
        "status",
        "ttft_ms",
        "total_ms",
        "tokens_out",
        "tokens_per_sec",
        "chars_per_sec",
        "token_source",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    def _safe_cell(val: Any) -> str:
        s = redact_text(str("" if val is None else val))
        if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
            return "'" + s
        return s

    for entry in data.get("results") or []:
        writer.writerow(
            {
                "run_id": data.get("id", ""),
                "provider": _safe_cell(entry.get("provider")),
                "model": _safe_cell(entry.get("model")),
                "endpoint_url": _safe_cell(entry.get("endpoint_url")),
                "prompt_label": _safe_cell(entry.get("prompt_label") or entry.get("prompt_id")),
                "status": _safe_cell(entry.get("status")),
                "ttft_ms": entry.get("ttft_ms") if entry.get("ttft_ms") is not None else "",
                "total_ms": entry.get("total_ms", ""),
                "tokens_out": entry.get("tokens_out", 0),
                "tokens_per_sec": entry.get("tokens_per_sec", 0.0),
                "chars_per_sec": entry.get("chars_per_sec", 0.0),
                "token_source": _safe_cell(entry.get("token_source")),
            }
        )
    return redact_text(buf.getvalue())


def compare_runs(baseline_run: Dict[str, Any], candidate_run: Dict[str, Any]) -> Dict[str, Any]:
    """Compare per-model tok/s and TTFT deltas between a baseline run and candidate run."""
    base_prep = _prepare_run_payload(baseline_run)
    cand_prep = _prepare_run_payload(candidate_run)
    base_rows = {
        (r.get("provider", ""), r.get("model", "")): r
        for r in (base_prep.get("comparison", {}).get("model_summary") or [])
    }
    cand_rows = {
        (r.get("provider", ""), r.get("model", "")): r
        for r in (cand_prep.get("comparison", {}).get("model_summary") or [])
    }
    deltas: List[Dict[str, Any]] = []
    for key in sorted(set(base_rows.keys()) | set(cand_rows.keys())):
        b = base_rows.get(key)
        c = cand_rows.get(key)
        b_tps = float(b.get("avg_tokens_per_sec", 0.0)) if b else None
        c_tps = float(c.get("avg_tokens_per_sec", 0.0)) if c else None
        tps_pct = (
            round(((c_tps - b_tps) / b_tps) * 100.0, 2)
            if (b_tps is not None and c_tps is not None and b_tps > 0)
            else None
        )
        b_ttft = b.get("avg_ttft_ms") if b else None
        c_ttft = c.get("avg_ttft_ms") if c else None
        ttft_delta = (
            round(float(c_ttft) - float(b_ttft), 2)
            if (b_ttft is not None and c_ttft is not None)
            else None
        )
        deltas.append(
            {
                "provider": key[0],
                "model": key[1],
                "baseline_tps": b_tps,
                "candidate_tps": c_tps,
                "tps_delta_pct": tps_pct,
                "baseline_ttft_ms": b_ttft,
                "candidate_ttft_ms": c_ttft,
                "ttft_delta_ms": ttft_delta,
            }
        )
    return sanitize_data(
        {
            "baseline_id": base_prep.get("id"),
            "candidate_id": cand_prep.get("id"),
            "models": deltas,
        }
    )


def write_export(
    run_data: Dict[str, Any],
    output_path: Union[str, Path],
    fmt: str = "markdown",
) -> Path:
    """Write a redacted Markdown, JSON, or CSV report to disk using UTF-8 encoding."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt_norm = fmt.strip().lower()
    if fmt_norm in ("json",):
        content = export_json(run_data)
    elif fmt_norm in ("md", "markdown"):
        content = export_markdown(run_data)
    elif fmt_norm in ("csv",):
        content = export_csv(run_data)
    else:
        raise ValueError(f"Unsupported export format '{fmt}' (expected 'json', 'markdown', or 'csv')")

    path.write_text(content, encoding="utf-8")
    return path

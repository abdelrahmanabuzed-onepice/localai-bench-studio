"""Markdown and JSON benchmark report exporters with secret/IP redaction."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Union

from .benchmark import build_comparison_matrix
from .redact import atomic_write_text, redact_text, sanitize_data


def _md_cell(value: Any) -> str:
    return (
        str(value if value is not None else "")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("|", "\\|")
        .replace("`", "'")
    )


def _safe_fence(text: str) -> str:
    runs = re.findall(r"`+", text or "")
    max_len = max((len(r) for r in runs), default=0)
    return "`" * max(4, max_len + 1)


def _scrub_nonfinite(value: Any) -> Any:
    """Replace non-finite floats (NaN/Infinity) with None so JSON exports stay valid RFC 8259."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _scrub_nonfinite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_nonfinite(item) for item in value]
    if isinstance(value, tuple):
        return [_scrub_nonfinite(item) for item in value]
    return value


def _prepare_run_payload(run_data: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(run_data)
    if "comparison" not in payload:
        payload["comparison"] = build_comparison_matrix(payload.get("results") or [])
    return _scrub_nonfinite(sanitize_data(payload))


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
        f"# {_md_cell(data.get('title') or 'LocalAI Bench Studio Report')}",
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
        "| Provider | Model | Endpoint | Avg / P95 TTFT (ms) | Avg / P95 Total (ms) | Avg Tok/s | Avg Chars/s | OK / Runs |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in model_summary:
        ttft = row.get("avg_ttft_ms")
        p95_ttft = row.get("p95_ttft_ms")
        total = row.get("avg_total_ms")
        p95_total = row.get("p95_total_ms")
        ttft_cell = f"{ttft} / {p95_ttft}" if ttft is not None else "-"
        total_cell = f"{total} / {p95_total}" if total is not None else "-"
        lines.append(
            f"| {_md_cell(row.get('provider', ''))} "
            f"| `{_md_cell(row.get('model', ''))}` "
            f"| `{_md_cell(row.get('endpoint_url', ''))}` "
            f"| {ttft_cell} "
            f"| {total_cell} "
            f"| {row.get('avg_tokens_per_sec', 0.0)} "
            f"| {row.get('avg_chars_per_sec', 0.0)} "
            f"| {row.get('ok_count', 0)} / {row.get('runs', 0)} |"
        )

    rec = comparison.get("recommended_model")
    if rec:
        lines.extend([
            "",
            f"- **Recommended Model:** `{_md_cell(rec.get('model', ''))}` ({_md_cell(rec.get('provider', ''))}) — {rec.get('avg_tokens_per_sec', 0.0)} tok/s, {rec.get('success_rate_pct', 0.0)}% success",
        ])

    lines.extend(["", "## Side-by-Side Prompt Comparison", ""])

    for p in prompts:
        lines.append(f"### Prompt: {_md_cell(p.get('prompt_label') or p.get('prompt_id') or 'Prompt')}")
        lines.append("")
        prompt_quote = "\n".join(f"> {line}" for line in str(p.get("prompt_text", "")).splitlines() or [""])
        lines.append(prompt_quote)
        lines.append("")
        if p.get("fastest_tps_model"):
            lines.append(f"- **Fastest Throughput:** `{_md_cell(p['fastest_tps_model'])}`")
        if p.get("lowest_ttft_model"):
            lines.append(f"- **Lowest TTFT:** `{_md_cell(p['lowest_ttft_model'])}`")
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
            lines.append(f"#### Output — `{_md_cell(entry.get('model', ''))}` ({_md_cell(entry.get('provider', ''))})")
            if entry.get("status") == "ok":
                out_text = entry.get("output_text") or ""
                fence = _safe_fence(out_text)
                lines.append("")
                lines.append(f"{fence}text")
                lines.append(out_text)
                lines.append(fence)
            else:
                lines.append("")
                lines.append(f"Error: `{_md_cell(entry.get('error') or 'unknown error')}`")
            lines.append("")

    return redact_text("\n".join(lines).rstrip() + "\n")


def export_csv(run_data: Dict[str, Any], *, bom: bool = False) -> str:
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
        s = redact_text(str("" if val is None else val)).replace("\r\n", "\n").replace("\r", "\n")
        stripped = s.lstrip()
        if s and (s[0] in ("\t", "\r", "\n", "\v", "\f") or (stripped and stripped[0] in ("=", "+", "-", "@"))):
            return "'" + s
        return s

    for entry in data.get("results") or []:
        writer.writerow(
            {
                "run_id": _safe_cell(data.get("id", "")),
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
    out = redact_text(buf.getvalue())
    return ("\ufeff" + out) if bom else out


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
    def _finite_float(val):
        if val is None or isinstance(val, bool):
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None

    for key in sorted(set(base_rows.keys()) | set(cand_rows.keys())):
        b = base_rows.get(key)
        c = cand_rows.get(key)
        b_tps = _finite_float(b.get("avg_tokens_per_sec") if b else None)
        c_tps = _finite_float(c.get("avg_tokens_per_sec") if c else None)
        tps_pct = (
            round(((c_tps - b_tps) / b_tps) * 100.0, 2)
            if (b_tps is not None and c_tps is not None and b_tps > 0)
            else None
        )
        b_ttft = _finite_float(b.get("avg_ttft_ms") if b else None)
        c_ttft = _finite_float(c.get("avg_ttft_ms") if c else None)
        ttft_delta = (
            round(c_ttft - b_ttft, 2)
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


def export_comparison_markdown(baseline_run: Dict[str, Any], candidate_run: Dict[str, Any]) -> str:
    """Render a redacted Markdown comparison diff between baseline and candidate runs."""
    diff = compare_runs(baseline_run, candidate_run)
    base_title = _md_cell(baseline_run.get("title") or "Baseline")
    cand_title = _md_cell(candidate_run.get("title") or "Candidate")
    lines = [
        "# Benchmark Run Comparison",
        "",
        f"- **Baseline Run:** `{diff.get('baseline_id')}` ({base_title})",
        f"- **Candidate Run:** `{diff.get('candidate_id')}` ({cand_title})",
        "",
        "| Provider | Model | Baseline Tok/s | Candidate Tok/s | Delta % | TTFT Delta (ms) | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in diff.get("models") or []:
        pct = row.get("tps_delta_pct")
        ttft_d = row.get("ttft_delta_ms")
        if pct is None:
            verdict = "N/A"
        elif pct > 2.0:
            verdict = "FASTER"
        elif pct < -2.0:
            verdict = "REGRESSION"
        else:
            verdict = "UNCHANGED"
        lines.append(
            f"| {_md_cell(row.get('provider', ''))} "
            f"| `{_md_cell(row.get('model', ''))}` "
            f"| {row.get('baseline_tps') if row.get('baseline_tps') is not None else '-'} "
            f"| {row.get('candidate_tps') if row.get('candidate_tps') is not None else '-'} "
            f"| {f'{pct:+.2f}%' if pct is not None else '-'} "
            f"| {f'{ttft_d:+.2f}' if ttft_d is not None else '-'} "
            f"| {verdict} |"
        )
    return redact_text("\n".join(lines).rstrip() + "\n")


def write_export(
    run_data: Dict[str, Any],
    output_path: Union[str, Path],
    fmt: str = "markdown",
    *,
    bom: bool = False,
) -> Path:
    """Write a redacted Markdown, JSON, or CSV report to disk atomically with UTF-8 encoding."""
    fmt_norm = fmt.strip().lower()
    if fmt_norm in ("json",):
        content = export_json(run_data)
    elif fmt_norm in ("md", "markdown"):
        content = export_markdown(run_data)
    elif fmt_norm in ("csv",):
        content = export_csv(run_data, bom=bom)
    else:
        raise ValueError(f"Unsupported export format '{fmt}' (expected 'json', 'markdown', or 'csv')")

    return atomic_write_text(output_path, content, encoding="utf-8")

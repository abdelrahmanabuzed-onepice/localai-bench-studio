"""CLI entry point for LocalAI Bench Studio (`python -m localai_bench`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from .benchmark import run_benchmark
from .clients import probe_endpoint
from .config import (
    APP_NAME,
    APP_VERSION,
    DEFAULT_BENCH_TIMEOUT_SECONDS,
    DEFAULT_HOST,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_URL,
    DEFAULT_PORT,
    DEFAULT_PROBE_TIMEOUT_SECONDS,
)
from .exporter import (
    compare_runs,
    export_comparison_markdown,
    export_csv,
    export_json,
    export_markdown,
    write_export,
)
from .redact import install_redact_logging, sanitize_data
from .server import run_server
from .storage import BenchmarkStore
from .system_info import get_system_snapshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localai-bench",
        description=f"{APP_NAME} v{APP_VERSION} — Local AI Model Benchmark & Prompt Studio",
    )
    sub = parser.add_subparsers(dest="command")

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI web HUD (default 127.0.0.1:8765)")
    p_serve.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default 8765)")
    p_serve.add_argument("--db", default=None, help="Optional SQLite database path")

    # sysinfo
    sub.add_parser("sysinfo", help="Print redacted host CPU/RAM/OS telemetry JSON")

    # probe
    p_probe = sub.add_parser("probe", help="Probe local Ollama / OpenAI-compatible endpoints")
    p_probe.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    p_probe.add_argument("--openai-url", default=DEFAULT_OPENAI_URL)
    p_probe.add_argument(
        "--timeout", type=float, default=DEFAULT_PROBE_TIMEOUT_SECONDS, help="Timeout in seconds"
    )

    # bench
    p_bench = sub.add_parser("bench", help="Run a prompt benchmark across 1+ models")
    p_bench.add_argument("--provider", default="ollama", choices=["ollama", "openai", "llamacpp"])
    p_bench.add_argument("--url", default=None, help="Endpoint base URL")
    p_bench.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model name (repeat --model for side-by-side comparison)",
    )
    p_bench.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="Prompt text (repeat --prompt for multi-prompt suites)",
    )
    p_bench.add_argument(
        "--prompt-file",
        action="append",
        default=[],
        help="UTF-8 prompt file path (supports Arabic/multiline prompts)",
    )
    p_bench.add_argument("--title", default="CLI Benchmark Run")
    p_bench.add_argument("--temperature", type=float, default=0.2)
    p_bench.add_argument("--max-tokens", type=int, default=256)
    p_bench.add_argument("--timeout", type=float, default=DEFAULT_BENCH_TIMEOUT_SECONDS)
    p_bench.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p_bench.add_argument("--db", default=None, help="SQLite DB path")
    p_bench.add_argument("--export-json", default=None, help="Write JSON report to path")
    p_bench.add_argument("--export-md", default=None, help="Write Markdown report to path")
    p_bench.add_argument("--export-csv", default=None, help="Write CSV report to path")

    # history
    p_hist = sub.add_parser("history", help="List recent benchmark runs from SQLite")
    p_hist.add_argument("--limit", type=int, default=15)
    p_hist.add_argument("--db", default=None)

    # export
    p_exp = sub.add_parser("export", help="Export a saved run as Markdown, JSON, or CSV")
    p_exp.add_argument("--run-id", type=int, required=True)
    p_exp.add_argument("--format", default="markdown", choices=["markdown", "md", "json", "csv"])
    p_exp.add_argument("--output", default=None, help="Optional file path (UTF-8)")
    p_exp.add_argument("--db", default=None)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare per-model tok/s & TTFT deltas across two saved runs")
    p_cmp.add_argument("--baseline", type=int, required=True, help="Baseline run ID")
    p_cmp.add_argument("--candidate", type=int, required=True, help="Candidate run ID")
    p_cmp.add_argument("--format", default="json", choices=["json", "markdown", "md"], help="Comparison output format")
    p_cmp.add_argument("--output", default=None, help="Optional output file path (UTF-8)")
    p_cmp.add_argument("--db", default=None)

    return parser


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdio_utf8()
    install_redact_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None or args.command == "serve":
        host = getattr(args, "host", DEFAULT_HOST)
        port = getattr(args, "port", DEFAULT_PORT)
        db = getattr(args, "db", None)
        run_server(host=host, port=port, db_path=db)
        return 0

    if args.command == "sysinfo":
        print(json.dumps(sanitize_data(get_system_snapshot()), indent=2, ensure_ascii=False))
        return 0

    if args.command == "probe":
        results = [
            probe_endpoint("Local Ollama", "ollama", args.ollama_url, timeout=args.timeout),
            probe_endpoint(
                "Local llama.cpp / OpenAI", "openai", args.openai_url, timeout=args.timeout
            ),
        ]
        print(json.dumps(sanitize_data({"endpoints": results}), indent=2, ensure_ascii=False))
        return 0

    if args.command == "bench":
        provider = "openai" if args.provider == "llamacpp" else args.provider
        base_url = args.url or (
            DEFAULT_OLLAMA_URL if provider == "ollama" else DEFAULT_OPENAI_URL
        )
        targets: List[Dict[str, Any]] = [
            {
                "provider": provider,
                "base_url": base_url,
                "model": m,
                "api_key": args.api_key,
            }
            for m in args.model
        ]
        prompts: List[Dict[str, Any]] = [
            {"id": f"p{i}", "label": f"Prompt {i}", "text": p}
            for i, p in enumerate(args.prompt, start=1)
        ]
        for raw_pf in args.prompt_file:
            pf = Path(raw_pf)
            if not pf.exists() or not pf.is_file():
                print(f"Prompt file not found: {pf}", file=sys.stderr)
                return 2
            content = pf.read_text(encoding="utf-8").strip()
            if content:
                idx = len(prompts) + 1
                prompts.append({"id": f"p{idx}", "label": pf.stem, "text": content})
        if not prompts:
            print("At least one --prompt or --prompt-file with non-empty text is required", file=sys.stderr)
            return 2

        store = BenchmarkStore(db_path=args.db)
        run_data = run_benchmark(
            targets=targets,
            prompts=prompts,
            title=args.title,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            store=store,
        )
        if args.export_json:
            write_export(run_data, args.export_json, fmt="json")
        if args.export_md:
            write_export(run_data, args.export_md, fmt="markdown")
        if args.export_csv:
            write_export(run_data, args.export_csv, fmt="csv")
        print(export_json(run_data))
        return 0

    if args.command == "history":
        store = BenchmarkStore(db_path=args.db)
        payload = sanitize_data({"runs": store.list_runs(limit=args.limit)})
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "export":
        store = BenchmarkStore(db_path=args.db)
        run_data = store.get_run(args.run_id)
        if run_data is None:
            print(f"Run ID {args.run_id} not found", file=sys.stderr)
            return 1
        if args.output:
            write_export(run_data, args.output, fmt=args.format)
        else:
            if args.format == "json":
                print(export_json(run_data))
            elif args.format == "csv":
                print(export_csv(run_data))
            else:
                print(export_markdown(run_data))
        return 0

    if args.command == "compare":
        store = BenchmarkStore(db_path=args.db)
        baseline_run = store.get_run(args.baseline)
        if baseline_run is None:
            print(f"Baseline run ID {args.baseline} not found", file=sys.stderr)
            return 1
        candidate_run = store.get_run(args.candidate)
        if candidate_run is None:
            print(f"Candidate run ID {args.candidate} not found", file=sys.stderr)
            return 1
        if args.format in ("markdown", "md"):
            rendered = export_comparison_markdown(baseline_run, candidate_run)
        else:
            delta_report = compare_runs(baseline_run, candidate_run)
            rendered = json.dumps(delta_report, indent=2, ensure_ascii=False)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        else:
            print(rendered)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

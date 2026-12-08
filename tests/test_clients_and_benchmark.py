"""Tests for Ollama & OpenAI-compatible probes, offline fallback, and benchmark runner."""

from __future__ import annotations

from pathlib import Path

from localai_bench.benchmark import run_benchmark
from localai_bench.clients import generate_prompt, probe_endpoint
from localai_bench.redact import REDACTED_IP, REDACTED_SECRET
from localai_bench.storage import BenchmarkStore


def test_probe_ollama_and_openai_and_offline(mock_ollama_url, mock_openai_url, offline_url):
    openai_url, captured_auth = mock_openai_url

    ollama_res = probe_endpoint("Ollama Mock", "ollama", mock_ollama_url)
    assert ollama_res["online"] is True
    assert ollama_res["provider"] == "ollama"
    names = [m["name"] for m in ollama_res["models"]]
    assert "llama3.2:latest" in names
    assert "qwen2.5:7b" in names

    openai_res = probe_endpoint(
        "OpenAI Mock", "openai", openai_url, api_key="sk-local-test-1234567890"
    )
    assert openai_res["online"] is True
    assert openai_res["provider"] == "openai"
    assert any(m["name"] == "llamacpp-qwen-7b" for m in openai_res["models"])
    assert "Bearer sk-local-test-1234567890" in captured_auth

    off_res = probe_endpoint("Dead Endpoint", "ollama", offline_url, timeout=0.5)
    assert off_res["online"] is False
    assert off_res["models"] == []
    assert off_res["error"]

    bad_res = probe_endpoint("Bad URL", "ollama", "ftp://not-http")
    assert bad_res["online"] is False
    assert "Invalid HTTP(S)" in bad_res["error"]


def test_generate_prompt_streaming_and_non_streaming(mock_ollama_url, mock_openai_url):
    openai_url, _ = mock_openai_url

    ol_out = generate_prompt("ollama", mock_ollama_url, "llama3.2:latest", "Hello benchmark")
    assert ol_out["status"] == "ok"
    assert ol_out["token_source"] == "reported"
    assert ol_out["tokens_out"] == 24
    assert ol_out["tokens_per_sec"] == 120.0
    assert ol_out["ttft_ms"] is not None
    assert ol_out["ttft_ms"] <= ol_out["total_ms"]
    assert ol_out["chars_per_sec"] > 0

    oa_sse = generate_prompt("openai", openai_url, "llamacpp-qwen-7b", "Hello SSE")
    assert oa_sse["status"] == "ok"
    assert oa_sse["token_source"] == "reported"
    assert oa_sse["tokens_out"] == 15
    assert oa_sse["tokens_per_sec"] == 95.25
    assert "SSE stream output OK." in oa_sse["output_text"]

    oa_json = generate_prompt("llamacpp", openai_url, "llamacpp-json-only", "Hello JSON")
    assert oa_json["status"] == "ok"
    assert oa_json["provider"] == "openai"
    assert oa_json["tokens_out"] == 18
    assert oa_json["tokens_per_sec"] == 64.5
    assert "Non-stream reply" in oa_json["output_text"]


def test_run_benchmark_matrix_and_redaction(tmp_path: Path, mock_ollama_url, mock_openai_url, offline_url):
    openai_url, _ = mock_openai_url
    store = BenchmarkStore(db_path=tmp_path / "bench.sqlite")

    run = run_benchmark(
        title="Cross-Provider Comparison from 8.8.8.8",
        targets=[
            {"provider": "ollama", "base_url": mock_ollama_url, "model": "llama3.2:latest"},
            {
                "provider": "openai",
                "base_url": openai_url,
                "model": "llamacpp-qwen-7b",
                "api_key": "sk-secretkeyvalue123456",
            },
            {"provider": "ollama", "base_url": offline_url, "model": "offline-model"},
        ],
        prompts=[
            {"id": "p1", "label": "Redaction Check", "text": "Summarize host 8.8.8.8 with key sk-secretkeyvalue123456"},
        ],
        store=store,
    )

    assert run["id"] is not None
    assert REDACTED_IP in run["title"]
    assert "8.8.8.8" not in run["title"]
    assert "sk-secretkeyvalue123456" not in str(run)

    prompts_matrix = run["comparison"]["prompts"]
    assert len(prompts_matrix) == 1
    assert prompts_matrix[0]["fastest_tps_model"] == "llama3.2:latest"

    ok_entries = [e for e in prompts_matrix[0]["entries"] if e["status"] == "ok"]
    err_entries = [e for e in prompts_matrix[0]["entries"] if e["status"] == "error"]
    assert len(ok_entries) == 2
    assert len(err_entries) == 1
    assert REDACTED_SECRET in prompts_matrix[0]["prompt_text"]
    assert REDACTED_IP in prompts_matrix[0]["prompt_text"]


def test_http_500_and_validation_edge_cases(mock_ollama_url, mock_openai_url):
    openai_url, _ = mock_openai_url

    broken = generate_prompt("ollama", mock_ollama_url, "broken-model", "Trigger 500")
    assert broken["status"] == "error"
    assert broken["tokens_out"] == 0
    assert broken["error"]

    ol_json_err = generate_prompt("ollama", mock_ollama_url, "json-error-model", "Trigger JSON error")
    assert ol_json_err["status"] == "error"
    assert "not found" in ol_json_err["error"]

    oa_json_err = generate_prompt("openai", openai_url, "openai-json-error", "Trigger OpenAI error")
    assert oa_json_err["status"] == "error"
    assert "simulated openai error" in oa_json_err["error"]

    oa_ms = generate_prompt("openai", openai_url, "llamacpp-predicted-ms", "Check predicted_ms")
    assert oa_ms["status"] == "ok"
    assert oa_ms["tokens_out"] == 20
    assert oa_ms["tokens_per_sec"] == 80.0

    est = generate_prompt("ollama", mock_ollama_url, "estimated-model", "Estimate tokens")
    assert est["status"] == "ok"
    assert est["token_source"] == "estimated"
    assert est["tokens_out"] >= 1
    assert est["tokens_per_sec"] > 0

    # Duplicate prompt IDs must not silently merge in comparison matrix
    ephemeral = run_benchmark(
        targets=[
            {"provider": "ollama", "base_url": mock_ollama_url, "model": "llama3.2:latest"},
            {"provider": "openai", "base_url": openai_url, "model": "llama3.2:latest"},
        ],
        prompts=[
            {"id": "dup", "label": "First", "text": "Prompt one"},
            {"id": "dup", "label": "Second", "text": "Prompt two"},
        ],
        store=None,
    )
    assert len(ephemeral["comparison"]["prompts"]) == 2
    assert ephemeral["comparison"]["prompts"][0]["fastest_tps_key"] == (
        f"ollama::llama3.2:latest::{mock_ollama_url}"
    )

    import pytest

    with pytest.raises(ValueError):
        run_benchmark(targets=[], prompts=[{"id": "p1", "label": "P", "text": "Hi"}])
    with pytest.raises(ValueError):
        run_benchmark(
            targets=[{"provider": "ollama", "base_url": mock_ollama_url, "model": "llama3.2:latest"}],
            prompts=[{"id": "p1", "label": "P", "text": "   "}],
        )


def test_stream_output_truncation_and_memory_guard(mock_ollama_url):
    import pytest

    from localai_bench.benchmark import BenchmarkGuardError, check_memory_headroom
    from localai_bench.clients import _build_client_timeout

    timeout_cfg = _build_client_timeout(60.0)
    assert timeout_cfg.connect == 5.0
    assert timeout_cfg.read == 60.0

    capped = generate_prompt(
        "ollama",
        mock_ollama_url,
        "llama3.2:latest",
        "Check output bound",
        max_output_chars=12,
    )
    assert capped["status"] == "ok"
    assert capped["output_truncated"] is True
    assert len(capped["output_text"]) <= 12

    warn_state = check_memory_headroom(
        max_ram_pct=92.0,
        warn_ram_pct=85.0,
        snapshot={"ram_percent": 87.5, "ram_available_gb": 2.4},
    )
    assert warn_state["ok"] is True
    assert warn_state["level"] == "warn"

    with pytest.raises(BenchmarkGuardError):
        run_benchmark(
            targets=[{"provider": "ollama", "base_url": mock_ollama_url, "model": "llama3.2:latest"}],
            prompts=[{"id": "p1", "label": "P", "text": "Guard test"}],
            max_ram_pct=1.0,
        )


def test_cycle278_nonfinite_timeout_headroom_and_percentile_guards():
    import pytest

    from localai_bench.benchmark import _percentile, check_memory_headroom
    from localai_bench.clients import _build_client_timeout

    for bad_timeout in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            _build_client_timeout(bad_timeout)  # type: ignore[arg-type]

    for bad_pct in (float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            check_memory_headroom(max_ram_pct=bad_pct, snapshot={"ram_percent": 50.0})  # type: ignore[arg-type]

    unknown_nan = check_memory_headroom(snapshot={"ram_percent": float("nan"), "ram_available_gb": 1.0})
    assert unknown_nan["level"] == "unknown"
    assert unknown_nan["ram_percent"] is None

    assert _percentile([float("nan"), 10.0, float("inf"), 30.0], 50.0) == 20.0
    assert _percentile([float("nan"), float("inf")], 95.0) is None


def test_cycle_498_reasoning_ttft_prefill_sse_keepalive_p50_total_and_compare_titles() -> None:
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from localai_bench.benchmark import build_comparison_matrix
    from localai_bench.exporter import export_comparison_markdown

    class _ReasoningHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 0:
                self.rfile.read(length)
            if self.path == "/api/generate":
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                lines = [
                    json.dumps({"thinking": "Analyzing Arabic prompt", "done": False}),
                ]
                self.wfile.write((lines[0] + "\n").encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.06)
                second = json.dumps({
                    "response": "Final Answer",
                    "done": True,
                    "prompt_eval_count": 32,
                    "prompt_eval_duration": 16_000_000,
                    "eval_count": 10,
                    "eval_duration": 100_000_000,
                })
                self.wfile.write((second + "\n").encode("utf-8"))
                self.wfile.flush()
                return

            if self.path == "/v1/chat/completions":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    ": keepalive ping",
                    "data: :comment",
                    "data: {not-valid-json",
                    "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "Step 1"}}]}),
                ]
                for ev in events:
                    self.wfile.write((ev + "\n\n").encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.06)
                tail = "data: " + json.dumps({
                    "choices": [{"delta": {"content": "Answer OK"}}],
                    "timings": {"prompt_n": 16, "prompt_per_second": 480.5, "predicted_n": 8, "predicted_per_second": 80.0},
                })
                self.wfile.write((tail + "\n\ndata: [DONE]\n\n").encode("utf-8"))
                self.wfile.flush()
                return

            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _ReasoningHandler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        ol = generate_prompt("ollama", base_url, "deepseek-r1:8b", "مرحبا")
        assert ol["status"] == "ok"
        assert ol["output_text"] == "Final Answer"
        assert ol["reasoning_chars"] == len("Analyzing Arabic prompt")
        assert ol["prompt_tokens"] == 32
        assert ol["prompt_tps"] == 2000.0
        # First token (thinking) fired BEFORE the 60ms delay before response
        assert ol["ttft_ms"] < ol["total_ms"]

        oa = generate_prompt("openai", base_url, "qwen3:8b", "Hello")
        assert oa["status"] == "ok"
        assert oa["output_text"] == "Answer OK"
        assert oa["reasoning_chars"] == len("Step 1")
        assert oa["prompt_tokens"] == 16
        assert oa["prompt_tps"] == 480.5
        assert oa["ttft_ms"] < oa["total_ms"]
    finally:
        srv.shutdown()
        srv.server_close()

    matrix = build_comparison_matrix([
        {"provider": "ollama", "model": "qwen3:8b", "endpoint_url": "http://127.0.0.1:11434", "prompt_id": "p1", "status": "ok", "ttft_ms": 15.0, "total_ms": 100.0, "tokens_per_sec": 80.0, "prompt_tps": 1000.0},
        {"provider": "ollama", "model": "qwen3:8b", "endpoint_url": "http://127.0.0.1:11434", "prompt_id": "p2", "status": "ok", "ttft_ms": 25.0, "total_ms": 300.0, "tokens_per_sec": 90.0, "prompt_tps": 1200.0},
    ])
    summary = matrix["model_summary"][0]
    assert summary["p50_total_ms"] == 200.0
    assert summary["avg_prompt_tps"] == 1100.0

    diff_md = export_comparison_markdown(
        {"id": 1, "title": "Base 8.8.8.8 Run", "results": [{"provider": "ollama", "model": "qwen3", "status": "ok", "ttft_ms": 20.0, "total_ms": 100.0, "tokens_out": 10, "tokens_per_sec": 50.0, "chars_per_sec": 150.0}]},
        {"id": 2, "title": "Vulkan iGPU Run", "results": [{"provider": "ollama", "model": "qwen3", "status": "ok", "ttft_ms": 10.0, "total_ms": 70.0, "tokens_out": 10, "tokens_per_sec": 80.0, "chars_per_sec": 240.0}]},
    )
    assert "8.8.8.8" not in diff_md
    assert "Vulkan iGPU Run" in diff_md
    assert REDACTED_IP in diff_md


def test_cycle_515_arabic_presentation_tokens_and_openai_reasoning_alias() -> None:
    from localai_bench.clients import _extract_openai_reasoning, estimate_tokens

    # Arabic Presentation Forms-A/B should follow denser 2 chars/token heuristic (not 4)
    arabic_pres = "\ufef5\ufe8d\ufe91\ufe97" * 10  # 40 chars
    assert estimate_tokens(arabic_pres) == 20

    # Modern OpenAI/Ollama compat 'reasoning' alias extracted in stream & non-stream payloads
    assert _extract_openai_reasoning({"choices": [{"delta": {"reasoning": "Trace step 1"}}]}) == "Trace step 1"
    assert _extract_openai_reasoning({"choices": [{"message": {"reasoning": "Trace complete"}}]}) == "Trace complete"


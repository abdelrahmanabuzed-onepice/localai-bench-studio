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

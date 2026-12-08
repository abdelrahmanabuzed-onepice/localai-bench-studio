"""Tests for SQLite WAL persistence and Markdown/JSON report exporting."""

from __future__ import annotations

import json
from pathlib import Path

from localai_bench.exporter import (
    compare_runs,
    export_comparison_markdown,
    export_csv,
    export_json,
    export_markdown,
    write_export,
)
from localai_bench.redact import REDACTED_IP, REDACTED_SECRET
from localai_bench.storage import BenchmarkStore


def test_sqlite_wal_and_crud(tmp_path: Path):
    db_file = tmp_path / "studio.sqlite"
    store = BenchmarkStore(db_path=db_file, seed_defaults=True)

    pragmas = store.get_pragmas()
    assert pragmas["journal_mode"].lower() == "wal"
    assert pragmas["busy_timeout"] == 5000

    eps = store.list_endpoints()
    assert len(eps) == 2

    added = store.upsert_endpoint("Custom Node", "openai", "http://alice:pw@127.0.0.1:9000/")
    assert added["base_url"] == "http://127.0.0.1:9000"
    assert "alice" not in added["base_url"]

    run_id = store.save_run(
        title="Persistence Test 8.8.8.8",
        system_snapshot={"os": "Windows", "python_version": "3.9.6", "cpu_count_logical": 8},
        config={"api_key": "sk-supersecret12345678"},
        results=[
            {
                "provider": "ollama",
                "endpoint_url": "http://user:pass@127.0.0.1:11434",
                "model": "llama3.2:latest",
                "prompt_id": "p1",
                "prompt_label": "Check",
                "prompt_text": "Ping 8.8.8.8 with token=tok12345",
                "output_text": "Reply from 127.0.0.1 avoiding 203.0.113.5",
                "ttft_ms": 12.5,
                "total_ms": 100.0,
                "tokens_out": 20,
                "tokens_per_sec": 200.0,
                "chars_per_sec": 450.0,
                "token_source": "reported",
                "status": "ok",
                "error": None,
            }
        ],
    )

    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["id"] == run_id

    loaded = store.get_run(run_id)
    assert loaded is not None
    assert loaded["config"]["api_key"] == REDACTED_SECRET
    res = loaded["results"][0]
    assert res["endpoint_url"] == "http://127.0.0.1:11434"
    assert "8.8.8.8" not in res["prompt_text"]
    assert "203.0.113.5" not in res["output_text"]
    assert "127.0.0.1" in res["output_text"]
    assert REDACTED_IP in res["output_text"]

    # Export JSON and Markdown with redaction check
    json_str = export_json(loaded)
    parsed = json.loads(json_str)
    assert parsed["id"] == run_id
    assert "comparison" in parsed
    assert "8.8.8.8" not in json_str
    assert "tok12345" not in json_str

    md_str = export_markdown(loaded)
    assert "# Persistence Test [REDACTED-IP]" in md_str
    assert "llama3.2:latest" in md_str
    assert "203.0.113.5" not in md_str
    assert "127.0.0.1" in md_str

    md_path = write_export(loaded, tmp_path / "out" / "report.md", fmt="markdown")
    json_path = write_export(loaded, tmp_path / "out" / "report.json", fmt="json")
    csv_path = write_export(loaded, tmp_path / "out" / "report.csv", fmt="csv")
    assert md_path.read_text(encoding="utf-8") == md_str
    assert json_path.read_text(encoding="utf-8") == json_str
    csv_str = csv_path.read_text(encoding="utf-8")
    assert "tokens_per_sec" in csv_str
    assert "llama3.2:latest" in csv_str
    assert "203.0.113.5" not in csv_str

    diff = compare_runs(loaded, loaded)
    assert diff["models"][0]["tps_delta_pct"] == 0.0

    assert store.delete_run(run_id) is True
    assert store.get_run(run_id) is None
    assert store.delete_endpoint(added["id"]) is True


def test_markdown_escaping_and_concurrent_wal_writes(tmp_path: Path):
    import threading

    db_file = tmp_path / "concurrent.sqlite"
    store = BenchmarkStore(db_path=db_file, seed_defaults=True)

    errors = []

    def worker(idx: int) -> None:
        try:
            for j in range(4):
                store.save_run(
                    title=f"Worker {idx}-{j}",
                    system_snapshot={"os": "Windows"},
                    config={"worker": idx},
                    results=[
                        {
                            "provider": "openai",
                            "endpoint_url": "http://127.0.0.1:8080",
                            "model": "model|v1",
                            "prompt_id": "p1",
                            "prompt_label": "Code",
                            "prompt_text": "Show code\nwith two lines",
                            "output_text": "```python\nprint('hello')\n```",
                            "ttft_ms": 5.0,
                            "total_ms": 20.0,
                            "tokens_out": 10,
                            "tokens_per_sec": 50.0,
                            "chars_per_sec": 120.0,
                            "token_source": "reported",
                            "status": "ok",
                            "error": None,
                        }
                    ],
                )
        except Exception as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    runs = store.list_runs(limit=50)
    assert len(runs) == 32

    sample = store.get_run(runs[0]["id"])
    assert sample is not None
    md = export_markdown(sample)
    assert "model\\|v1" in md
    assert "````text" in md
    assert "```python" in md


def test_p95_percentile_stats_recommendation_and_comparison_markdown():
    from localai_bench.benchmark import build_comparison_matrix

    base_results = [
        {"provider": "ollama", "endpoint_url": "http://127.0.0.1:11434", "model": "qwen2.5:7b", "prompt_id": "p1", "ttft_ms": 100.0, "total_ms": 500.0, "tokens_out": 20, "tokens_per_sec": 40.0, "chars_per_sec": 160.0, "status": "ok"},
        {"provider": "ollama", "endpoint_url": "http://127.0.0.1:11434", "model": "qwen2.5:7b", "prompt_id": "p2", "ttft_ms": 200.0, "total_ms": 1000.0, "tokens_out": 20, "tokens_per_sec": 20.0, "chars_per_sec": 80.0, "status": "ok"},
        {"provider": "ollama", "endpoint_url": "http://127.0.0.1:11434", "model": "dolphin-llama3", "prompt_id": "p1", "ttft_ms": 150.0, "total_ms": 900.0, "tokens_out": 0, "tokens_per_sec": 0.0, "chars_per_sec": 0.0, "status": "error"},
    ]
    cand_results = [
        {"provider": "ollama", "endpoint_url": "http://127.0.0.1:11434", "model": "qwen2.5:7b", "prompt_id": "p1", "ttft_ms": 60.0, "total_ms": 300.0, "tokens_out": 20, "tokens_per_sec": 60.0, "chars_per_sec": 240.0, "status": "ok"},
    ]
    mat = build_comparison_matrix(base_results)
    qwen_row = next(r for r in mat["model_summary"] if r["model"] == "qwen2.5:7b")
    assert qwen_row["p95_ttft_ms"] == 195.0
    assert qwen_row["p95_total_ms"] == 975.0
    assert qwen_row["success_rate_pct"] == 100.0
    assert mat["recommended_model"]["model"] == "qwen2.5:7b"

    diff_md = export_comparison_markdown(
        {"id": 1, "results": base_results},
        {"id": 2, "results": cand_results},
    )
    assert "Benchmark Run Comparison" in diff_md
    assert "qwen2.5:7b" in diff_md
    assert "FASTER" in diff_md


def test_cycle278_compare_runs_handles_none_and_nonfinite_tps_safely():
    base_run = {
        "id": 10,
        "results": [],
        "comparison": {
            "prompts": [],
            "model_summary": [
                {"provider": "ollama", "model": "nan-model", "avg_tokens_per_sec": float("nan"), "avg_ttft_ms": None}
            ],
        },
    }
    cand_run = {
        "id": 11,
        "results": [],
        "comparison": {
            "prompts": [],
            "model_summary": [
                {"provider": "ollama", "model": "nan-model", "avg_tokens_per_sec": None, "avg_ttft_ms": None}
            ],
        },
    }
    diff = compare_runs(base_run, cand_run)
    assert diff["models"][0]["baseline_tps"] is None
    assert diff["models"][0]["candidate_tps"] is None
    assert diff["models"][0]["tps_delta_pct"] is None
    md = export_comparison_markdown(base_run, cand_run)
    assert "N/A" in md



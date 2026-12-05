"""Tests for FastAPI web HUD routes, system_info fallback, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from localai_bench import __main__ as cli
from localai_bench import system_info
from localai_bench.config import DEFAULT_HOST
from localai_bench.server import create_app


def test_default_host_is_localhost():
    assert DEFAULT_HOST == "127.0.0.1"


def test_system_info_and_psutil_fallback(monkeypatch):
    snap = system_info.get_system_snapshot()
    assert snap["python_version"]
    assert snap["os"]

    monkeypatch.setattr(system_info, "psutil", None)
    fallback = system_info.get_system_snapshot()
    assert fallback["psutil_available"] is False
    assert fallback["ram_total_gb"] is None
    assert fallback["cpu_count_logical"] is not None


def test_fastapi_routes_end_to_end(tmp_path: Path, mock_ollama_url, mock_openai_url, offline_url):
    openai_url, _ = mock_openai_url
    app = create_app(db_path=tmp_path / "api.sqlite")
    client = TestClient(app)

    # HUD HTML & Obsidian/Gold CSS
    home = client.get("/")
    assert home.status_code == 200
    assert "LocalAI Bench Studio" in home.text
    assert "/static/styles.css" in home.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "#0f172a" in css.text
    assert "#1e293b" in css.text
    assert "#d4af37" in css.text
    assert "#e2e8f0" in css.text

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["sqlite"]["journal_mode"].lower() == "wal"
    assert health["sqlite"]["busy_timeout"] == 5000

    sys_resp = client.get("/api/system")
    assert sys_resp.status_code == 200
    assert "python_version" in sys_resp.json()

    # Endpoints CRUD + invalid URL rejection
    assert (
        client.post(
            "/api/endpoints",
            json={"name": "Blank", "provider": "ollama", "base_url": "    "},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/endpoints",
            json={"name": "FTP", "provider": "ollama", "base_url": "ftp://8.8.8.8"},
        ).status_code
        == 400
    )

    ep_add = client.post(
        "/api/endpoints",
        json={"name": "Mock Ollama", "provider": "ollama", "base_url": mock_ollama_url},
    )
    assert ep_add.status_code == 200
    ep_id = ep_add.json()["endpoint"]["id"]

    # Probe saved DB endpoints preserves ID; empty explicit list returns []
    probe_db = client.post("/api/probe", json={})
    assert probe_db.status_code == 200
    assert any(ep.get("id") == ep_id for ep in probe_db.json()["endpoints"])

    probe_empty = client.post("/api/probe", json={"endpoints": []})
    assert probe_empty.status_code == 200
    assert probe_empty.json()["endpoints"] == []

    # Probe mock + offline
    probe = client.post(
        "/api/probe",
        json={
            "endpoints": [
                {"name": "Mock Ollama", "provider": "ollama", "base_url": mock_ollama_url},
                {"name": "Mock OpenAI", "provider": "openai", "base_url": openai_url},
                {"name": "Offline", "provider": "ollama", "base_url": offline_url},
            ],
            "timeout": 1.0,
        },
    )
    assert probe.status_code == 200
    probed = probe.json()["endpoints"]
    assert probed[0]["online"] is True
    assert probed[1]["online"] is True
    assert probed[2]["online"] is False

    # Benchmark run via API
    bench = client.post(
        "/api/benchmark",
        json={
            "title": "API Run from 8.8.8.8",
            "targets": [
                {"provider": "ollama", "base_url": mock_ollama_url, "model": "llama3.2:latest"},
                {
                    "provider": "openai",
                    "base_url": openai_url,
                    "model": "llamacpp-qwen-7b",
                    "api_key": "sk-api-secret-987654321",
                },
            ],
            "prompts": [{"id": "p1", "label": "Greeting", "text": "Say hello cleanly."}],
        },
    )
    assert bench.status_code == 200
    run_payload = bench.json()
    run_id = run_payload["id"]
    assert run_id is not None
    assert "sk-api-secret-987654321" not in bench.text
    assert "8.8.8.8" not in bench.text

    # Run listing, detail, export, and delete
    runs_list = client.get("/api/runs").json()["runs"]
    assert len(runs_list) == 1

    run_detail = client.get(f"/api/runs/{run_id}")
    assert run_detail.status_code == 200
    assert len(run_detail.json()["results"]) == 2

    exp_md = client.get(f"/api/runs/{run_id}/export?format=markdown&download=true")
    assert exp_md.status_code == 200
    assert "Side-by-Side Prompt Comparison" in exp_md.text
    assert "attachment;" in exp_md.headers.get("content-disposition", "")

    exp_json = client.get(f"/api/runs/{run_id}/export?format=json")
    assert exp_json.status_code == 200
    assert json.loads(exp_json.text)["id"] == run_id

    exp_csv = client.get(f"/api/runs/{run_id}/export?format=csv&download=true")
    assert exp_csv.status_code == 200
    assert "text/csv" in exp_csv.headers.get("content-type", "")
    assert "attachment;" in exp_csv.headers.get("content-disposition", "")
    assert "provider,model," in exp_csv.text
    assert "8.8.8.8" not in exp_csv.text

    cmp_ok = client.get(f"/api/runs/compare?baseline_id={run_id}&candidate_id={run_id}")
    assert cmp_ok.status_code == 200
    cmp_payload = cmp_ok.json()
    assert cmp_payload["baseline_id"] == run_id
    assert cmp_payload["candidate_id"] == run_id
    assert len(cmp_payload["models"]) == 2
    assert cmp_payload["models"][0]["tps_delta_pct"] == 0.0

    cmp_missing = client.get(f"/api/runs/compare?baseline_id={run_id}&candidate_id=999999")
    assert cmp_missing.status_code == 404

    assert client.delete(f"/api/endpoints/{ep_id}").status_code == 200
    assert client.delete(f"/api/endpoints/{ep_id}").status_code == 404
    assert client.delete(f"/api/runs/{run_id}").status_code == 200
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.get(f"/api/runs/{run_id}/export?format=json").status_code == 404


def test_cli_commands(tmp_path: Path, capsys, mock_ollama_url, offline_url):
    db_path = tmp_path / "cli.sqlite"
    md_out = tmp_path / "cli_report.md"
    json_out = tmp_path / "cli_report.json"

    assert cli.main(["sysinfo"]) == 0
    out_sys = json.loads(capsys.readouterr().out)
    assert "python_version" in out_sys

    assert cli.main(["probe", "--ollama-url", mock_ollama_url, "--openai-url", offline_url, "--timeout", "1"]) == 0
    out_probe = json.loads(capsys.readouterr().out)
    assert out_probe["endpoints"][0]["online"] is True
    assert out_probe["endpoints"][1]["online"] is False

    rc = cli.main(
        [
            "bench",
            "--provider",
            "ollama",
            "--url",
            mock_ollama_url,
            "--model",
            "llama3.2:latest",
            "--model",
            "qwen2.5:7b",
            "--prompt",
            "Test CLI prompt",
            "--db",
            str(db_path),
            "--export-md",
            str(md_out),
            "--export-json",
            str(json_out),
        ]
    )
    assert rc == 0
    bench_json = json.loads(capsys.readouterr().out)
    run_id = bench_json["id"]
    assert md_out.exists() and "llama3.2:latest" in md_out.read_text(encoding="utf-8")
    assert json_out.exists()

    assert cli.main(["history", "--db", str(db_path)]) == 0
    hist = json.loads(capsys.readouterr().out)
    assert len(hist["runs"]) == 1

    assert cli.main(["export", "--run-id", str(run_id), "--format", "markdown", "--db", str(db_path)]) == 0
    md_stdout = capsys.readouterr().out
    assert "# CLI Benchmark Run" in md_stdout


def test_live_uvicorn_localhost_startup(tmp_path: Path):
    import socket
    import subprocess
    import sys
    import time
    import httpx

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "localai_bench",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--db",
            str(tmp_path / "live.sqlite"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        healthy = False
        for _ in range(40):
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=0.5)
                if r.status_code == 200:
                    assert r.json()["sqlite"]["journal_mode"].lower() == "wal"
                    assert httpx.get(f"http://127.0.0.1:{port}/static/app.js", timeout=0.5).status_code == 200
                    healthy = True
                    break
            except Exception:
                time.sleep(0.15)
        assert healthy, "Live uvicorn server failed to become healthy"
    finally:
        proc.terminate()
        proc.wait(timeout=5)

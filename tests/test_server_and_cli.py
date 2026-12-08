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

    # New CSV export and --prompt-file + compare subcommands
    assert cli.main(["export", "--run-id", str(run_id), "--format", "csv", "--db", str(db_path)]) == 0
    csv_stdout = capsys.readouterr().out
    assert "provider,model," in csv_stdout
    assert "llama3.2:latest" in csv_stdout

    ar_prompt_file = tmp_path / "ar_prompt.txt"
    ar_prompt_file.write_text("اشرح الفرق بين TLS و mTLS بإيجاز.", encoding="utf-8")
    csv_out = tmp_path / "cli_report.csv"
    assert (
        cli.main(
            [
                "bench",
                "--provider",
                "ollama",
                "--url",
                mock_ollama_url,
                "--model",
                "llama3.2:latest",
                "--prompt-file",
                str(ar_prompt_file),
                "--db",
                str(db_path),
                "--export-csv",
                str(csv_out),
            ]
        )
        == 0
    )
    run_id_2 = json.loads(capsys.readouterr().out)["id"]
    assert csv_out.is_file() and "ar_prompt" in csv_out.read_text(encoding="utf-8")

    assert cli.main(["compare", "--baseline", str(run_id), "--candidate", str(run_id_2), "--db", str(db_path)]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["baseline_id"] == run_id
    assert cmp_out["candidate_id"] == run_id_2
    assert len(cmp_out["models"]) >= 1

    assert cli.main(["compare", "--baseline", str(run_id), "--candidate", "999999", "--db", str(db_path)]) == 1
    capsys.readouterr()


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
        try:
            proc.wait(timeout=5)
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


def test_security_headers_vulkan_telemetry_and_arabic_token_estimate(tmp_path: Path, monkeypatch):
    from localai_bench.clients import estimate_tokens

    monkeypatch.setenv("OLLAMA_IGPU_ENABLE", "1")
    app = create_app(db_path=tmp_path / "sec.sqlite")
    client = TestClient(app)

    sys_res = client.get("/api/system")
    assert sys_res.status_code == 200
    assert sys_res.headers.get("X-Content-Type-Options") == "nosniff"
    assert sys_res.headers.get("X-Frame-Options") == "DENY"
    assert sys_res.headers.get("Referrer-Policy") == "no-referrer"
    assert sys_res.headers.get("Cross-Origin-Opener-Policy") == "same-origin"
    assert "frame-ancestors 'none'" in sys_res.headers.get("Content-Security-Policy", "")
    assert sys_res.headers.get("Cache-Control") == "no-store"

    payload = sys_res.json()
    assert "vulkan_runtime_present" in payload
    assert payload["ollama_igpu_enable"] is True

    ar_text = "مرحبا بالعالم اختبار الأداء للنموذج المحلي"
    assert estimate_tokens(ar_text) > estimate_tokens("a" * len(ar_text))


def test_csv_bom_and_spaced_formula_neutralization(tmp_path: Path, mock_ollama_url):
    from localai_bench.exporter import export_csv

    app = create_app(db_path=tmp_path / "bom.sqlite")
    client = TestClient(app)
    res = client.post(
        "/api/benchmark",
        json={
            "title": "Formula Run",
            "targets": [{"provider": "ollama", "base_url": mock_ollama_url, "model": "llama3.2:latest"}],
            "prompts": [{"id": "p1", "label": "  =CMD()", "text": "hi"}],
        },
    )
    assert res.status_code == 200
    run_id = res.json()["id"]

    bom_res = client.get(f"/api/runs/{run_id}/export?format=csv&bom=true")
    assert bom_res.status_code == 200
    assert bom_res.content.startswith(b"\xef\xbb\xbf")
    assert "'  =CMD()" in bom_res.text

    multiline = export_csv({"id": 1, "results": [{"provider": "ollama", "model": "m", "prompt_label": "a\r\nb", "status": "ok"}]})
    assert "a\nb" in multiline and "a\r\nb" not in multiline


def test_ui_polish_and_benchmark_guard_http_503(tmp_path: Path, mock_ollama_url, monkeypatch):
    app = create_app(db_path=tmp_path / "guard.sqlite")
    client = TestClient(app)

    home_html = client.get("/").text
    assert 'aria-live="polite"' in home_html
    assert 'id="sys-ram-pill"' in home_html

    css_text = client.get("/static/styles.css").text
    assert "prefers-reduced-motion: reduce" in css_text
    assert "font-variant-numeric: tabular-nums" in css_text
    assert "text-wrap: balance" in css_text
    assert ":focus-visible" in css_text

    health = client.get("/api/health").json()
    assert health["limits"]["max_concurrent_benchmarks"] >= 1
    assert health["limits"]["max_ram_pct"] >= health["limits"]["warn_ram_pct"]

    assert "headroom_level" in client.get("/api/system").json()

    monkeypatch.setattr(
        "localai_bench.benchmark.check_memory_headroom",
        lambda **kwargs: {
            "ok": False,
            "level": "critical",
            "ram_percent": 97.5,
            "ram_available_gb": 0.4,
            "warn_ram_pct": 85.0,
            "threshold_pct": 92.0,
        },
    )
    blocked = client.post(
        "/api/benchmark",
        json={
            "title": "Blocked by RAM guard",
            "targets": [{"provider": "ollama", "base_url": mock_ollama_url, "model": "llama3.2:latest"}],
            "prompts": [{"id": "p1", "label": "P", "text": "hi"}],
        },
    )
    assert blocked.status_code == 503
    assert "safety threshold" in blocked.json()["detail"]


def test_ollama_vram_ps_telemetry_unload_endpoint_and_metadata_ssrf(tmp_path: Path, mock_ollama_url):
    app = create_app(db_path=tmp_path / "vram.sqlite")
    client = TestClient(app)

    # Probe returns live running_models + vram_allocated_mb from /api/ps
    probe = client.post(
        "/api/probe",
        json={"endpoints": [{"name": "Mock Ollama", "provider": "ollama", "base_url": mock_ollama_url}]},
    )
    assert probe.status_code == 200
    ep = probe.json()["endpoints"][0]
    assert ep["online"] is True
    assert ep["vram_allocated_mb"] == 2048.0
    assert ep["running_models"][0]["name"] == "llama3.2:latest"
    assert ep["running_models"][0]["gpu_offload_pct"] == 100.0

    # Active VRAM unload via /api/unload
    unload_ok = client.post(
        "/api/unload",
        json={"base_url": mock_ollama_url, "model": "llama3.2:latest"},
    )
    assert unload_ok.status_code == 200
    assert unload_ok.json()["unloaded"] is True
    assert unload_ok.json()["model"] == "llama3.2:latest"

    # Cloud metadata SSRF rejected cleanly at endpoint creation, probe, and unload
    ssrf_ep = client.post(
        "/api/endpoints",
        json={"name": "Metadata", "provider": "ollama", "base_url": "http://169.254.169.254"},
    )
    assert ssrf_ep.status_code == 400
    ssrf_unload = client.post(
        "/api/unload",
        json={"base_url": "http://metadata.google.internal", "model": "llama3.2:latest"},
    )
    assert ssrf_unload.status_code == 400


def test_security_headers_no_redirect_ssrf_leak_and_md_injection_guard(tmp_path: Path):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    from localai_bench.clients import probe_endpoint
    from localai_bench.exporter import export_markdown

    app = create_app(db_path=tmp_path / "sec.sqlite")
    client = TestClient(app)
    root_resp = client.get("/")
    assert root_resp.headers["cross-origin-resource-policy"] == "same-origin"
    assert root_resp.headers["x-permitted-cross-domain-policies"] == "none"

    bad_crlf = probe_endpoint("Bad", "ollama", "http://127.0.0.1:11434", api_key="abc\r\nX-Evil: 1")
    assert bad_crlf["online"] is False
    assert "control characters" in bad_crlf["error"]

    seen_auth: list[str] = []

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_auth.append(self.headers.get("Authorization", ""))
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

        def log_message(self, format: str, *args) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    t = threading.Thread(target=srv.handle_request, daemon=True)
    t.start()
    try:
        res = probe_endpoint(
            "RedirectTrap",
            "ollama",
            f"http://127.0.0.1:{srv.server_address[1]}",
            api_key="sk-secret-redirect-check",
            timeout=2.0,
        )
        assert res["online"] is False
        assert "302" in str(res.get("error") or "")
        assert "sk-secret-redirect-check" not in str(res.get("error") or "")
        assert seen_auth == ["Bearer sk-secret-redirect-check"]
    finally:
        t.join(timeout=2.0)
        srv.server_close()

    md = export_markdown({
        "title": "Run\n# InjectedTitle",
        "results": [
            {
                "provider": "ollama",
                "model": "llama\n## EvilHeader",
                "prompt_label": "Prompt\n## Split",
                "status": "ok",
                "output_text": "clean",
            }
        ],
    })
    assert "\n# InjectedTitle" not in md
    assert "\n## EvilHeader" not in md
    assert "\n## Split" not in md


def test_path_id_bounds_endpoint_redaction_backtick_md_and_nbsp_csv_guards(tmp_path: Path):
    from localai_bench.exporter import export_csv, export_markdown

    app = create_app(db_path=tmp_path / "cycle228.sqlite")
    client = TestClient(app)

    # Positive ID path validation on endpoints and runs
    assert client.delete("/api/endpoints/0").status_code == 422
    assert client.get("/api/runs/0").status_code == 422
    assert client.delete("/api/runs/-1").status_code == 422
    assert client.get("/api/runs/0/export?format=json").status_code == 422

    # Endpoint payloads sanitize public IPs cleanly while preserving local hosts
    added = client.post(
        "/api/endpoints",
        json={"name": "PublicProbe", "provider": "ollama", "base_url": "http://203.0.113.20:11434"},
    )
    assert added.status_code == 200
    assert "203.0.113.20" not in added.text
    assert "[REDACTED-IP]" in added.text

    listed = client.get("/api/endpoints")
    assert listed.status_code == 200
    assert "203.0.113.20" not in listed.text

    # Markdown inline-code cells strip backticks and CSV neutralizes NBSP/vertical-tab formulas
    md = export_markdown(
        {
            "title": "Check `code`",
            "results": [
                {
                    "provider": "ollama",
                    "model": "qwen`evil",
                    "endpoint_url": "http://127.0.0.1:11434",
                    "prompt_label": "P",
                    "status": "error",
                    "error": "failed on `bad`",
                }
            ],
        }
    )
    assert "`qwen`evil`" not in md
    assert "`failed on `bad``" not in md
    assert "'evil" in md and "'bad'" in md

    csv_out = export_csv(
        {
            "id": 9,
            "results": [
                {"provider": "ollama", "model": "\u00a0=1+1", "status": "ok"},
                {"provider": "ollama", "model": "\x0b=CMD()", "status": "ok"},
            ],
        }
    )
    assert "'\u00a0=1+1" in csv_out
    assert "'\x0b=CMD()" in csv_out


def test_bom_arabic_prompt_file_cli_validation_list_runs_redaction_and_nonfinite_json(tmp_path: Path, mock_ollama_url):
    bom_prompt = tmp_path / "arabic_prompt.txt"
    bom_prompt.write_bytes(b"\xef\xbb\xbf" + "اشرح فائدة الذكاء الاصطناعي المحلي باختصار".encode("utf-8"))
    db_file = tmp_path / "cli_cycle252.sqlite"
    out_json = tmp_path / "cli_report.json"

    assert cli.main(["bench", "--model", "qwen2.5:7b", "--prompt", "hi", "--timeout", "nan"]) == 2
    assert cli.main(["bench", "--model", "qwen2.5:7b", "--prompt", "hi", "--temperature", "inf"]) == 2
    assert cli.main(["bench", "--model", "   ", "--prompt", "hi"]) == 2

    rc = cli.main([
        "bench",
        "--provider",
        "ollama",
        "--url",
        mock_ollama_url,
        "--model",
        "llama3.2:latest",
        "--prompt-file",
        str(bom_prompt),
        "--db",
        str(db_file),
        "--export-json",
        str(out_json),
    ])
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    prompt_text = report["results"][0]["prompt_text"]
    assert not prompt_text.startswith("\ufeff")
    assert "اشرح فائدة الذكاء الاصطناعي" in prompt_text

    from localai_bench.exporter import export_json
    nan_safe = json.loads(export_json({"title": "nan check", "results": [{"provider": "ollama", "model": "m", "total_ms": float("nan"), "status": "ok"}]}))
    assert nan_safe["results"][0]["total_ms"] is None

    app = create_app(db_path=db_file)
    client = TestClient(app)
    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    assert runs_resp.json()["runs"][0]["id"] == report["id"]


def test_cycle325_query_at_redacted_url_idempotency_symlink_atomic_io_openai_metrics_and_cli_guards(
    tmp_path: Path, monkeypatch
):
    import os
    from types import SimpleNamespace
    import pytest
    from localai_bench import benchmark, clients, exporter, redact, server, storage

    # 1. URL query-@ preservation + userinfo redaction + [REDACTED-IP] sanitize_url idempotency
    q_url = "https://example.com?email=ops@corp.org&token=tok_secret_99"
    scrubbed_q = redact.redact_text(q_url)
    assert "email=ops@corp.org" in scrubbed_q
    assert "tok_secret_99" not in scrubbed_q
    assert "https://[REDACTED-USER]:[REDACTED-SECRET]@example.com" == redact.redact_text(
        "https://admin:s3cr3t@example.com"
    )
    redacted_ep = redact.sanitize_url("http://user:pw@203.0.113.20:11434/api?k=v")
    assert redacted_ep == "http://[REDACTED-IP]:11434/api"
    assert redact.sanitize_url(f"{redacted_ep}?token=abc") == redacted_ep
    with pytest.raises(ValueError, match="must be a string"):
        redact.validate_endpoint_url(123)  # type: ignore[arg-type]

    # 2. clients & benchmark numeric/control-char hardening
    with pytest.raises(ValueError, match="control characters"):
        clients.unload_ollama_model("http://127.0.0.1:11434", "llama\r\n3")
    assert clients._extract_openai_metrics(
        {"usage": {"completion_tokens": True}, "timings": {"predicted_n": True, "predicted_per_second": float("nan")}},
        None,
        None,
    ) == (None, None)

    mat = benchmark.build_comparison_matrix(
        [
            {
                "provider": "ollama",
                "endpoint_url": "http://127.0.0.1:11434",
                "model": "m",
                "prompt_id": "p1",
                "status": "ok",
                "chars_per_sec": float("nan"),
                "total_ms": 10.0,
            }
        ]
    )
    assert mat["model_summary"][0]["avg_chars_per_sec"] == 0.0
    for kw in ({"max_tokens": True}, {"timeout": True}, {"max_ram_pct": True}):
        with pytest.raises(ValueError):
            benchmark.run_benchmark(
                targets=[{"provider": "ollama", "base_url": "http://127.0.0.1:11434", "model": "m"}],
                prompts=[{"id": "p1", "label": "P", "text": "hi"}],
                **kw,  # type: ignore[arg-type]
            )

    # 3. BenchmarkStore, exporter atomic I/O, server guards, and CLI exit code 2
    db_file = tmp_path / "c325.sqlite"
    store = storage.BenchmarkStore(db_path=db_file, seed_defaults=False)
    rid = store.save_run(
        "c325",
        {},
        {},
        [
            {
                "provider": "ollama",
                "endpoint_url": "http://127.0.0.1:11434",
                "model": "m",
                "prompt_id": "p1",
                "prompt_label": "P",
                "prompt_text": "hi",
                "output_text": "ok",
                "ttft_ms": float("nan"),
                "total_ms": None,
                "tokens_out": True,
                "tokens_per_sec": float("inf"),
                "chars_per_sec": None,
                "status": "ok",
            }
        ],
    )
    fetched = store.get_run(rid)
    assert fetched is not None and fetched["results"][0]["ttft_ms"] is None
    assert store.get_run(True) is None  # type: ignore[arg-type]
    assert store.delete_run(0) is False
    assert store.delete_endpoint(False) is False  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="limit"):
        store.list_runs(limit=True)  # type: ignore[arg-type]

    out_md = tmp_path / "atomic_out" / "rep.md"
    written = exporter.write_export(fetched, out_md, fmt="markdown")
    assert written.is_file() and not list(out_md.parent.glob(".lb_*.tmp"))

    with pytest.raises(ValueError, match="control characters"):
        storage.BenchmarkStore(db_path="bad\x00.sqlite")
    with pytest.raises(ValueError, match="control characters"):
        exporter.write_export(fetched, "bad\x01.md", fmt="md")

    real_islink = os.path.islink
    sym_db = tmp_path / "sym.sqlite"
    sym_out = tmp_path / "sym.md"
    monkeypatch.setattr("os.path.islink", lambda p: Path(p) in (sym_db, sym_out) or real_islink(p))
    with pytest.raises(ValueError, match="symlink/reparse"):
        storage.BenchmarkStore(db_path=sym_db)
    with pytest.raises(ValueError, match="symlink/reparse"):
        exporter.write_export(fetched, sym_out, fmt="md")
    assert cli.main(["history", "--db", str(sym_db)]) == 2
    monkeypatch.undo()

    real_lstat = os.lstat
    rep_db = tmp_path / "rep.sqlite"
    monkeypatch.setattr(
        "os.lstat",
        lambda p: SimpleNamespace(st_mode=0, st_file_attributes=0x400, st_reparse_tag=0xA0000003)
        if Path(p) == rep_db
        else real_lstat(p),
    )
    with pytest.raises(ValueError, match="symlink/reparse"):
        storage.BenchmarkStore(db_path=rep_db)
    monkeypatch.undo()

    with pytest.raises(ValueError, match="port"):
        server._ensure_port_available("127.0.0.1", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="host"):
        server._ensure_port_available("127.0.0.1\n", 8080)

    app = create_app(db_path=db_file)
    client = TestClient(app)
    monkeypatch.setattr(server, "is_symlink_or_reparse", lambda p: Path(p).name == "index.html")
    assert client.get("/").status_code == 500
    monkeypatch.undo()

    big_prompt = tmp_path / "big.txt"
    big_prompt.write_text("hi", encoding="utf-8")
    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, _orig=Path.stat: SimpleNamespace(st_mode=0o100644, st_size=3 * 1024 * 1024)
        if self == big_prompt
        else _orig(self),
    )
    assert cli.main(["bench", "--model", "m", "--prompt-file", str(big_prompt)]) == 2
    monkeypatch.undo()

    assert cli.main(["history", "--limit", "0"]) == 2
    assert cli.main(["export", "--run-id", "0"]) == 2
    assert cli.main(["compare", "--baseline", "0", "--candidate", "1"]) == 2
    assert cli.main(["serve", "--port", "99999", "--db", str(db_file)]) == 2


def test_cycle_515_windows_port_collision_ipv6_normalize_and_bom_csv_cli(tmp_path: Path, monkeypatch) -> None:
    import socket
    import pytest
    import localai_bench.server as srv_mod
    from localai_bench.storage import BenchmarkStore

    # 1. Bound socket must be detected as unavailable even on Windows (SO_EXCLUSIVEADDRUSE)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    used_port = listener.getsockname()[1]
    try:
        with pytest.raises(RuntimeError, match="Cannot bind"):
            srv_mod._ensure_port_available("127.0.0.1", used_port)
    finally:
        listener.close()

    # 2. run_server strips brackets from [::1] before uvicorn.run
    captured: dict[str, object] = {}
    with monkeypatch.context() as mp:
        mp.setattr(srv_mod, "_ensure_port_available", lambda _h, _p: None)
        mp.setattr(srv_mod.uvicorn, "run", lambda _app, **kw: captured.update(kw))
        srv_mod.run_server(host="[::1]", port=8765, db_path=tmp_path / "v6.sqlite")
    assert captured["host"] == "::1"
    assert captured["port"] == 8765

    # 3. CLI export --format csv --bom writes UTF-8 BOM + redacted Arabic CSV
    db_path = tmp_path / "bom.sqlite"
    store = BenchmarkStore(db_path=db_path, seed_defaults=False)
    rid = store.save_run(
        "Arabic BOM Benchmark",
        {"os": "Windows"},
        {},
        [
            {
                "provider": "ollama",
                "endpoint_url": "http://127.0.0.1:11434",
                "model": "qwen2.5:7b",
                "prompt_id": "p1",
                "prompt_label": "اختبار عربي",
                "prompt_text": "تلخيص من 203.0.113.5",
                "output_text": "تم الاختبار بنجاح",
                "ttft_ms": 15.0,
                "total_ms": 50.0,
                "tokens_out": 8,
                "tokens_per_sec": 160.0,
                "chars_per_sec": 320.0,
                "token_source": "reported",
                "status": "ok",
                "error": None,
            }
        ],
    )
    csv_out = tmp_path / "arabic_bom.csv"
    rc = cli.main(["export", "--run-id", str(rid), "--format", "csv", "--bom", "--output", str(csv_out), "--db", str(db_path)])
    assert rc == 0
    raw_bytes = csv_out.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8-sig")
    assert "اختبار عربي" in text
    assert "203.0.113.5" not in text



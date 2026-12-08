"""Real headless Chromium Playwright E2E tests against a live localhost uvicorn server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import List, Tuple

import httpx
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync.sync_playwright

from tests.conftest import _MockOllamaHandler, _MockOpenAIHandler, find_free_port


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _start_recording_mocks() -> Tuple[str, str, List[dict], List[dict], List[ThreadingHTTPServer]]:
    ollama_requests: List[dict] = []
    openai_requests: List[dict] = []

    class RecordingOllamaHandler(_MockOllamaHandler):
        def do_POST(self) -> None:
            if self.path == "/api/generate":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                ollama_requests.append(json.loads(raw.decode("utf-8")))
                # Replay unread bytes via a simple override? No—handle directly using a tiny buffer:
                import io

                self.rfile = io.BytesIO(raw)
                self.headers.replace_header("Content-Length", str(len(raw)))
            super().do_POST()

    class RecordingOpenAIHandler(_MockOpenAIHandler):
        def do_POST(self) -> None:
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                openai_requests.append(json.loads(raw.decode("utf-8")))
                import io

                self.rfile = io.BytesIO(raw)
                self.headers.replace_header("Content-Length", str(len(raw)))
            super().do_POST()

    ol_srv = ThreadingHTTPServer(("127.0.0.1", 0), RecordingOllamaHandler)
    oa_srv = ThreadingHTTPServer(("127.0.0.1", 0), RecordingOpenAIHandler)
    threading.Thread(target=ol_srv.serve_forever, daemon=True).start()
    threading.Thread(target=oa_srv.serve_forever, daemon=True).start()
    return (
        f"http://127.0.0.1:{ol_srv.server_address[1]}",
        f"http://127.0.0.1:{oa_srv.server_address[1]}",
        ollama_requests,
        openai_requests,
        [ol_srv, oa_srv],
    )


def _wait_for_server(base_url: str, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Live uvicorn exited early ({proc.returncode}): {stderr}")
        try:
            resp = httpx.get(f"{base_url}/api/health", timeout=0.5)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"Live uvicorn server at {base_url} failed to become healthy")


def test_ui_end_to_end_headless_chromium(tmp_path: Path) -> None:
    mock_ollama_url, openai_url, ollama_reqs, openai_reqs, mock_servers = _start_recording_mocks()
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    db_path = tmp_path / "ui_e2e.sqlite"

    env = os.environ.copy()
    env["LOCALAI_OLLAMA_URL"] = f"http://127.0.0.1:{find_free_port()}"
    env["LOCALAI_OPENAI_URL"] = f"http://127.0.0.1:{find_free_port()}"
    env["PYTHONUNBUFFERED"] = "1"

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
            str(db_path),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    console_errors: List[str] = []
    page_errors: List[str] = []

    try:
        _wait_for_server(base_url, proc)

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            context = browser.new_context(
                accept_downloads=True,
                viewport={"width": 1280, "height": 800},
            )
            page = context.new_page()
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            try:
                page.goto(base_url, wait_until="domcontentloaded")

                # Wait for initial telemetry and endpoint probe to settle
                page.wait_for_function(
                    "() => document.getElementById('sys-os').textContent !== '--'"
                )
                page.locator("#endpoints-list .endpoint-card").first.wait_for(
                    state="visible", timeout=15000
                )
                page.wait_for_function(
                    "() => !document.getElementById('btn-probe-all').disabled"
                )

                # Verify Obsidian & Gold dark palette applied
                bg_color = page.evaluate(
                    "() => getComputedStyle(document.body).backgroundColor"
                )
                assert bg_color == "rgb(15, 23, 42)"

                # Clean out offline seeded endpoints via UI Del buttons
                while page.locator("#endpoints-list .endpoint-card").count() > 0:
                    prev_count = page.locator("#endpoints-list .endpoint-card").count()
                    page.locator("#endpoints-list .endpoint-card button", has_text="Del").first.click()
                    page.wait_for_function(
                        "(expected) => document.querySelectorAll('#endpoints-list .endpoint-card').length === expected",
                        arg=prev_count - 1,
                        timeout=15000,
                    )

                # Client-side validation message when clicking Run Benchmark with 0 targets
                page.click("#btn-run-bench")
                assert "Select at least one model target" in page.locator("#bench-status").inner_text()

                # 1. Add Ollama & OpenAI mock endpoints via UI form
                page.fill("#ep-name", "Mock Ollama Live")
                page.select_option("#ep-provider", "ollama")
                page.fill("#ep-url", mock_ollama_url)
                page.click('#add-endpoint-form button[type="submit"]')

                ollama_card = page.locator(
                    "#endpoints-list .endpoint-card", has_text="Mock Ollama Live (ollama)"
                )
                ollama_card.wait_for(state="visible", timeout=10000)
                assert "ONLINE" in ollama_card.locator(".status-online").inner_text()

                page.fill("#ep-name", "Mock OpenAI Live")
                page.select_option("#ep-provider", "openai")
                page.fill("#ep-url", openai_url)
                page.click('#add-endpoint-form button[type="submit"]')

                openai_card = page.locator(
                    "#endpoints-list .endpoint-card", has_text="Mock OpenAI Live (openai)"
                )
                openai_card.wait_for(state="visible", timeout=10000)
                assert "ONLINE" in openai_card.locator(".status-online").inner_text()

                # 2. Trigger Probe via UI button
                page.click("#btn-probe-all")
                page.wait_for_function(
                    "() => !document.getElementById('btn-probe-all').disabled && document.getElementById('btn-probe-all').textContent === 'Probe Endpoints'"
                )
                assert ollama_card.locator(".status-online").is_visible()
                assert openai_card.locator(".status-online").is_visible()

                # 3. Select models via chips + Manual Target Override (with trailing slash)
                ollama_card.locator(".model-chip", has_text="llama3.2:latest").click()
                openai_card.locator(".model-chip", has_text="llamacpp-qwen-7b").click()
                page.select_option("#manual-provider", "ollama")
                page.fill("#manual-url", f"{mock_ollama_url}/")
                page.fill("#manual-model", "broken-model")
                page.click("#btn-add-manual")
                assert page.locator("#selected-count").inner_text() == "3 targets selected"

                # Exercise + Add Prompt and Remove prompt controls
                page.click("#btn-add-prompt")
                prompt_items = page.locator("#prompts-container .prompt-item")
                assert prompt_items.count() == 3
                prompt_items.nth(2).locator("button", has_text="Remove").click()
                prompt_items.nth(1).locator("button", has_text="Remove").click()
                assert prompt_items.count() == 1

                prompt_items.nth(0).locator("input").fill("Deterministic E2E Prompt")
                prompt_items.nth(0).locator("textarea").fill(
                    "Explain deterministic testing in one short sentence."
                )

                long_title = "Playwright_E2E_Showdown_Long_Unbroken_Title_Check_0123456789"
                page.fill("#run-title", long_title)
                page.fill("#run-temp", "0")
                page.fill("#run-max-tokens", "128")

                # 4. Run live Benchmark via UI button
                page.click("#btn-run-bench")
                page.wait_for_function(
                    "() => document.getElementById('bench-status').textContent.includes('Completed run #') && !document.getElementById('btn-run-bench').disabled",
                    timeout=15000,
                )

                # Verify temperature=0 reached downstream mock Ollama & OpenAI HTTP servers
                assert len(ollama_reqs) >= 1
                assert all(r["options"]["temperature"] == 0 for r in ollama_reqs)
                assert len(openai_reqs) >= 1
                assert all(r["temperature"] == 0 for r in openai_reqs)

                # 5. Verify summary table, matrix, winner highlight & error cell render cleanly
                summary_rows = page.locator(".summary-table tbody tr")
                assert summary_rows.count() == 3

                matrix_block = page.locator(".matrix-prompt-block")
                assert matrix_block.count() == 1
                assert "Fastest: llama3.2:latest" in matrix_block.locator(".badge-gold").inner_text()

                winner_cells = matrix_block.locator(".matrix-cell.winner")
                assert winner_cells.count() == 1
                assert "llama3.2:latest (ollama)" in winner_cells.first.inner_text()
                assert "120 tok/s" in winner_cells.first.inner_text()
                assert "Mock response" in winner_cells.first.locator(".output-pre").inner_text()

                all_cells = matrix_block.locator(".matrix-cell")
                assert all_cells.count() == 3
                openai_cell = matrix_block.locator(".matrix-cell", has_text="llamacpp-qwen-7b (openai)")
                assert "95.25 tok/s" in openai_cell.inner_text()
                assert "SSE stream output OK." in openai_cell.locator(".output-pre").inner_text()

                broken_cell = matrix_block.locator(".matrix-cell", has_text="broken-model (ollama)")
                assert "ERROR" in broken_cell.locator(".status-offline").inner_text()

                # Assert 0 horizontal overflow on desktop & narrow mobile with full UI rendered
                assert page.evaluate(
                    "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"
                ), "Horizontal overflow detected at 1280x800"

                page.set_viewport_size({"width": 375, "height": 812})
                assert page.evaluate(
                    "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"
                ), "Horizontal overflow detected at 375x812 with full endpoints/matrix/history"
                page.set_viewport_size({"width": 1280, "height": 800})

                # 6. Run a second minimal run, then reload first run from #history-list
                page.fill("#run-title", "Second Quick Run")
                page.click("#btn-run-bench")
                page.wait_for_function(
                    "() => document.getElementById('bench-status').textContent.includes('Completed run #2')",
                    timeout=15000,
                )
                assert page.locator("#history-list .history-item").count() == 2

                # Reload run #1 by clicking its history row
                first_history_row = page.locator("#history-list .history-item", has_text=long_title)
                first_history_row.locator(".history-info").click()
                page.wait_for_function(
                    "() => document.getElementById('bench-status').textContent.includes('Loaded run #1')"
                )
                assert "Fastest: llama3.2:latest" in page.locator(".matrix-prompt-block .badge-gold").inner_text()

                # 7. Test Markdown, JSON & CSV (with UTF-8 BOM) downloads via UI buttons on reloaded run
                assert not page.locator("#btn-export-md").is_disabled()
                assert not page.locator("#btn-export-json").is_disabled()
                assert not page.locator("#btn-export-csv").is_disabled()

                with page.expect_download() as md_dl_info:
                    page.click("#btn-export-md")
                md_dl = md_dl_info.value
                assert md_dl.suggested_filename.endswith(".md")
                md_file = tmp_path / md_dl.suggested_filename
                md_dl.save_as(str(md_file))
                md_text = md_file.read_text(encoding="utf-8")
                assert f"# {long_title}" in md_text
                assert "Side-by-Side Prompt Comparison" in md_text
                assert "llama3.2:latest" in md_text
                assert "llamacpp-qwen-7b" in md_text

                with page.expect_download() as json_dl_info:
                    page.click("#btn-export-json")
                json_dl = json_dl_info.value
                assert json_dl.suggested_filename.endswith(".json")
                json_file = tmp_path / json_dl.suggested_filename
                json_dl.save_as(str(json_file))
                exported = json.loads(json_file.read_text(encoding="utf-8"))
                assert exported["title"] == long_title
                assert exported["config"]["temperature"] == 0.0
                assert len(exported["results"]) == 3

                with page.expect_download() as csv_dl_info:
                    page.click("#btn-export-csv")
                csv_dl = csv_dl_info.value
                assert csv_dl.suggested_filename.endswith(".csv")
                csv_file = tmp_path / csv_dl.suggested_filename
                csv_dl.save_as(str(csv_file))
                csv_bytes = csv_file.read_bytes()
                assert csv_bytes.startswith(b"\xef\xbb\xbf")
                csv_text = csv_bytes.decode("utf-8-sig")
                assert "llama3.2:latest" in csv_text

                # Verify live loopback Host-header DNS rebinding rejection (403)
                evil_resp = httpx.get(f"{base_url}/api/health", headers={"Host": "evil.example:8765"}, timeout=2.0)
                assert evil_resp.status_code == 403

                # Delete run #2 from history, then delete active run #1
                second_history_row = page.locator("#history-list .history-item", has_text="Second Quick Run")
                second_history_row.locator("button", has_text="Del").click()
                page.wait_for_function(
                    "() => document.querySelectorAll('#history-list .history-item').length === 1"
                )
                first_history_row.locator("button", has_text="Del").click()
                page.wait_for_function(
                    "() => document.querySelectorAll('#history-list .history-item').length === 0"
                )
                assert page.locator("#btn-export-md").is_disabled()
                assert page.locator("#btn-export-json").is_disabled()
                assert page.locator("#btn-export-csv").is_disabled()

                # 8. Delete an endpoint via UI and verify manual + chip targets for that endpoint are pruned
                ollama_card.locator("button", has_text="Del").click()
                ollama_card.wait_for(state="detached", timeout=10000)
                assert openai_card.is_visible()
                assert page.locator("#selected-count").inner_text() == "1 target selected"

                assert console_errors == [], f"Console errors observed: {console_errors}"
                assert page_errors == [], f"Page errors observed: {page_errors}"
            finally:
                context.close()
                browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stderr:
            proc.stderr.close()
        for srv in mock_servers:
            srv.shutdown()
            srv.server_close()

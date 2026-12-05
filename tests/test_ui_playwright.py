"""Real headless Chromium Playwright E2E tests against a live localhost uvicorn server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync.sync_playwright

from tests.conftest import find_free_port


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _wait_for_server(base_url: str, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout = proc.stdout.read() if proc.stdout else ""
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(
                f"Live uvicorn exited early ({proc.returncode}): {stdout}\n{stderr}"
            )
        try:
            resp = httpx.get(f"{base_url}/api/health", timeout=0.5)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"Live uvicorn server at {base_url} failed to become healthy")


def test_ui_end_to_end_headless_chromium(
    tmp_path: Path,
    mock_ollama_url: str,
    mock_openai_url,
) -> None:
    openai_url, _ = mock_openai_url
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    console_errors = []
    page_errors = []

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

                # 3. Select models & customize prompt, set temperature = 0
                ollama_card.locator(".model-chip", has_text="llama3.2:latest").click()
                openai_card.locator(".model-chip", has_text="llamacpp-qwen-7b").click()
                assert page.locator("#selected-count").inner_text() == "2 targets selected"

                # Remove the second default prompt so the test exercises prompt editing cleanly
                prompt_items = page.locator("#prompts-container .prompt-item")
                assert prompt_items.count() == 2
                prompt_items.nth(1).locator("button", has_text="Remove").click()
                assert prompt_items.count() == 1

                prompt_items.nth(0).locator("input").fill("Deterministic E2E Prompt")
                prompt_items.nth(0).locator("textarea").fill(
                    "Explain deterministic testing in one short sentence."
                )

                page.fill("#run-title", "Playwright E2E Showdown")
                page.fill("#run-temp", "0")
                page.fill("#run-max-tokens", "128")

                # 4. Run live Benchmark via UI button
                page.click("#btn-run-bench")
                page.wait_for_function(
                    "() => document.getElementById('bench-status').textContent.includes('Completed run #') && !document.getElementById('btn-run-bench').disabled",
                    timeout=15000,
                )

                # 5. Verify summary table, matrix & winner highlight render cleanly
                summary_rows = page.locator(".summary-table tbody tr")
                assert summary_rows.count() == 2

                matrix_block = page.locator(".matrix-prompt-block")
                assert matrix_block.count() == 1
                assert "Fastest: llama3.2:latest" in matrix_block.locator(".badge-gold").inner_text()

                winner_cells = matrix_block.locator(".matrix-cell.winner")
                assert winner_cells.count() == 1
                assert "llama3.2:latest (ollama)" in winner_cells.first.inner_text()
                assert "120 tok/s" in winner_cells.first.inner_text()
                assert "Mock response" in winner_cells.first.locator(".output-pre").inner_text()

                all_cells = matrix_block.locator(".matrix-cell")
                assert all_cells.count() == 2
                non_winner = matrix_block.locator(".matrix-cell:not(.winner)")
                assert non_winner.count() == 1
                assert "llamacpp-qwen-7b (openai)" in non_winner.first.inner_text()
                assert "95.25 tok/s" in non_winner.first.inner_text()
                assert "SSE stream output OK." in non_winner.first.locator(".output-pre").inner_text()

                # Verify history row persisted and reloads cleanly
                history_item = page.locator("#history-list .history-item").first
                assert "Playwright E2E Showdown" in history_item.inner_text()

                # 6. Test Markdown & JSON downloads via UI buttons
                assert not page.locator("#btn-export-md").is_disabled()
                assert not page.locator("#btn-export-json").is_disabled()

                with page.expect_download() as md_dl_info:
                    page.click("#btn-export-md")
                md_dl = md_dl_info.value
                assert md_dl.suggested_filename.endswith(".md")
                md_file = tmp_path / md_dl.suggested_filename
                md_dl.save_as(str(md_file))
                md_text = md_file.read_text(encoding="utf-8")
                assert "# Playwright E2E Showdown" in md_text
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
                assert exported["title"] == "Playwright E2E Showdown"
                assert exported["config"]["temperature"] == 0.0
                assert len(exported["results"]) == 2

                # 7. Delete an endpoint via UI and verify remaining endpoint & target count
                openai_card.locator("button", has_text="Del").click()
                openai_card.wait_for(state="detached", timeout=10000)
                assert ollama_card.is_visible()
                assert page.locator("#selected-count").inner_text() == "1 target selected"

                # 8. Assert 0 horizontal overflow on desktop & narrow mobile viewports
                desktop_no_overflow = page.evaluate(
                    "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"
                )
                assert desktop_no_overflow, "Horizontal overflow detected at 1280x800"

                page.set_viewport_size({"width": 375, "height": 812})
                mobile_no_overflow = page.evaluate(
                    "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"
                )
                assert mobile_no_overflow, "Horizontal overflow detected at 375x812"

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

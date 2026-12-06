# LocalAI Bench Studio

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab)](https://www.python.org/)
[![FastAPI HUD](https://img.shields.io/badge/UI-FastAPI_Obsidian-0ea5e9)](templates/index.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A dark Obsidian & Gold (`#0f172a` / `#1e293b` / `#d4af37`, `#e2e8f0` text) **Local AI Model Benchmark & Prompt Studio** for probing, benchmarking, and comparing local **Ollama** and **llama.cpp / OpenAI-compatible** inference servers.

## Features

- **Endpoint Discovery & Health Probe**: Probes Ollama (`/api/tags`) and OpenAI-compatible / llama.cpp (`/v1/models`) endpoints with configurable URLs and clean offline fallback.
- **Prompt Benchmark Runner**: Measures Time To First Token (TTFT), total wall-clock latency, reported or estimated tokens/sec, and character throughput across one or more models and prompts.
- **Side-by-Side Comparison Matrix**: Compares model outputs per prompt, highlights fastest throughput and lowest TTFT, and summarizes average metrics per model.
- **System Telemetry Snapshot**: Reports host CPU and RAM via `psutil` with safe fallback when `psutil` is unavailable.
- **SQLite Persistence**: Stores endpoints, benchmark runs, and prompt results in SQLite configured with `WAL` mode, `busy_timeout=5000`, and parameterized queries.
- **Secret & IP Redaction**: Scrubs API keys, Bearer tokens, URL userinfo (`user:pass@`), and public IP addresses (`[REDACTED-IP]`) in logs, database records, and exports while preserving loopback/private addresses (`127.0.0.1`).
- **Markdown & JSON Exporter**: Exports benchmark runs and comparison matrices to UTF-8 Markdown or JSON via the web HUD, API, or CLI.
- **Localhost-Only Web HUD**: FastAPI dashboard bound strictly to `127.0.0.1` by default, with decoupled `templates/` and `static/` assets.

## Installation

Requires Python 3.9+.

```bash
pip install -r requirements.txt
```

## Usage

### Web HUD (Default `127.0.0.1:8765`)

```bash
python -m localai_bench serve --host 127.0.0.1 --port 8765
```

Then open `http://127.0.0.1:8765` in your browser.

### CLI Commands

Probe default local Ollama (`127.0.0.1:11434`) and llama.cpp / OpenAI (`127.0.0.1:8080`) servers:

```bash
python -m localai_bench probe
```

Run a multi-model benchmark from the CLI and export reports:

```bash
python -m localai_bench bench \
  --provider ollama \
  --url http://127.0.0.1:11434 \
  --model llama3.2:latest \
  --model qwen2.5:7b \
  --prompt "Explain WAL mode in SQLite in 3 bullet points." \
  --export-md report.md \
  --export-json report.json
```

Inspect system telemetry, list saved runs, or export a saved run:

```bash
python -m localai_bench sysinfo
python -m localai_bench history
python -m localai_bench export --run-id 1 --format markdown --output run1.md
```

## Project Layout

```text
localai-bench-studio/
├── localai_bench/
│   ├── __init__.py
│   ├── __main__.py      # CLI entry point
│   ├── benchmark.py     # Benchmark runner & comparison matrix
│   ├── clients.py       # Ollama & OpenAI-compatible HTTP/streaming clients
│   ├── config.py        # Defaults, paths, and Obsidian & Gold palette
│   ├── exporter.py      # Redacted Markdown & JSON report exporters
│   ├── redact.py        # Secret, URL userinfo, and public IP scrubbing
│   ├── server.py        # FastAPI server (127.0.0.1 default)
│   ├── storage.py       # SQLite WAL persistence layer
│   └── system_info.py   # Host CPU/RAM snapshot with safe fallback
├── static/
│   ├── app.js
│   └── styles.css
├── templates/
│   └── index.html
├── tests/
│   └── ...
├── .github/workflows/ci.yml
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Running Tests

```bash
pytest -v
```

## Author & Bilingual Summary (نبذة عربية)

Maintained by **Abdelrahman Abouzed** — [GitHub `@abdelrahmanabuzed-onepice`](https://github.com/abdelrahmanabuzed-onepice) • [LocalAI Bench Studio Overview](https://abdelrahmanabuzed-onepice.github.io/#localai-bench-studio) • [Local AI Prompt Toolkit](https://github.com/abdelrahmanabuzed-onepice/local-ai-prompt-toolkit).

**بالعربية:** لوحة قياس سرعة وزمن الاستجابة لخوادم الذكاء الاصطناعي المحلية (**Ollama** و**llama.cpp**) مع دعم قياس النصوص العربية والـ Vulkan وحماية الذاكرة والتصدير الآمن.

## License

MIT — see [LICENSE](LICENSE).

"""Centralized configuration and constants for LocalAI Bench Studio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

APP_NAME = "LocalAI Bench Studio"
APP_VERSION = "0.1.0"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

DEFAULT_OLLAMA_URL = os.environ.get("LOCALAI_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_OPENAI_URL = os.environ.get("LOCALAI_OPENAI_URL", "http://127.0.0.1:8080")

DEFAULT_PROBE_TIMEOUT_SECONDS = 3.0
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
DEFAULT_BENCH_TIMEOUT_SECONDS = 60.0

MAX_CONCURRENT_BENCHMARKS = max(1, int(os.environ.get("LOCALAI_MAX_CONCURRENT_BENCHMARKS", "2")))
WARN_RAM_USAGE_PCT = float(os.environ.get("LOCALAI_WARN_RAM_PCT", "85.0"))
MAX_RAM_USAGE_PCT = float(os.environ.get("LOCALAI_MAX_RAM_PCT", "92.0"))
MAX_STREAM_OUTPUT_CHARS = max(
    1024, int(os.environ.get("LOCALAI_MAX_STREAM_OUTPUT_CHARS", "524288"))
)

SQLITE_BUSY_TIMEOUT_MS = 5000

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = Path(
    os.environ.get("LOCALAI_BENCH_DB", str(DEFAULT_DATA_DIR / "localai_bench.sqlite"))
)

PALETTE: Dict[str, str] = {
    "bg_primary": "#0f172a",
    "bg_surface": "#1e293b",
    "accent_gold": "#d4af37",
    "text_primary": "#e2e8f0",
}

DEFAULT_ENDPOINTS: List[Dict[str, str]] = [
    {
        "name": "Local Ollama",
        "provider": "ollama",
        "base_url": DEFAULT_OLLAMA_URL,
    },
    {
        "name": "Local llama.cpp / OpenAI",
        "provider": "openai",
        "base_url": DEFAULT_OPENAI_URL,
    },
]

DEFAULT_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "reasoning",
        "label": "Concise Reasoning",
        "text": "Explain in three bullet points why deterministic tests matter for local AI tooling.",
    },
    {
        "id": "coding",
        "label": "Python Function",
        "text": "Write a concise Python 3.9 function that computes moving average with edge-case handling.",
    },
]

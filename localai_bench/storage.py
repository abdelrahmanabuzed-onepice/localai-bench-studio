"""SQLite persistence layer with WAL mode, busy_timeout, and parameterized queries."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union
from urllib.parse import urlsplit

from .config import DEFAULT_DB_PATH, DEFAULT_ENDPOINTS, SQLITE_BUSY_TIMEOUT_MS
from .redact import (
    has_control_chars,
    has_symlink_or_reparse_ancestor,
    is_symlink_or_reparse,
    redact_text,
    sanitize_data,
    sanitize_url,
    validate_endpoint_url,
)


class BenchmarkStore:
    """Thread-safe SQLite store for endpoints, benchmark runs, and prompt results."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        seed_defaults: bool = True,
    ) -> None:
        if db_path is not None:
            raw_db = str(db_path)
            if not raw_db.strip() or has_control_chars(raw_db):
                raise ValueError("Invalid database path (empty or contains control characters)")
            candidate = Path(db_path)
        else:
            candidate = DEFAULT_DB_PATH
        if (
            is_symlink_or_reparse(candidate)
            or is_symlink_or_reparse(candidate.parent)
            or has_symlink_or_reparse_ancestor(candidate)
        ):
            raise ValueError(f"Unsafe symlink/reparse database path refused: {candidate}")
        self.db_path = candidate
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if (
            is_symlink_or_reparse(self.db_path)
            or is_symlink_or_reparse(self.db_path.parent)
            or has_symlink_or_reparse_ancestor(self.db_path)
        ):
            raise ValueError(f"Unsafe symlink/reparse database path refused: {self.db_path}")
        self._init_schema(seed_defaults=seed_defaults)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={int(SQLITE_BUSY_TIMEOUT_MS)};")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self, seed_defaults: bool = True) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS endpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    base_url TEXT NOT NULL UNIQUE,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    system_json TEXT NOT NULL,
                    config_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    endpoint_url TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_id TEXT NOT NULL,
                    prompt_label TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    output_text TEXT NOT NULL,
                    ttft_ms REAL,
                    total_ms REAL NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    tokens_per_sec REAL NOT NULL,
                    chars_per_sec REAL NOT NULL,
                    token_source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    FOREIGN KEY (run_id) REFERENCES benchmark_runs(id) ON DELETE CASCADE
                );
                """
            )
            if seed_defaults:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM endpoints;").fetchone()
                if row and row["cnt"] == 0:
                    now = datetime.now(timezone.utc).isoformat()
                    for ep in DEFAULT_ENDPOINTS:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO endpoints (name, provider, base_url, enabled, created_at)
                            VALUES (?, ?, ?, ?, ?);
                            """,
                            (
                                ep["name"],
                                ep["provider"],
                                sanitize_url(ep["base_url"]),
                                1,
                                now,
                            ),
                        )

    def get_pragmas(self) -> Dict[str, Any]:
        """Inspect active SQLite journal_mode and busy_timeout for diagnostics."""
        with self._connect() as conn:
            jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            bt = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
            return {"journal_mode": str(jm), "busy_timeout": int(bt)}

    def list_endpoints(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, provider, base_url, enabled, created_at FROM endpoints ORDER BY id ASC;"
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_endpoint(self, name: str, provider: str, base_url: str) -> Dict[str, Any]:
        clean_name = redact_text(name.strip()) or "Custom Endpoint"
        clean_provider = (provider or "ollama").strip().lower()
        if clean_provider in ("llamacpp", "llama.cpp"):
            clean_provider = "openai"
        if clean_provider not in ("ollama", "openai"):
            raise ValueError(f"Unsupported provider '{clean_provider}'")
        raw_url = validate_endpoint_url(base_url)
        clean_url = sanitize_url(raw_url).rstrip("/")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM endpoints WHERE base_url = ?;", (clean_url,)
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE endpoints SET name = ?, provider = ?, enabled = 1 WHERE id = ?;",
                    (clean_name, clean_provider, existing["id"]),
                )
                ep_id = existing["id"]
            else:
                cur = conn.execute(
                    """
                    INSERT INTO endpoints (name, provider, base_url, enabled, created_at)
                    VALUES (?, ?, ?, 1, ?);
                    """,
                    (clean_name, clean_provider, clean_url, now),
                )
                ep_id = cur.lastrowid
            row = conn.execute(
                "SELECT id, name, provider, base_url, enabled, created_at FROM endpoints WHERE id = ?;",
                (ep_id,),
            ).fetchone()
            return dict(row)

    def delete_endpoint(self, endpoint_id: int) -> bool:
        if isinstance(endpoint_id, bool) or not isinstance(endpoint_id, int) or endpoint_id <= 0:
            return False
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM endpoints WHERE id = ?;", (endpoint_id,))
            return cur.rowcount > 0

    def save_run(
        self,
        title: str,
        system_snapshot: Dict[str, Any],
        config: Dict[str, Any],
        results: List[Dict[str, Any]],
    ) -> int:
        created_at = datetime.now(timezone.utc).isoformat()
        clean_title = redact_text((title or "").strip()) or "Benchmark Run"
        safe_system = json.dumps(sanitize_data(system_snapshot), ensure_ascii=False)
        safe_config = json.dumps(sanitize_data(config), ensure_ascii=False)

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO benchmark_runs (created_at, title, system_json, config_json)
                VALUES (?, ?, ?, ?);
                """,
                (created_at, clean_title, safe_system, safe_config),
            )
            run_id = int(cur.lastrowid)
            for item in results:
                raw_ttft = item.get("ttft_ms")
                safe_ttft: Optional[float] = None
                if raw_ttft is not None and not isinstance(raw_ttft, bool):
                    try:
                        cand_ttft = float(raw_ttft)
                        if math.isfinite(cand_ttft):
                            safe_ttft = cand_ttft
                    except (TypeError, ValueError):
                        safe_ttft = None

                def _num_float(key: str) -> float:
                    val = item.get(key, 0.0)
                    if val is None or isinstance(val, bool):
                        return 0.0
                    try:
                        num = float(val)
                        return num if math.isfinite(num) else 0.0
                    except (TypeError, ValueError):
                        return 0.0

                def _num_int(key: str) -> int:
                    val = item.get(key, 0)
                    if val is None or isinstance(val, bool):
                        return 0
                    try:
                        return int(val)
                    except (TypeError, ValueError):
                        return 0

                conn.execute(
                    """
                    INSERT INTO benchmark_results (
                        run_id, provider, endpoint_url, model, prompt_id, prompt_label,
                        prompt_text, output_text, ttft_ms, total_ms, tokens_out,
                        tokens_per_sec, chars_per_sec, token_source, status, error
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run_id,
                        redact_text(str(item.get("provider", ""))),
                        sanitize_url(str(item.get("endpoint_url", ""))),
                        redact_text(str(item.get("model", ""))),
                        redact_text(str(item.get("prompt_id", ""))),
                        redact_text(str(item.get("prompt_label", ""))),
                        redact_text(str(item.get("prompt_text", ""))),
                        redact_text(str(item.get("output_text", ""))),
                        safe_ttft,
                        _num_float("total_ms"),
                        _num_int("tokens_out"),
                        _num_float("tokens_per_sec"),
                        _num_float("chars_per_sec"),
                        str(item.get("token_source", "estimated")),
                        str(item.get("status", "ok")),
                        redact_text(str(item["error"])) if item.get("error") else None,
                    ),
                )
        return run_id

    def list_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.created_at, r.title,
                       COUNT(res.id) AS result_count,
                       SUM(CASE WHEN res.status = 'ok' THEN 1 ELSE 0 END) AS ok_count,
                       AVG(CASE WHEN res.status = 'ok' THEN res.tokens_per_sec END) AS avg_tps
                FROM benchmark_runs r
                LEFT JOIN benchmark_results res ON res.run_id = r.id
                GROUP BY r.id
                ORDER BY r.id DESC
                LIMIT ?;
                """,
                (int(limit),),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                if item.get("avg_tps") is not None:
                    item["avg_tps"] = round(float(item["avg_tps"]), 2)
                out.append(item)
            return out

    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
            return None
        with self._connect() as conn:
            run_row = conn.execute(
                "SELECT id, created_at, title, system_json, config_json FROM benchmark_runs WHERE id = ?;",
                (int(run_id),),
            ).fetchone()
            if run_row is None:
                return None
            result_rows = conn.execute(
                """
                SELECT id, run_id, provider, endpoint_url, model, prompt_id, prompt_label,
                       prompt_text, output_text, ttft_ms, total_ms, tokens_out,
                       tokens_per_sec, chars_per_sec, token_source, status, error
                FROM benchmark_results
                WHERE run_id = ?
                ORDER BY id ASC;
                """,
                (int(run_id),),
            ).fetchall()

        return {
            "id": run_row["id"],
            "created_at": run_row["created_at"],
            "title": run_row["title"],
            "system": json.loads(run_row["system_json"]),
            "config": json.loads(run_row["config_json"]),
            "results": [dict(r) for r in result_rows],
        }

    def delete_run(self, run_id: int) -> bool:
        if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
            return False
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM benchmark_runs WHERE id = ?;", (int(run_id),))
            return cur.rowcount > 0

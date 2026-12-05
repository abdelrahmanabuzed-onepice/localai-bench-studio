"""Host system telemetry snapshot with safe fallback if psutil is unavailable."""

from __future__ import annotations

import os
import platform
from datetime import datetime, timezone
from typing import Any, Dict

from .redact import redact_text

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None  # type: ignore


def get_system_snapshot() -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of CPU, RAM, OS, and Python runtime."""
    snapshot: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "hostname": redact_text(platform.node() or "local"),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": None,
        "cpu_percent": None,
        "ram_total_gb": None,
        "ram_used_gb": None,
        "ram_available_gb": None,
        "ram_percent": None,
        "psutil_available": False,
    }

    if psutil is None:
        return snapshot

    try:
        mem = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=0.05)
        snapshot.update(
            {
                "psutil_available": True,
                "cpu_count_logical": psutil.cpu_count(logical=True) or os.cpu_count(),
                "cpu_count_physical": psutil.cpu_count(logical=False),
                "cpu_percent": round(float(cpu_pct), 1),
                "ram_total_gb": round(mem.total / (1024 ** 3), 2),
                "ram_used_gb": round(mem.used / (1024 ** 3), 2),
                "ram_available_gb": round(mem.available / (1024 ** 3), 2),
                "ram_percent": round(float(mem.percent), 1),
            }
        )
    except Exception:
        snapshot["psutil_available"] = False

    return snapshot

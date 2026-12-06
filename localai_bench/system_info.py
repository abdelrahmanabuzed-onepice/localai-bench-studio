"""Host system and Vulkan/GPU readiness telemetry snapshot with safe fallback."""

from __future__ import annotations

import logging
import os
import platform
from datetime import datetime, timezone
from typing import Any, Dict

from .config import MAX_RAM_USAGE_PCT, WARN_RAM_USAGE_PCT
from .redact import redact_text

logger = logging.getLogger(__name__)

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None  # type: ignore


def _has_vulkan_runtime() -> bool:
    """Detect Vulkan loader library presence without modifying system drivers."""
    if platform.system().lower() == "windows":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        return any(
            os.path.isfile(os.path.join(sys_root, sub, "vulkan-1.dll"))
            for sub in ("System32", "SysWOW64")
        )
    return any(
        os.path.isfile(p)
        for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib/libvulkan.so.1")
    )


def get_system_snapshot() -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of CPU, RAM, OS, Vulkan, and Python runtime."""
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
        "headroom_level": "unknown",
        "vulkan_runtime_present": _has_vulkan_runtime(),
        "ollama_igpu_enable": os.environ.get("OLLAMA_IGPU_ENABLE") == "1",
        "psutil_available": False,
    }

    if psutil is None:
        return snapshot

    try:
        mem = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=0.05)
        ram_pct = round(float(mem.percent), 1)
        headroom_level = (
            "critical"
            if ram_pct >= MAX_RAM_USAGE_PCT
            else ("warn" if ram_pct >= WARN_RAM_USAGE_PCT else "ok")
        )
        snapshot.update(
            {
                "psutil_available": True,
                "cpu_count_logical": psutil.cpu_count(logical=True) or os.cpu_count(),
                "cpu_count_physical": psutil.cpu_count(logical=False),
                "cpu_percent": round(float(cpu_pct), 1),
                "ram_total_gb": round(mem.total / (1024 ** 3), 2),
                "ram_used_gb": round(mem.used / (1024 ** 3), 2),
                "ram_available_gb": round(mem.available / (1024 ** 3), 2),
                "ram_percent": ram_pct,
                "headroom_level": headroom_level,
            }
        )
    except Exception as exc:
        logger.debug("psutil snapshot unavailable: %s", redact_text(str(exc)))
        snapshot["psutil_available"] = False

    return snapshot

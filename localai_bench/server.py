"""FastAPI web HUD server for LocalAI Bench Studio."""

from __future__ import annotations

import ipaddress
import logging
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Union
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException, Path as ApiPath, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .benchmark import BenchmarkGuardError, build_comparison_matrix, run_benchmark
from .clients import probe_endpoint, unload_ollama_model
from .config import (
    APP_NAME,
    APP_VERSION,
    DEFAULT_BENCH_TIMEOUT_SECONDS,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_PROBE_TIMEOUT_SECONDS,
    DEFAULT_PROMPTS,
    MAX_CONCURRENT_BENCHMARKS,
    MAX_RAM_USAGE_PCT,
    PALETTE,
    STATIC_DIR,
    TEMPLATES_DIR,
    WARN_RAM_USAGE_PCT,
)
from .exporter import compare_runs, export_comparison_markdown, export_csv, export_json, export_markdown
from .redact import (
    has_control_chars,
    has_symlink_or_reparse_ancestor,
    install_redact_logging,
    is_symlink_or_reparse,
    read_safe_text_file,
    redact_text,
    sanitize_data,
)
from .storage import BenchmarkStore
from .system_info import get_system_snapshot

logger = logging.getLogger(__name__)


class EndpointCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    provider: str = Field(..., pattern="^(ollama|openai|llamacpp|llama\\.cpp)$")
    base_url: str = Field(..., min_length=4, max_length=512)


class ProbeTarget(BaseModel):
    name: str = "Custom"
    provider: str = "ollama"
    base_url: str
    api_key: Optional[str] = None


class ProbeRequest(BaseModel):
    endpoints: Optional[List[ProbeTarget]] = None
    timeout: float = Field(default=DEFAULT_PROBE_TIMEOUT_SECONDS, ge=0.2, le=30.0)


class UnloadModelRequest(BaseModel):
    base_url: str = Field(..., min_length=4, max_length=512)
    model: str = Field(..., min_length=1, max_length=256)
    api_key: Optional[str] = None


class BenchmarkTarget(BaseModel):
    provider: str = "ollama"
    base_url: str
    model: str = Field(..., min_length=1, max_length=256)
    api_key: Optional[str] = None


class PromptItem(BaseModel):
    id: Optional[str] = None
    label: str = Field(default="Prompt", max_length=120)
    text: str = Field(..., min_length=1, max_length=16000)


class BenchmarkRequest(BaseModel):
    title: str = Field(default="Benchmark Run", min_length=1, max_length=160)
    targets: List[BenchmarkTarget] = Field(..., min_length=1)
    prompts: List[PromptItem] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    timeout: float = Field(default=DEFAULT_BENCH_TIMEOUT_SECONDS, ge=1.0, le=300.0)


def _is_loopback_host(host: str) -> bool:
    clean = host.strip().strip("[]").split("%", 1)[0].lower().rstrip(".")
    if clean == "localhost":
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def _is_trusted_loopback_host_header(raw_host: str) -> bool:
    if not raw_host or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw_host):
        return False
    try:
        parsed = urlsplit(f"http://{raw_host}")
    except ValueError:
        return False
    if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        return False
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False
    return _is_loopback_host(hostname)


def create_app(
    db_path: Optional[Union[str, Path]] = None,
    bind_host: str = DEFAULT_HOST,
) -> FastAPI:
    """Create a configured FastAPI instance backed by SQLite."""
    install_redact_logging()

    store = BenchmarkStore(db_path=db_path, seed_defaults=True)
    loopback_only = _is_loopback_host(bind_host)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        install_redact_logging()
        yield

    app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)
    app.state.store = store

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Response:
        if loopback_only and not (request.client and request.client.host == "testclient"):
            host_vals = request.headers.getlist("host")
            if len(host_vals) > 1 or (host_vals and not _is_trusted_loopback_host_header(host_vals[0].strip())):
                return PlainTextResponse("Untrusted Host header", status_code=403)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        response.headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
        if not request.url.path.startswith(("/docs", "/redoc", "/openapi.json")):
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self'; "
                "script-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'",
            )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    if (
        STATIC_DIR.exists()
        and not is_symlink_or_reparse(STATIC_DIR)
        and not has_symlink_or_reparse_ancestor(STATIC_DIR)
    ):
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = TEMPLATES_DIR / "index.html"
        if is_symlink_or_reparse(html_path) or has_symlink_or_reparse_ancestor(html_path):
            raise HTTPException(status_code=500, detail="Unsafe HUD template path")
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="HUD template missing")
        try:
            content = read_safe_text_file(
                html_path, max_bytes=2 * 1024 * 1024, encoding="utf-8", label="HUD template"
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=500, detail=redact_text(str(exc)))
        return HTMLResponse(content=content)

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "app": APP_NAME,
            "version": APP_VERSION,
            "palette": PALETTE,
            "limits": {
                "max_concurrent_benchmarks": MAX_CONCURRENT_BENCHMARKS,
                "warn_ram_pct": WARN_RAM_USAGE_PCT,
                "max_ram_pct": MAX_RAM_USAGE_PCT,
            },
            "sqlite": store.get_pragmas(),
        }

    @app.get("/api/system")
    def system_snapshot() -> Dict[str, Any]:
        return sanitize_data(get_system_snapshot())

    @app.get("/api/defaults")
    def defaults() -> Dict[str, Any]:
        return {
            "prompts": DEFAULT_PROMPTS,
            "endpoints": sanitize_data(store.list_endpoints()),
        }

    @app.get("/api/endpoints")
    def list_endpoints() -> Dict[str, Any]:
        return {"endpoints": sanitize_data(store.list_endpoints())}

    @app.post("/api/endpoints")
    def add_endpoint(payload: EndpointCreate) -> Dict[str, Any]:
        try:
            ep = store.upsert_endpoint(payload.name, payload.provider, payload.base_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_text(str(exc)))
        return {"endpoint": sanitize_data(ep)}

    @app.delete("/api/endpoints/{endpoint_id}")
    def remove_endpoint(endpoint_id: int = ApiPath(..., ge=1)) -> Dict[str, Any]:
        deleted = store.delete_endpoint(endpoint_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Endpoint not found")
        return {"deleted": True, "id": endpoint_id}

    @app.post("/api/probe")
    def probe(payload: Optional[ProbeRequest] = None) -> Dict[str, Any]:
        req = payload or ProbeRequest()
        targets: List[Dict[str, Any]]
        if req.endpoints is not None:
            targets = [t.model_dump() for t in req.endpoints]
        else:
            targets = store.list_endpoints()

        probed: List[Dict[str, Any]] = []
        for t in targets:
            res = probe_endpoint(
                name=str(t.get("name") or t.get("provider") or "Endpoint"),
                provider=str(t.get("provider") or "ollama"),
                base_url=str(t.get("base_url") or ""),
                api_key=t.get("api_key"),
                timeout=req.timeout,
            )
            if t.get("id") is not None:
                res["id"] = t["id"]
            probed.append(res)
        return {"endpoints": sanitize_data(probed)}

    @app.post("/api/unload")
    def unload_model(payload: UnloadModelRequest) -> Dict[str, Any]:
        try:
            res = unload_ollama_model(
                base_url=payload.base_url,
                model=payload.model,
                api_key=payload.api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_text(str(exc)))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=redact_text(str(exc)))
        return sanitize_data(res)

    @app.post("/api/benchmark")
    def benchmark(payload: BenchmarkRequest) -> Dict[str, Any]:
        targets = [t.model_dump() for t in payload.targets]
        prompts = [p.model_dump() for p in payload.prompts]
        try:
            run_data = run_benchmark(
                targets=targets,
                prompts=prompts,
                title=payload.title,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
                timeout=payload.timeout,
                store=store,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_text(str(exc)))
        except BenchmarkGuardError as exc:
            raise HTTPException(status_code=exc.status_code, detail=redact_text(str(exc)))
        return sanitize_data(run_data)

    @app.get("/api/runs")
    def list_runs(limit: int = Query(default=25, ge=1, le=200)) -> Dict[str, Any]:
        return {"runs": sanitize_data(store.list_runs(limit=limit))}

    @app.get("/api/runs/compare")
    def compare_benchmark_runs(
        baseline_id: int = Query(..., ge=1),
        candidate_id: int = Query(..., ge=1),
        format: str = Query(default="json", pattern="^(json|markdown|md)$"),
        download: bool = Query(default=False),
    ) -> Any:
        base = store.get_run(baseline_id)
        cand = store.get_run(candidate_id)
        if base is None or cand is None:
            raise HTTPException(status_code=404, detail="Baseline or candidate benchmark run not found")
        if format.lower() in ("markdown", "md"):
            body = export_comparison_markdown(base, cand)
            headers: Dict[str, str] = {}
            if download:
                headers["Content-Disposition"] = (
                    f'attachment; filename="localai-bench-compare-{baseline_id}-vs-{candidate_id}.md"'
                )
            return PlainTextResponse(
                content=body,
                media_type="text/markdown; charset=utf-8",
                headers=headers,
            )
        return compare_runs(base, cand)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: int = ApiPath(..., ge=1)) -> Dict[str, Any]:
        run_data = store.get_run(run_id)
        if run_data is None:
            raise HTTPException(status_code=404, detail="Benchmark run not found")
        run_data["comparison"] = build_comparison_matrix(run_data.get("results") or [])
        return sanitize_data(run_data)

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: int = ApiPath(..., ge=1)) -> Dict[str, Any]:
        deleted = store.delete_run(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Benchmark run not found")
        return {"deleted": True, "id": run_id}

    @app.get("/api/runs/{run_id}/export")
    def export_run(
        run_id: int = ApiPath(..., ge=1),
        format: str = Query(default="json", pattern="^(json|markdown|md|csv)$"),
        download: bool = Query(default=False),
        bom: bool = Query(default=False),
    ) -> Response:
        run_data = store.get_run(run_id)
        if run_data is None:
            raise HTTPException(status_code=404, detail="Benchmark run not found")
        fmt_norm = format.lower()
        if fmt_norm == "json":
            body = export_json(run_data)
            media_type = "application/json; charset=utf-8"
            ext = "json"
        elif fmt_norm == "csv":
            body = export_csv(run_data, bom=bom)
            media_type = "text/csv; charset=utf-8"
            ext = "csv"
        else:
            body = export_markdown(run_data)
            media_type = "text/markdown; charset=utf-8"
            ext = "md"

        headers: Dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = (
                f'attachment; filename="localai-bench-run-{run_id}.{ext}"'
            )
        return PlainTextResponse(content=body, media_type=media_type, headers=headers)

    return app


def _normalize_bind_host(host: str) -> str:
    if not isinstance(host, str) or not host.strip() or has_control_chars(host):
        raise ValueError("Server host must be a valid string without control characters")
    bind_host = host.strip().strip("[]").split("%", 1)[0]
    if not bind_host:
        raise ValueError("Server host must be a valid string without control characters")
    return bind_host


def _ensure_port_available(host: str, port: int) -> None:
    bind_host = _normalize_bind_host(host)
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"Server port must be between 0 and 65535, got {port!r}")

    family = socket.AF_INET
    bind_target = bind_host
    try:
        ip_obj = ipaddress.ip_address(bind_host)
        family = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
    except ValueError:
        try:
            infos = socket.getaddrinfo(bind_host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
            if infos:
                family = infos[0][0]
                if infos[0][4] and infos[0][4][0]:
                    bind_target = str(infos[0][4][0])
        except OSError:
            pass

    with socket.socket(family, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_target, port))
        except OSError as exc:
            raise RuntimeError(redact_text(f"Cannot bind {bind_host}:{port} ({exc})")) from exc


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Start the uvicorn server bound by default to 127.0.0.1."""
    install_redact_logging()
    bind_host = _normalize_bind_host(host)
    _ensure_port_available(bind_host, port)
    app = create_app(db_path=db_path, bind_host=bind_host)
    uvicorn.run(app, host=bind_host, port=port, log_level="info")

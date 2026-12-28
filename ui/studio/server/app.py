"""FastAPI application factory for Frontier Track B Studio."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Sequence

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ui.studio.server.guards import validate_config
from ui.studio.server.indexer import RunIndexer
from ui.studio.server.presets import load_presets
from ui.studio.server.runner import SimulationRunner, prepare_dummy_check_params
from ui.studio.server.runtime_timeline import read_run_runtime_timeline
from ui.studio.server.schema import get_studio_schema

STUDIO_CSRF_HEADER = "X-Frontier-Studio"
DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:8080",
    "http://localhost:8080",
    "http://127.0.0.1:5174",
    "http://localhost:5174",
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_SESSION_COOKIE_NAME = "frontier_studio_session"
_SESSION_COOKIE_GET_SUFFIXES = ("/logs", "/runtime/stream", "/trace", "/requests.csv")


class ValidateRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class LaunchRunRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    mode: str = Field(default="run", pattern="^(run|dummy_check)$")


_STUDIO_BUNDLE_MISSING_HTML = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Frontier Studio</title></head>
<body>
  <h1>Frontier Studio frontend is not built</h1>
  <p>The Studio frontend bundle is not built yet.</p>
  <p>Build it with <code>cd ui && npm run build:studio</code>, then restart the server.</p>
</body>
</html>
"""


def _extract_host_name(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    return host.split(":", 1)[0]


def create_app(
    *,
    outputs_dir: Path,
    repo_root: Path,
    static_dir: Path | None = None,
    allowed_origins: Sequence[str] | None = None,
    auth_token: str | None = None,
    allow_remote: bool = False,
) -> FastAPI:
    outputs_path = Path(outputs_dir).resolve()
    repo_path = Path(repo_root).resolve()
    origin_list = list(
        dict.fromkeys(
            o.rstrip("/")
            for o in (allowed_origins if allowed_origins is not None else DEFAULT_ALLOWED_ORIGINS)
            if o
        )
    )
    origin_set = set(origin_list)
    expected_token = (auth_token or "").strip() or None
    expected_session_cookie = (
        hmac.new(
            secrets.token_bytes(32),
            expected_token.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if expected_token is not None
        else None
    )

    indexer = RunIndexer(outputs_path)
    runner = SimulationRunner(
        repo_root=repo_path,
        outputs_dir=outputs_path,
        on_job_complete=indexer.refresh,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await runner.shutdown()

    app = FastAPI(
        title="Frontier Studio API",
        version="0.4.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def studio_security_middleware(request: Request, call_next):
        path = request.url.path
        if not path.startswith("/api/") or request.method == "OPTIONS":
            return await call_next(request)

        # Reject DNS-rebinding Host headers when running in local loopback mode.
        host_header = (request.headers.get("host") or "").strip()
        if not allow_remote and host_header:
            if _extract_host_name(host_header) not in _LOOPBACK_HOSTS:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Rejected non-loopback Host header."},
                )

        # Optional bearer token authentication (required when binding to non-loopback hosts).
        # Streaming/download GET routes also accept the HttpOnly session cookie minted by
        # POST /api/auth/session so bearer tokens never appear in URLs or access logs.
        if expected_token is not None:
            auth_header = (request.headers.get("authorization") or "").strip()
            authorized = False
            if auth_header.lower().startswith("bearer "):
                provided = auth_header[7:].strip()
                authorized = bool(provided) and hmac.compare_digest(provided, expected_token)
            elif (
                expected_session_cookie is not None
                and request.method == "GET"
                and any(path.endswith(s) for s in _SESSION_COOKIE_GET_SUFFIXES)
            ):
                cookie_val = (request.cookies.get(_SESSION_COOKIE_NAME) or "").strip()
                authorized = bool(cookie_val) and hmac.compare_digest(
                    cookie_val, expected_session_cookie
                )
            if not authorized:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: valid bearer token required."},
                )

        # CSRF & Origin defense on all mutating API requests.
        if request.method in _MUTATING_METHODS:
            if (request.headers.get(STUDIO_CSRF_HEADER) or "").strip() != "1":
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"Missing or invalid {STUDIO_CSRF_HEADER} header."},
                )
            sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-site mutating request blocked."},
                )
            origin = (request.headers.get("origin") or "").strip().rstrip("/")
            if origin:
                same_host_origins = (
                    {f"http://{host_header.lower()}", f"https://{host_header.lower()}"}
                    if host_header
                    else set()
                )
                if origin.lower() not in same_host_origins and origin not in origin_set:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": f"Origin '{origin}' is not allowed for mutating requests."},
                    )

        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", STUDIO_CSRF_HEADER, "Authorization"],
    )

    @app.post("/api/auth/session")
    def create_auth_session(request: Request) -> JSONResponse:
        resp = JSONResponse({"authenticated": True})
        if expected_session_cookie is not None:
            is_https = (
                request.url.scheme == "https"
                or (request.headers.get("x-forwarded-proto") or "").strip().lower() == "https"
            )
            resp.set_cookie(
                key=_SESSION_COOKIE_NAME,
                value=expected_session_cookie,
                httponly=True,
                samesite="strict",
                secure=is_https,
                path="/api/",
            )
        return resp

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "outputs_dir": str(outputs_path),
            "repo_root": str(repo_path),
            "indexed_runs": len(indexer.list_runs()),
            "active_jobs": sum(
                1 for j in runner.list_jobs() if j["status"] in {"queued", "running"}
            ),
        }

    @app.get("/api/runs")
    def list_runs(
        sys_arch: str | None = Query(default=None),
        model: str | None = Query(default=None),
        cluster_role: str | None = Query(default=None),
        search: str | None = Query(default=None),
    ) -> dict[str, Any]:
        runs = indexer.list_runs(
            sys_arch=sys_arch,
            model=model,
            cluster_role=cluster_role,
            search=search,
        )
        return {"runs": runs, "outputs_dir": str(outputs_path)}

    @app.post("/api/runs/refresh")
    def refresh_runs() -> dict[str, Any]:
        runs = indexer.refresh()
        return {"runs": runs, "count": len(runs)}

    @app.get("/api/runs/diff")
    def diff_runs(base: str = Query(...), head: str = Query(...)) -> dict[str, Any]:
        try:
            return indexer.diff_runs(base, head)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/summary")
    def run_summary(run_id: str) -> dict[str, Any]:
        try:
            return indexer.get_run_summary(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/cdf")
    def run_cdf(
        run_id: str,
        metrics: str | None = Query(default=None),
    ) -> dict[str, Any]:
        metric_list = [m.strip() for m in metrics.split(",") if m.strip()] if metrics else None
        try:
            return indexer.get_cdf(run_id, metric_list)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/requests")
    def run_requests(
        run_id: str,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=50, ge=1, le=500),
        sort_by: str = Query(default="Request Id"),
        order: str = Query(default="asc"),
    ) -> dict[str, Any]:
        try:
            return indexer.get_requests(
                run_id,
                page=page,
                page_size=page_size,
                sort_by=sort_by,
                order=order,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/requests.csv")
    def run_requests_csv(run_id: str) -> FileResponse:
        try:
            csv_path = indexer.resolve_requests_csv_path(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if csv_path is None:
            raise HTTPException(status_code=404, detail="request_metrics.csv not present for this run")
        return FileResponse(
            path=str(csv_path),
            media_type="text/csv",
            filename=f"{run_id}_request_metrics.csv",
        )

    @app.get("/api/runs/{run_id}/trace")
    def run_trace(run_id: str) -> FileResponse:
        try:
            trace_path = indexer.resolve_trace_path(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if trace_path is None:
            raise HTTPException(status_code=404, detail="chrome_trace.json not present for this run")
        return FileResponse(
            path=str(trace_path),
            media_type="application/json",
            filename=f"{run_id}_chrome_trace.json",
        )

    @app.get("/api/runs/{run_id}/runtime")
    def run_runtime(
        run_id: str,
        after_index: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        try:
            run_dir = indexer.resolve_run_dir(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        payload = read_run_runtime_timeline(
            run_dir, outputs_dir=outputs_path, after_index=after_index
        )
        return {
            "source": "run",
            "run_id": run_id,
            "status": "completed",
            **payload,
        }

    @app.get("/api/series")
    def query_series(
        run_ids: str = Query(default=""),
        metric: str = Query(default="batch_tokens"),
        cluster_role: str | None = Query(default=None),
        replica_id: str | None = Query(default=None),
        stage_id: str | None = Query(default=None),
        max_points: int = Query(default=500, ge=50, le=5000),
    ) -> dict[str, Any]:
        ids = [r.strip() for r in run_ids.split(",") if r.strip()]
        if not ids:
            ids = [r["run_id"] for r in indexer.list_runs()[:5]]
        return indexer.query_series(
            run_ids=ids,
            metric=metric,
            cluster_role=cluster_role,
            replica_id=replica_id,
            stage_id=stage_id,
            max_points=max_points,
        )

    @app.get("/api/pareto")
    def pareto(
        run_ids: str | None = Query(default=None),
        x_metric: str = Query(default="tokens_per_second_per_gpu"),
        y_metric: str = Query(default="ttft_p50"),
        gpu_hour_cost: float = Query(default=4.0, gt=0.0),
    ) -> dict[str, Any]:
        ids = [r.strip() for r in run_ids.split(",") if r.strip()] if run_ids else None
        return indexer.get_pareto(
            run_ids=ids,
            x_metric=x_metric,
            y_metric=y_metric,
            gpu_hour_cost=gpu_hour_cost,
        )

    @app.get("/api/schema")
    def studio_schema() -> dict[str, Any]:
        return get_studio_schema()

    @app.get("/api/presets")
    def presets() -> dict[str, Any]:
        return {"presets": load_presets(repo_path)}

    @app.post("/api/validate")
    def validate(payload: ValidateRequest) -> dict[str, Any]:
        return validate_config(payload.params, repo_path)

    @app.post("/api/runs", status_code=202)
    async def launch_run(payload: LaunchRunRequest) -> dict[str, Any]:
        validation = validate_config(payload.params, repo_path)
        if not validation["valid"]:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Configuration violates Frontier release guards or invariants.",
                    "errors": validation["errors"],
                    "locks": validation["locks"],
                },
            )
        if payload.mode == "dummy_check":
            try:
                prepared = prepare_dummy_check_params(payload.params)
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": str(exc),
                        "errors": [
                            {
                                "code": "DUMMY_CHECK_INCOMPATIBLE",
                                "field": "request_generator_config_type",
                                "message": str(exc),
                            }
                        ],
                        "locks": validation["locks"],
                    },
                ) from exc
            dummy_validation = validate_config(prepared, repo_path)
            if not dummy_validation["valid"]:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": "Dummy Check configuration violates Frontier guards.",
                        "errors": dummy_validation["errors"],
                        "locks": dummy_validation["locks"],
                    },
                )
        record = runner.submit(payload.params, mode=payload.mode)
        return record.to_dict()

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": runner.list_jobs()}

    @app.get("/api/jobs/{job_id}/logs")
    async def job_logs(
        job_id: str,
        after_seq: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        try:
            runner.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return StreamingResponse(
            runner.stream_logs(job_id, after_seq=after_seq),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/runtime")
    def job_runtime(
        job_id: str,
        after_index: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        try:
            record = runner.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        status = record.status
        payload = runner.read_job_runtime(job_id, after_index=after_index)
        return {
            "source": "job",
            "job_id": job_id,
            "run_id": record.run_id,
            "status": status,
            **payload,
        }

    @app.get("/api/jobs/{job_id}/runtime/stream")
    async def job_runtime_stream(job_id: str) -> StreamingResponse:
        try:
            runner.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return StreamingResponse(
            runner.stream_runtime(job_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            record = await runner.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return record.to_dict()

    # Serve built Studio SPA static files when available (with repo_root fallback)
    if static_dir is not None:
        resolved_static = Path(static_dir)
    else:
        pkg_static = Path(__file__).resolve().parent.parent / "web" / "dist"
        repo_static = repo_path / "ui" / "studio" / "web" / "dist"
        resolved_static = (
            pkg_static if (pkg_static / "index.html").is_file() else repo_static
        )

    if resolved_static.is_dir() and (resolved_static / "index.html").is_file():
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str = "") -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            candidate = (resolved_static / full_path).resolve()
            try:
                candidate.relative_to(resolved_static.resolve())
                if candidate.is_file():
                    return FileResponse(str(candidate))
            except ValueError:
                pass
            return FileResponse(str(resolved_static / "index.html"))
    else:

        @app.get("/", include_in_schema=False)
        @app.get("/{full_path:path}", include_in_schema=False)
        def studio_bundle_missing(full_path: str = "") -> HTMLResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            return HTMLResponse(_STUDIO_BUNDLE_MISSING_HTML, status_code=503)

    return app

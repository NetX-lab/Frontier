"""FastAPI application factory for Frontier Track B Studio."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ui.studio.server.guards import validate_config
from ui.studio.server.indexer import RunIndexer
from ui.studio.server.presets import load_presets
from ui.studio.server.runner import SimulationRunner, prepare_dummy_check_params
from ui.studio.server.runtime_timeline import read_run_runtime_timeline, read_runtime_timeline
from ui.studio.server.schema import get_studio_schema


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


def create_app(
    *,
    outputs_dir: Path,
    repo_root: Path,
    static_dir: Path | None = None,
) -> FastAPI:
    outputs_path = Path(outputs_dir).resolve()
    repo_path = Path(repo_root).resolve()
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
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
        payload = read_run_runtime_timeline(run_dir, after_index=after_index)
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
    async def job_logs(job_id: str) -> StreamingResponse:
        try:
            runner.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return StreamingResponse(
            runner.stream_logs(job_id),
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
        tl_path = runner.resolve_job_timeline_path(job_id)
        payload = read_runtime_timeline(tl_path, after_index=after_index)
        return {
            "source": "job",
            "job_id": job_id,
            "run_id": record.run_id,
            "status": record.status,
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

    # Serve built Studio SPA static files when available
    resolved_static = static_dir or (Path(__file__).resolve().parent.parent / "web" / "dist")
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
        def studio_bundle_missing() -> HTMLResponse:
            return HTMLResponse(_STUDIO_BUNDLE_MISSING_HTML, status_code=503)

    return app

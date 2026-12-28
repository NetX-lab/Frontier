"""Async subprocess job runner with bounded concurrency and SSE log streaming."""

from __future__ import annotations

import asyncio
import codecs
from collections import deque
from itertools import islice
import json
import os
import shlex
import signal
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from frontier.utils.output_paths import validate_run_id
from ui.studio.server.guards import effective_predictor, is_forbidden_override_field
from ui.studio.server.path_safety import (
    resolve_contained_file,
    resolve_contained_path,
    validate_safe_filename_token,
)
from ui.studio.server.presets import build_cli_args
from ui.studio.server.runtime_timeline import (
    RuntimeTimelineReader,
    empty_runtime_timeline,
)
from ui.studio.server.schema import get_studio_schema

_LOG_READ_BYTES = 4096
_LOG_SEGMENT_LIMIT = 16 * 1024
_LOG_HISTORY_TRIGGER = 5000
_LOG_HISTORY_RETAIN = 4000
MAX_PINNED_LOG_ENTRIES = 50_000
_SSE_TIMELINE_BATCH_SIZE = 256
_DEFAULT_MAX_RETAINED_TERMINAL_JOBS = 50
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _take_log_segments(buf: str, *, limit: int, final: bool) -> tuple[list[str], str]:
    """Split process output on ``\\n`` and ``\\r``, flushing oversized segments.

    A trailing CR is held back unless ``final`` so a CRLF split across reads
    stays one line break. Segments longer than ``limit`` are emitted in bounded
    pieces so a tqdm-style ``\\r`` line can never grow without bound.
    """
    lines: list[str] = []
    while True:
        scan_end = len(buf) - 1 if (not final and buf.endswith("\r")) else len(buf)
        newline_at = buf.find("\n", 0, scan_end)
        cr_at = buf.find("\r", 0, scan_end)
        if newline_at == -1 and cr_at == -1:
            hold = 1 if (not final and buf.endswith("\r")) else 0
            flushable = len(buf) - hold
            if flushable >= limit:
                lines.append(buf[:limit])
                buf = buf[limit:]
                continue
            if final and buf:
                lines.append(buf)
                buf = ""
            break

        idx = newline_at if cr_at == -1 else cr_at if newline_at == -1 else min(newline_at, cr_at)
        segment = buf[:idx]
        consumed = idx + 1
        if buf[idx] == "\r" and consumed < len(buf) and buf[consumed] == "\n":
            consumed += 1
        buf = buf[consumed:]
        if not segment:
            continue
        while len(segment) > limit:
            lines.append(segment[:limit])
            segment = segment[limit:]
        if segment:
            lines.append(segment)
    return lines, buf


def _signal_process_group(pgid: int | None, sig: int) -> bool:
    """Send ``sig`` to POSIX process group ``pgid``; return True if delivered."""
    if os.name == "posix" and isinstance(pgid, int) and pgid > 0:
        try:
            os.killpg(pgid, sig)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return False
    return False


def _signal_process_tree(
    proc: asyncio.subprocess.Process | None,
    sig: int,
    *,
    pgid: int | None = None,
) -> None:
    """Signal the child process group on POSIX so descendant processes are reaped too."""
    target_pgid = pgid if pgid is not None else getattr(proc, "pid", None)
    if _signal_process_group(target_pgid, sig):
        return
    if proc is None or proc.returncode is not None:
        return
    try:
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.terminate()
    except ProcessLookupError:
        pass


async def _reap_process_group_descendants(pgid: int | None, *, grace_s: float = 0.6) -> None:
    """Terminate and escalate-kill any surviving descendants in ``pgid`` even after leader exit."""
    if os.name != "posix" or not isinstance(pgid, int) or pgid <= 0:
        return
    if not _signal_process_group(pgid, signal.SIGTERM):
        return
    deadline = time.monotonic() + max(grace_s, 0.05)
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        await asyncio.sleep(0.05)
    _signal_process_group(pgid, signal.SIGKILL)


async def _stop_process(
    proc: asyncio.subprocess.Process | None,
    *,
    pgid: int | None = None,
) -> None:
    """Terminate a child process tree (including orphaned descendants) and wait until reaped."""
    target_pgid = pgid if pgid is not None else (getattr(proc, "pid", None) if os.name == "posix" else None)
    if proc is not None and proc.returncode is None:
        _signal_process_tree(proc, signal.SIGTERM, pgid=target_pgid)
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            _signal_process_tree(proc, signal.SIGKILL, pgid=target_pgid)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except (asyncio.TimeoutError, ProcessLookupError):
                pass
        except ProcessLookupError:
            pass
    # Always verify no descendants survive in the process group even after leader exit.
    await _reap_process_group_descendants(target_pgid)


@dataclass
class JobRecord:
    job_id: str
    mode: str
    run_id: str
    status: str  # queued | running | completed | failed | cancelled
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    cli_command: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    _log_entries: deque[tuple[int, str]] = field(default_factory=deque, repr=False)
    _next_log_seq: int = field(default=1, repr=False)
    timeline_pointer_path: Path | None = field(default=None, repr=False)
    timeline_path: Path | None = field(default=None, repr=False)
    _timeline_reader: RuntimeTimelineReader | None = field(default=None, repr=False)
    _process: asyncio.subprocess.Process | None = field(default=None, repr=False)
    _pgid: int | None = field(default=None, repr=False)
    _task: asyncio.Task[Any] | None = field(default=None, repr=False)
    _log_subscribers: list[tuple[asyncio.Event, list[int]]] = field(default_factory=list, repr=False)
    _log_closed: bool = field(default=False, repr=False)
    _pruned: bool = field(default=False, repr=False)
    _cancel_requested: bool = field(default=False, repr=False)

    @property
    def logs(self) -> list[str]:
        return [line for _, line in self._log_entries]

    def to_dict(self) -> dict[str, Any]:
        duration = None
        if self.started_at is not None:
            end = self.finished_at if self.finished_at is not None else time.time()
            duration = round(max(end - self.started_at, 0.0), 2)
        return {
            "job_id": self.job_id,
            "mode": self.mode,
            "compute_predictor": effective_predictor(self.params),
            "run_id": self.run_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": duration,
            "exit_code": self.exit_code,
            "cli_command": self.cli_command,
            "log_lines": len(self._log_entries),
            "has_runtime_timeline": bool(
                self.status != "queued" and self.timeline_path and self.timeline_path.is_file()
            ),
        }

    def _trim_log_entries(self, *, force: bool = False) -> None:
        total = len(self._log_entries)
        if total <= _LOG_HISTORY_RETAIN:
            return
        if not self._log_subscribers:
            if not force and total <= _LOG_HISTORY_TRIGGER:
                return
            drop = total - _LOG_HISTORY_RETAIN
        else:
            if not force and total <= min(_LOG_HISTORY_TRIGGER, MAX_PINNED_LOG_ENTRIES):
                return
            # Pin unread entries for active SSE subscribers up to MAX_PINNED_LOG_ENTRIES.
            # _log_entries holds contiguous strictly increasing sequence numbers.
            min_cursor = min(cursor_ref[0] for _, cursor_ref in self._log_subscribers)
            first_seq = self._log_entries[0][0]
            tail_start = max(total - _LOG_HISTORY_RETAIN, 0)
            pin_start = max((min_cursor + 1) - first_seq, 0)
            hard_floor = max(total - MAX_PINNED_LOG_ENTRIES, 0)
            drop = max(min(tail_start, pin_start), hard_floor)
        for _ in range(drop):
            self._log_entries.popleft()

    def append_log(self, line: str) -> None:
        seq = self._next_log_seq
        self._next_log_seq += 1
        self._log_entries.append((seq, line))
        total = len(self._log_entries)
        if total > MAX_PINNED_LOG_ENTRIES or (
            total > _LOG_HISTORY_TRIGGER
            and (not self._log_subscribers or (total - _LOG_HISTORY_RETAIN) % 1000 == 0)
        ):
            self._trim_log_entries()
        for ev, _cursor in list(self._log_subscribers):
            ev.set()

    def close_subscribers(self) -> None:
        self._log_closed = True
        for ev, _cursor in list(self._log_subscribers):
            ev.set()


def _fit_run_id_with_suffix(base: str, suffix: str, *, max_bytes: int = 255) -> str:
    """Append ``suffix`` to ``base`` while guaranteeing UTF-8 byte length <= ``max_bytes``."""
    suffix_bytes = len(suffix.encode("utf-8"))
    budget = max(max_bytes - suffix_bytes, 1)
    encoded = base.encode("utf-8")
    if len(encoded) > budget:
        trimmed = encoded[:budget].decode("utf-8", errors="ignore").rstrip("_")
        base = trimmed or "run"
    candidate = f"{base}{suffix}"
    validate_safe_filename_token(candidate, "metrics_config_run_id")
    return candidate


_DUMMY_COMPATIBLE_PREDICTORS = frozenset({"random_forrest", "linear_regression"})


def prepare_dummy_check_params(params: dict[str, Any]) -> dict[str, Any]:
    """Return a bounded, dummy-compatible parameter copy for Dummy Check runs.

    Clears duration (which otherwise overrides ``num_requests`` in
    ``SyntheticRequestGenerator``), forces a dummy-compatible predictor (replacing
    Roofline and dropping incompatible predictor-specific flags), caps
    ``num_requests`` to <= 4, and rejects non-synthetic request generators.
    """
    effective = dict(params)
    req_gen = str(effective.get("request_generator_config_type") or "synthetic").strip().lower()
    if req_gen != "synthetic":
        raise ValueError(
            f"Dummy Check requires request_generator_config_type='synthetic' "
            f"(got {req_gen!r}); trace replay workloads cannot be bounded to a 2-request dummy check."
        )

    # Clear duration so SyntheticRequestGenerator cannot launch a full duration-based run.
    effective.pop("synthetic_request_generator_config_duration", None)

    num_reqs = effective.get("synthetic_request_generator_config_num_requests")
    try:
        parsed_reqs = int(num_reqs) if num_reqs not in (None, "") else None
    except (TypeError, ValueError):
        parsed_reqs = None
    if parsed_reqs is None or parsed_reqs <= 0 or parsed_reqs > 4:
        effective["synthetic_request_generator_config_num_requests"] = 2

    predictor = str(
        effective.get("execution_time_predictor_config_type") or "random_forrest"
    ).strip().lower()
    if predictor not in _DUMMY_COMPATIBLE_PREDICTORS:
        predictor = "random_forrest"
        effective["execution_time_predictor_config_type"] = predictor

    # Remove predictor-specific keys that belong to inactive predictors (e.g. roofline_*).
    for key in list(effective.keys()):
        if key.startswith("roofline_execution_time_predictor_config_"):
            effective.pop(key, None)
        elif predictor == "random_forrest" and key.startswith(
            "linear_regression_execution_time_predictor_config_"
        ):
            effective.pop(key, None)
        elif predictor == "linear_regression" and key.startswith(
            "random_forrest_execution_time_predictor_config_"
        ):
            effective.pop(key, None)

    if predictor == "linear_regression":
        effective["linear_regression_execution_time_predictor_config_enable_dummy_mode"] = True
        effective.setdefault(
            "linear_regression_execution_time_predictor_config_dummy_execution_time_ms", 1.0
        )
    else:
        effective["random_forrest_execution_time_predictor_config_enable_dummy_mode"] = True
        effective.setdefault(
            "random_forrest_execution_time_predictor_config_dummy_execution_time_ms", 1.0
        )

    return effective


class SimulationRunner:
    """Manages asynchronous Frontier CLI jobs and streams SSE output."""

    def __init__(
        self,
        repo_root: Path,
        outputs_dir: Path,
        *,
        on_job_complete: Callable[[], Any] | None = None,
        max_concurrent: int = 2,
        max_retained_terminal_jobs: int = _DEFAULT_MAX_RETAINED_TERMINAL_JOBS,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.outputs_dir = Path(outputs_dir).resolve()
        self.on_job_complete = on_job_complete
        self._max_concurrent = max(1, max_concurrent)
        self._max_retained_terminal_jobs = max(1, max_retained_terminal_jobs)
        self._semaphore: asyncio.Semaphore | None = None
        self._jobs: dict[str, JobRecord] = {}
        self._tasks: set[asyncio.Task[Any]] = set()

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        return self._semaphore

    def _allocate_unique_run_id(self, base_run_id: str) -> str:
        # submit() registers the job before yielding to the event loop. A
        # previous server instance may also have persisted this run ID.
        taken = {job.run_id for job in self._jobs.values()}
        candidate = _fit_run_id_with_suffix(base_run_id, "")
        suffix = 2
        while candidate in taken or any(self.outputs_dir.glob(f"*/*/{candidate}")):
            candidate = _fit_run_id_with_suffix(base_run_id, f"_{suffix}")
            suffix += 1
        validate_safe_filename_token(candidate, "metrics_config_run_id")
        return candidate

    def _prune_terminal_jobs(self) -> None:
        """Bound retained terminal jobs, logs, and timeline readers."""
        terminal = [
            job for job in self._jobs.values() if job.status in _TERMINAL_STATUSES
        ]
        excess = len(terminal) - self._max_retained_terminal_jobs
        if excess <= 0:
            return
        terminal.sort(key=lambda j: (j.finished_at if j.finished_at is not None else j.created_at, j.created_at))
        for stale in terminal[:excess]:
            stale._pruned = True
            stale._timeline_reader = None
            stale.close_subscribers()
            if not stale._log_subscribers:
                stale._log_entries.clear()
            self._jobs.pop(stale.job_id, None)

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs = sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)
        for job in jobs:
            if job.status != "queued" and job.timeline_path is None:
                self._resolve_record_timeline_path(job)
        return [j.to_dict() for j in jobs]

    def get_job(self, job_id: str) -> JobRecord:
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id: {job_id}")
        return self._jobs[job_id]

    def submit(self, params: dict[str, Any], *, mode: str = "run") -> JobRecord:
        job_id = uuid.uuid4().hex[:10]
        # Strip any server-managed forbidden override fields if submit() is called directly.
        effective = {
            k: v for k, v in params.items() if not is_forbidden_override_field(k)
        }

        raw_value = effective.get("metrics_config_run_id")
        raw_run_id = str(raw_value).strip() if raw_value is not None else ""
        if not raw_run_id:
            raw_run_id = f"studio_{job_id}"
        validate_safe_filename_token(raw_run_id, "metrics_config_run_id")
        base_run_id = validate_run_id(raw_run_id)
        if mode == "dummy_check":
            effective = prepare_dummy_check_params(effective)
            if not base_run_id.endswith("_dummy"):
                base_run_id = _fit_run_id_with_suffix(base_run_id, "_dummy")
        run_id = self._allocate_unique_run_id(base_run_id)

        effective.setdefault("metrics_config_write_metrics", True)
        effective.setdefault("metrics_config_store_request_metrics", True)
        effective.setdefault("metrics_config_store_batch_metrics", True)
        effective.setdefault("metrics_config_store_utilization_metrics", True)

        # Pop & re-insert server-enforced output/log paths LAST so they always serialize last (P0-2).
        effective.pop("metrics_config_output_dir", None)
        effective.pop("metrics_config_run_id", None)
        effective.pop("cluster_event_log_dir", None)
        if effective.get("enable_cluster_event_logging"):
            effective["cluster_event_log_dir"] = str(
                self.outputs_dir / ".cluster_event_logs" / run_id
            )
        effective["metrics_config_output_dir"] = str(self.outputs_dir)
        effective["metrics_config_run_id"] = run_id

        schema_fields = get_studio_schema()["fields"]
        cli_args = build_cli_args(effective, schema_fields)
        cmd = [sys.executable, "-m", "frontier.main", *cli_args]
        cli_str = " ".join(shlex.quote(x) for x in cmd)

        record = JobRecord(
            job_id=job_id,
            mode=mode,
            run_id=run_id,
            status="queued",
            created_at=time.time(),
            cli_command=cli_str,
            params=effective,
        )
        self._jobs[job_id] = record

        task = asyncio.create_task(self._execute(record, cmd))
        record._task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return record

    def _prepare_live_pointer_path(self, job_id: str) -> Path:
        """Create ``outputs_dir/.live_runtime`` and return a safe pointer path inside it.

        Rejects any symlinked ``.live_runtime`` directory or symlinked pointer file
        before performing ``mkdir``, ``unlink``, or passing the path to a child process.
        """
        outputs_root = self.outputs_dir.resolve()
        live_dir = self.outputs_dir / ".live_runtime"
        if live_dir.is_symlink():
            raise ValueError("Refusing to use symlinked .live_runtime directory.")
        resolved_live_dir = resolve_contained_path(live_dir, outputs_root)
        if resolved_live_dir != (outputs_root / ".live_runtime"):
            raise ValueError(".live_runtime resolves outside outputs_dir.")
        resolved_live_dir.mkdir(parents=True, exist_ok=True)
        if live_dir.is_symlink() or not resolved_live_dir.is_dir():
            raise ValueError("Refusing to use non-directory or symlinked .live_runtime.")
        pointer_path = resolved_live_dir / f"{job_id}.path"
        if pointer_path.is_symlink():
            raise ValueError("Refusing to modify symlinked runtime timeline pointer.")
        resolved_pointer = resolve_contained_path(pointer_path, resolved_live_dir)
        try:
            resolved_pointer.unlink(missing_ok=True)
        except OSError:
            pass
        return resolved_pointer

    async def _execute(self, record: JobRecord, cmd: list[str]) -> None:
        sem = self._get_semaphore()
        proc: asyncio.subprocess.Process | None = None
        try:
            async with sem:
                try:
                    if record._cancel_requested:
                        record.status = "cancelled"
                        record.finished_at = time.time()
                        record.append_log("[frontier-ui] Job cancelled before start.")
                        return

                    record.status = "running"
                    record.started_at = time.time()
                    record.append_log(f"[frontier-ui] Launching ({record.mode}): {record.cli_command}")

                    # Keep all directory & pointer preparation inside try/except/finally (P1-5)
                    self.outputs_dir.mkdir(parents=True, exist_ok=True)
                    env = os.environ.copy()
                    env["WANDB_DISABLED"] = "true"
                    env["VIDUR_DISABLE_WANDB"] = "1"
                    env["FRONTIER_RUNTIME_TIMELINE"] = "1"
                    env.setdefault("FRONTIER_RUNTIME_TIMELINE_WINDOW_S", "0.5")
                    pointer_path = self._prepare_live_pointer_path(record.job_id)
                    record.timeline_path = None
                    record._timeline_reader = None
                    record.timeline_pointer_path = pointer_path
                    env["FRONTIER_RUNTIME_TIMELINE_POINTER_PATH"] = str(pointer_path)
                    existing_pp = env.get("PYTHONPATH", "")
                    env["PYTHONPATH"] = (
                        f"{self.repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(self.repo_root)
                    )

                    spawn_kwargs: dict[str, Any] = {}
                    if os.name == "posix":
                        spawn_kwargs["start_new_session"] = True

                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=str(self.repo_root),
                        env=env,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                        **spawn_kwargs,
                    )
                    record._process = proc
                    if os.name == "posix" and isinstance(proc.pid, int) and proc.pid > 0:
                        try:
                            record._pgid = os.getpgid(proc.pid)
                        except OSError:
                            record._pgid = proc.pid
                    # cancel() can land after the queued check and before _process
                    # is visible. Reap the child process group before touching stdout.
                    if record._cancel_requested:
                        await _stop_process(proc, pgid=record._pgid)
                        record.exit_code = proc.returncode
                        record.finished_at = time.time()
                        record.status = "cancelled"
                        record.append_log("[frontier-ui] Job cancelled.")
                        return

                    assert proc.stdout is not None
                    await self._stream_stdout(proc.stdout, record, proc=proc)

                    rc = await proc.wait()
                    # Reap any surviving process-group descendants on EVERY exit path
                    # before resolving completion and releasing the concurrency semaphore.
                    await _reap_process_group_descendants(record._pgid)
                    self._resolve_record_timeline_path(record)
                    record.exit_code = rc
                    record.finished_at = time.time()
                    if record._cancel_requested:
                        record.status = "cancelled"
                        record.append_log("[frontier-ui] Job cancelled.")
                    elif rc == 0:
                        if self.on_job_complete is not None:
                            try:
                                await asyncio.to_thread(self.on_job_complete)
                            except Exception as exc:
                                record.append_log(f"[frontier-ui] Index refresh error: {exc}")
                        record.status = "completed"
                        record.append_log("[frontier-ui] Simulation completed successfully.")
                    else:
                        record.status = "failed"
                        record.append_log(f"[frontier-ui] Simulation failed with exit code {rc}.")
                finally:
                    # Ensure process group is always reaped BEFORE releasing semaphore.
                    if proc is not None and proc.returncode is None:
                        await _stop_process(proc, pgid=record._pgid)
                    elif record._pgid is not None:
                        await _reap_process_group_descendants(record._pgid)
                    record._pgid = None
        except asyncio.CancelledError:
            if proc is not None or record._pgid is not None:
                await _stop_process(proc, pgid=record._pgid)
            if record.status not in _TERMINAL_STATUSES:
                record.status = "cancelled"
                record.finished_at = time.time()
                record.append_log("[frontier-ui] Job cancelled.")
        except Exception as exc:
            if proc is not None or record._pgid is not None:
                await _stop_process(proc, pgid=record._pgid)
            record.status = "failed"
            record.finished_at = time.time()
            record.append_log(f"[frontier-ui] Runner error: {exc}")
        finally:
            self._resolve_record_timeline_path(record)
            if record.timeline_pointer_path is not None:
                try:
                    live_dir = self.outputs_dir / ".live_runtime"
                    if not live_dir.is_symlink() and not record.timeline_pointer_path.is_symlink():
                        safe_live_dir = resolve_contained_path(live_dir, self.outputs_dir)
                        safe_ptr = resolve_contained_path(
                            record.timeline_pointer_path, safe_live_dir
                        )
                        safe_ptr.unlink(missing_ok=True)
                except (OSError, ValueError):
                    pass
                record.timeline_pointer_path = None
            record._process = None
            record._pgid = None
            record._task = None
            if record.status not in _TERMINAL_STATUSES:
                record.status = "failed"
                record.finished_at = time.time()
            record.close_subscribers()
            self._prune_terminal_jobs()

    async def _stream_stdout(
        self,
        stream: asyncio.StreamReader,
        record: JobRecord,
        *,
        proc: asyncio.subprocess.Process | None = None,
    ) -> None:
        """Read child output in chunks, bounding drain time after cancel or leader exit."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf = ""
        drain_deadline: float | None = None
        wait_task = asyncio.create_task(proc.wait()) if proc is not None else None
        read_task: asyncio.Task[bytes] | None = None
        try:
            while True:
                leader_exited = (
                    proc is not None and proc.returncode is not None
                ) or (wait_task is not None and wait_task.done())
                if record._cancel_requested or leader_exited:
                    if drain_deadline is None:
                        drain_deadline = time.monotonic() + 1.0
                    remaining = drain_deadline - time.monotonic()
                    if remaining <= 0:
                        if read_task is not None and not read_task.done():
                            read_task.cancel()
                        buf += decoder.decode(b"", final=True)
                        lines, _buf = _take_log_segments(buf, limit=_LOG_SEGMENT_LIMIT, final=True)
                        for line in lines:
                            record.append_log(line)
                        break
                    timeout = min(remaining, 0.2)
                else:
                    timeout = 0.5

                if read_task is None:
                    read_task = asyncio.create_task(stream.read(_LOG_READ_BYTES))
                wait_set: set[asyncio.Task[Any]] = {read_task}
                if wait_task is not None and not wait_task.done():
                    wait_set.add(wait_task)

                done, _ = await asyncio.wait(
                    wait_set, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                )
                if read_task not in done:
                    continue

                chunk = read_task.result()
                read_task = None
                if not chunk:
                    buf += decoder.decode(b"", final=True)
                    lines, _buf = _take_log_segments(buf, limit=_LOG_SEGMENT_LIMIT, final=True)
                    for line in lines:
                        record.append_log(line)
                    break
                buf += decoder.decode(chunk)
                lines, buf = _take_log_segments(buf, limit=_LOG_SEGMENT_LIMIT, final=False)
                for line in lines:
                    record.append_log(line)
        finally:
            for pending in (read_task, wait_task):
                if pending is not None and not pending.done():
                    pending.cancel()
            for pending in (read_task, wait_task):
                if pending is not None:
                    try:
                        await pending
                    except (asyncio.CancelledError, Exception):
                        pass

    def _resolve_record_timeline_path(self, record: JobRecord) -> Path | None:
        if record.status == "queued":
            return None
        if record.timeline_path is not None:
            safe_existing = resolve_contained_file(record.timeline_path, self.outputs_dir)
            if safe_existing is not None:
                record.timeline_path = safe_existing
                return safe_existing
            record.timeline_path = None
        if record.timeline_pointer_path is not None:
            safe_pointer = resolve_contained_file(record.timeline_pointer_path, self.outputs_dir)
            if safe_pointer is not None:
                try:
                    raw = safe_pointer.read_text(encoding="utf-8").strip()
                except OSError:
                    raw = ""
                if raw:
                    cand = resolve_contained_file(raw, self.outputs_dir)
                    if cand is not None:
                        record.timeline_path = cand
                        return cand
        return None

    def resolve_job_timeline_path(self, job_id: str) -> Path | None:
        return self._resolve_record_timeline_path(self.get_job(job_id))

    def _get_timeline_reader(self, record: JobRecord) -> RuntimeTimelineReader | None:
        tl_path = self._resolve_record_timeline_path(record)
        if tl_path is None:
            return None
        reader = record._timeline_reader
        if reader is None or reader.path != tl_path:
            reader = RuntimeTimelineReader(tl_path, allowed_root=self.outputs_dir)
            record._timeline_reader = reader
        return reader

    def read_job_runtime(self, job_id: str, *, after_index: int = 0) -> dict[str, Any]:
        record = self.get_job(job_id)
        reader = self._get_timeline_reader(record)
        if reader is None:
            return empty_runtime_timeline(after_index=after_index)
        return reader.read(after_index=after_index)

    async def stream_runtime(
        self, job_id: str, *, poll_interval_s: float = 0.15
    ) -> AsyncIterator[str]:
        """Stream incremental runtime timeline samples as SSE while a job runs."""
        record = self.get_job(job_id)
        sent_meta = False
        next_index = 0
        last_status = ""

        while True:
            # Read the status first. If it changes during a read, the next
            # pass will drain the writer's final flush before sending done.
            status = record.status
            if status != last_status:
                last_status = status
                yield f"event: status\ndata: {json.dumps({'status': status, 'run_id': record.run_id})}\n\n"

            reader = self._get_timeline_reader(record)
            if reader is not None:
                data = reader.read(after_index=next_index, limit=_SSE_TIMELINE_BATCH_SIZE)
                if not sent_meta and data["meta"] is not None:
                    sent_meta = True
                    yield f"event: meta\ndata: {json.dumps(data['meta'])}\n\n"
                for sample in data["samples"]:
                    yield f"event: sample\ndata: {json.dumps(sample)}\n\n"
                next_index = data["next_index"]
                if len(data["samples"]) == _SSE_TIMELINE_BATCH_SIZE:
                    continue

            if status in _TERMINAL_STATUSES:
                yield (
                    "event: done\n"
                    f"data: {json.dumps({'status': status, 'exit_code': record.exit_code, 'run_id': record.run_id})}\n\n"
                )
                return
            await asyncio.sleep(poll_interval_s)

    async def cancel(self, job_id: str) -> JobRecord:
        record = self.get_job(job_id)
        if record.status in _TERMINAL_STATUSES:
            return record
        record._cancel_requested = True
        proc = record._process
        pgid = record._pgid
        if proc is not None or pgid is not None:
            await _stop_process(proc, pgid=pgid)
        elif record.status == "queued":
            record.status = "cancelled"
            record.finished_at = time.time()
            task = record._task
            if task is not None and not task.done():
                task.cancel()
            record.close_subscribers()
            self._prune_terminal_jobs()
        return record

    async def shutdown(self) -> None:
        for job_id, record in list(self._jobs.items()):
            if record.status in {"queued", "running"}:
                await self.cancel(job_id)
        tasks = list(self._tasks)
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=5.0,
                )
            except asyncio.TimeoutError:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def stream_logs(
        self, job_id: str, *, after_seq: int = 0
    ) -> AsyncIterator[str]:
        record = self.get_job(job_id)
        event = asyncio.Event()
        last_sent_seq = max(int(after_seq), 0)
        cursor_ref = [last_sent_seq]
        sub = (event, cursor_ref)
        record._log_subscribers.append(sub)

        def _take_pending() -> tuple[dict[str, int] | None, list[tuple[int, str]]]:
            nonlocal last_sent_seq
            entries = record._log_entries
            gap_payload: dict[str, int] | None = None
            if entries:
                oldest_seq = entries[0][0]
                if last_sent_seq + 1 < oldest_seq:
                    dropped_from = last_sent_seq + 1
                    dropped_to = oldest_seq - 1
                    gap_payload = {
                        "dropped_from": dropped_from,
                        "dropped_to": dropped_to,
                        "dropped_count": dropped_to - dropped_from + 1,
                    }
                    last_sent_seq = dropped_to
                    cursor_ref[0] = last_sent_seq
                start_idx = max((last_sent_seq + 1) - oldest_seq, 0)
                count = len(entries) - start_idx
                if count <= 0:
                    pending = []
                elif count <= start_idx:
                    pending = list(islice(reversed(entries), count))
                    pending.reverse()
                else:
                    pending = list(islice(entries, start_idx, None))
            else:
                if last_sent_seq + 1 < record._next_log_seq:
                    dropped_from = last_sent_seq + 1
                    dropped_to = record._next_log_seq - 1
                    gap_payload = {
                        "dropped_from": dropped_from,
                        "dropped_to": dropped_to,
                        "dropped_count": dropped_to - dropped_from + 1,
                    }
                    last_sent_seq = dropped_to
                    cursor_ref[0] = last_sent_seq
                pending = []
            return gap_payload, pending

        try:
            while True:
                event.clear()
                gap_payload, pending = _take_pending()
                if gap_payload is not None:
                    yield f"event: gap\ndata: {json.dumps(gap_payload)}\n\n"
                for seq, line in pending:
                    last_sent_seq = seq
                    cursor_ref[0] = seq
                    yield f"data: {json.dumps({'seq': seq, 'line': line})}\n\n"
                if pending and len(record._log_entries) > _LOG_HISTORY_RETAIN:
                    record._trim_log_entries(force=True)

                if record._log_closed or record.status in _TERMINAL_STATUSES:
                    # Final drain in case lines arrived while yielding above
                    final_gap, final_pending = _take_pending()
                    if final_gap is not None:
                        yield f"event: gap\ndata: {json.dumps(final_gap)}\n\n"
                    for seq, line in final_pending:
                        last_sent_seq = seq
                        cursor_ref[0] = seq
                        yield f"data: {json.dumps({'seq': seq, 'line': line})}\n\n"
                    break

                if event.is_set():
                    continue
                await event.wait()

            yield f"event: status\ndata: {json.dumps(record.to_dict())}\n\n"
        finally:
            if sub in record._log_subscribers:
                record._log_subscribers.remove(sub)
            if record._pruned and not record._log_subscribers:
                record._log_entries.clear()
            elif len(record._log_entries) > _LOG_HISTORY_RETAIN:
                record._trim_log_entries(force=True)

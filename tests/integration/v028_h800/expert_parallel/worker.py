#!/usr/bin/env python3
"""Run clean profiler and separate routing-observer cases on one 8-GPU node."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import http.client
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import tempfile
import time
import traceback
import zlib
from typing import Any, Callable
from uuid import uuid4

from plan import (
    DEVICE_ENV,
    TASK_DIR,
    artifact_root,
    build_server_command,
    existing_submitter,
    existing_worker,
    get_gpu_device,
    load_config,
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


_TRACE_FRONTEND_PATTERN = re.compile(r"(?:^|[._-])async_llm(?:$|[._-])")
_TRACE_FILE_SUFFIX = r"\.pt\.trace\.json(?:\.gz)?$"
_TRACE_WORKER_PATTERNS = (
    re.compile(
        rf"^dp\d+_pp\d+_tp\d+_dcp\d+_ep\d+_rank(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
    re.compile(
        rf"^worker[_-]?rank[_-]?(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
    re.compile(
        rf"^worker[_-]?(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
    re.compile(
        rf"^rank[_-]?(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
)
TRACE_STABILITY_POLL_SECONDS = 0.25
_REQUIRED_PHASES = frozenset(("prefill", "mixed", "decode"))


def _trace_basename(path: str | Path) -> str:
    return Path(str(path).replace("\\", "/")).name.lower()


def classify_trace_role_and_rank(path: str | Path) -> tuple[str, int | None]:
    """Classify a profiler trace from its basename and return its worker rank.

    This is the worker-side classifier contract. The offline trace analyzer can
    import this function later so collection and analysis use the same filename
    grammar.
    """
    identity = _trace_basename(path)
    if _TRACE_FRONTEND_PATTERN.search(identity):
        return "frontend", None
    for pattern in _TRACE_WORKER_PATTERNS:
        match = pattern.fullmatch(identity)
        if match is not None:
            return "worker", int(match.group("rank"))
    return "unknown", None


def _trace_role(path: str | Path) -> str:
    return classify_trace_role_and_rank(path)[0]


def _trace_rank(path: str | Path) -> int | None:
    return classify_trace_role_and_rank(path)[1]


def _is_complete_trace(path: Path, use_gzip: bool | None = None) -> bool:
    name = path.name.lower()
    if any(marker in name for marker in (".partial.", ".tmp.", ".partial", ".tmp")):
        return False
    if use_gzip is True:
        return name.endswith(".pt.trace.json.gz")
    if use_gzip is False:
        return name.endswith(".pt.trace.json")
    return name.endswith(".pt.trace.json") or name.endswith(".pt.trace.json.gz")


def _trace_integrity(path: Path, use_gzip: bool | None = None) -> tuple[bool, str | None]:
    """Check that a trace is non-empty and readable through its final byte."""
    if not _is_complete_trace(path, use_gzip):
        return False, "trace has an unexpected or temporary filename suffix"
    try:
        before = path.stat()
    except OSError as error:
        return False, f"could not stat trace: {type(error).__name__}: {error}"
    if before.st_size <= 0:
        return False, "trace is empty"
    try:
        payload_size = 0
        if path.name.lower().endswith(".gz"):
            with gzip.open(path, "rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    payload_size += len(chunk)
            if payload_size <= 0:
                return False, "gzip trace decompresses to an empty stream"
        else:
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    payload_size += len(chunk)
            if payload_size <= 0:
                return False, "trace is empty"
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error) as error:
        return False, f"trace is not readable through EOF: {type(error).__name__}: {error}"
    try:
        after = path.stat()
    except OSError as error:
        return False, f"could not stat trace after read: {type(error).__name__}: {error}"
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        return False, "trace changed while it was being read"
    return True, None


def _trace_file_snapshot(trace_dir: Path) -> dict[str, tuple[int, int]]:
    """Snapshot all trace-like files, including incomplete profiler output."""
    snapshot = {}
    for path in trace_dir.rglob("*"):
        if not path.is_file() or ".pt.trace.json" not in path.name.lower():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        snapshot[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return snapshot


def _changed_nonfinal_traces(
    trace_dir: Path,
    before: dict[str, tuple[int, int]],
    use_gzip: bool | None,
) -> list[str]:
    paths = []
    for name, stat in _trace_file_snapshot(trace_dir).items():
        if before.get(name) == stat:
            continue
        if not _is_complete_trace(Path(name), use_gzip):
            paths.append(str(Path(name).relative_to(trace_dir)))
    return sorted(paths)


def _trace_integrity_errors(
    trace_dir: Path,
    traces: list[dict[str, Any]],
    use_gzip: bool | None,
) -> dict[str, str]:
    errors = {}
    for row in traces:
        path = trace_dir / row["path"]
        valid, error = _trace_integrity(path, use_gzip)
        if not valid:
            errors[row["path"]] = error or "trace failed integrity validation"
    return errors


def trace_snapshot(trace_dir: Path, use_gzip: bool | None = None) -> dict[str, tuple[int, int]]:
    snapshot = {}
    for path in trace_dir.rglob("*"):
        if not path.is_file() or not _is_complete_trace(path, use_gzip):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        snapshot[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return snapshot


def changed_traces(
    trace_dir: Path,
    before: dict[str, tuple[int, int]],
    use_gzip: bool | None = None,
) -> list[dict[str, Any]]:
    changed = []
    for name, stat in trace_snapshot(trace_dir, use_gzip).items():
        if before.get(name) == stat:
            continue
        path = Path(name)
        changed.append({
            "path": str(path.relative_to(trace_dir)),
            "size_bytes": stat[0],
            "mtime_ns": stat[1],
        })
    return sorted(changed, key=lambda row: row["path"])


def _classify_traces(traces: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    classified = {"worker": [], "frontend": [], "unknown": []}
    for row in traces:
        classified[_trace_role(row["path"])].append(row)
    return classified


def _append_result_error(result: dict[str, Any], message: str) -> None:
    errors = result.setdefault("errors", [])
    if message not in errors:
        errors.append(message)


def _result_errors(result: dict[str, Any]) -> list[str]:
    raw_errors = result.get("errors", [])
    if isinstance(raw_errors, list):
        errors = list(raw_errors)
    elif raw_errors:
        errors = [f"errors must be a list: {raw_errors!r}"]
    else:
        errors = []
    if result.get("error"):
        errors.append(f"run error: {result['error']}")
    for field in ("trace_archive_error", "observer_archive_error"):
        if result.get(field):
            errors.append(f"{field}: {result[field]}")
    for field in ("cleanup_errors", "observer_errors", "observer_alignment_errors"):
        value = result.get(field)
        if isinstance(value, list):
            errors.extend(f"{field}: {item}" for item in value)
        elif value:
            errors.append(f"{field} must be a list: {value!r}")
    shutdown = result.get("shutdown")
    if isinstance(shutdown, dict) and shutdown.get("shutdown_clean") is not True:
        errors.append(f"shutdown was not clean: {shutdown}")
    if result.get("observer_status") not in (None, "complete"):
        errors.append(f"observer status is {result['observer_status']!r}")
    if result.get("status") not in (None, "succeeded") and not errors:
        errors.append(f"run status is {result['status']!r}")
    return list(dict.fromkeys(errors))


def _phase_manifest(phases: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    phase_errors = []
    for phase, entry in phases.items():
        if not isinstance(entry, dict):
            phase_errors.append(f"{phase} phase entry is not an object")
            continue
        raw_errors = entry.get("errors", [])
        if isinstance(raw_errors, list):
            phase_errors.extend(f"{phase} phase: {error}" for error in raw_errors)
        elif raw_errors:
            phase_errors.append(f"{phase} phase errors must be a list: {raw_errors!r}")
    return {
        "schema_version": 1,
        "required_phases": sorted(_REQUIRED_PHASES),
        "run_status": result.get("status"),
        "errors": list(dict.fromkeys(phase_errors + _result_errors(result))),
        "phases": phases,
    }


def profile_control(port: int, endpoint: str) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=existing_worker().REQUEST_TIMEOUT_SECONDS)
    try:
        connection.request("POST", f"/{endpoint}")
        response = connection.getresponse()
        body = response.read(4096).decode("utf-8", errors="replace")
        if response.status != 200:
            raise RuntimeError(f"/{endpoint} returned HTTP {response.status}: {body}")
    finally:
        connection.close()


def completion_request(
    port: int,
    model_path: Path,
    prompt_tokens: int,
    max_tokens: int,
    first_token: Callable[[], None] | None = None,
) -> dict[str, Any]:
    payload = {
        "model": str(model_path),
        "prompt": list(range(prompt_tokens)),
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=existing_worker().REQUEST_TIMEOUT_SECONDS)
    result: dict[str, Any] = {"http_status": None, "stream_chunks": 0, "generated_token_ids": 0}
    try:
        connection.request(
            "POST",
            "/v1/completions",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = connection.getresponse()
        result["http_status"] = response.status
        if response.status != 200:
            body = response.read(8192).decode("utf-8", errors="replace")
            raise RuntimeError(f"completion returned HTTP {response.status}: {body}")
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError as error:
                raise RuntimeError(f"invalid completion SSE JSON: {error}") from error
            if event.get("error"):
                raise RuntimeError(f"completion returned an error: {event['error']}")
            choices = event.get("choices") or []
            for choice in choices:
                ids = choice.get("token_ids")
                if isinstance(ids, list) and ids:
                    if result["generated_token_ids"] == 0:
                        result["first_token_ns"] = time.monotonic_ns()
                        if first_token is not None:
                            first_token()
                    result["generated_token_ids"] += len(ids)
                result["stream_chunks"] += 1
            if not choices and event.get("usage"):
                result["usage"] = event["usage"]
        if result["generated_token_ids"] != max_tokens:
            raise RuntimeError(
                f"completion returned {result['generated_token_ids']} token IDs; requested {max_tokens}"
            )
        usage = result.get("usage")
        if usage is not None and (usage.get("prompt_tokens") != prompt_tokens
                                  or usage.get("completion_tokens") != max_tokens):
            raise RuntimeError(f"completion usage disagrees with requested token counts: {usage}")
        return result
    finally:
        connection.close()


class _BackgroundRequest:
    """Keep first-token readiness separate from request completion or failure."""

    def __init__(self, port: int, model_path: Path, spec: dict[str, Any]):
        self.state: dict[str, Any] = dict(spec)
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(port, model_path), daemon=True)

    def _first_token(self) -> None:
        self.state["first_token_ns"] = time.monotonic_ns()
        self.ready.set()

    def _run(self, port: int, model_path: Path) -> None:
        try:
            self.state["result"] = completion_request(
                port, model_path, self.state["prompt_tokens"], self.state["max_tokens"], self._first_token,
            )
        except Exception as error:
            self.state["error"] = f"{type(error).__name__}: {error}"
        finally:
            self.ready.set()

    def wait_first_token(self) -> None:
        if not self.ready.wait(timeout=existing_worker().REQUEST_TIMEOUT_SECONDS):
            raise TimeoutError("background decode did not produce its first token")
        if "error" in self.state:
            raise RuntimeError(f"background decode failed: {self.state['error']}")
        if "first_token_ns" not in self.state:
            raise RuntimeError("background decode ended without token IDs")

    def finish(self) -> dict[str, Any]:
        self.thread.join(timeout=existing_worker().REQUEST_TIMEOUT_SECONDS)
        if self.thread.is_alive():
            raise TimeoutError("background decode did not finish before request timeout")
        if "error" in self.state:
            raise RuntimeError(f"background decode failed: {self.state['error']}")
        return self.state["result"]


def _collect_requests(
    config,
    port,
    model_path,
    result,
    backgrounds,
    run_phase,
    ):
    phase_error = getattr(run_phase, "phase_error", None)
    requests = config["requests"]
    for name in ("warmup", "prefill"):
        spec = requests[name]
        action = lambda spec=spec: completion_request(port, model_path, spec["prompt_tokens"], spec["max_tokens"])
        if name == "warmup":
            try:
                result["warmup"] = action()
            except Exception as error:
                if phase_error is not None:
                    phase_error(name, error)
                raise
        else:
            result["prefill_request"] = run_phase(name, action)

    result["background_requests"] = {}
    for phase in ("mixed", "decode"):
        background = _BackgroundRequest(port, model_path, requests["background_decode"])
        backgrounds.append(background)
        result["background_requests"][phase] = background.state
        background.thread.start()
        try:
            background.wait_first_token()
        except Exception as error:
            if phase_error is not None:
                phase_error(phase, error)
            raise

        def finish_mixed():
            errors = []
            spec = requests["mixed_arrival"]
            try:
                result["mixed_request"] = completion_request(port, model_path, spec["prompt_tokens"], spec["max_tokens"])
            except Exception as error:
                errors.append(f"mixed arrival: {type(error).__name__}: {error}")
            try:
                background.finish()
            except Exception as error:
                errors.append(f"mixed background: {type(error).__name__}: {error}")
            if errors:
                raise RuntimeError("; ".join(errors))
            return result["mixed_request"]

        # Drain both mixed requests before stop_profile can flush traces. Decode
        # starts a fresh request; its first steps may precede start_profile.
        result[phase + "_request"] = run_phase(
            phase, finish_mixed if phase == "mixed" else background.finish,
        )


def _run_profile_phase(
    port: int,
    trace_dir: Path,
    phase: str,
    action: Callable[[], Any],
    seen_paths: set[str],
    *,
    expected_worker_ranks: int | None = None,
    ignore_frontend: bool = True,
    use_gzip: bool | None = None,
) -> tuple[dict[str, Any], Any]:
    before = trace_snapshot(trace_dir, use_gzip)
    before_all = _trace_file_snapshot(trace_dir)
    start_ns = time.monotonic_ns()
    start_error: str | None = None
    try:
        profile_control(port, "start_profile")
    except Exception as error:
        start_error = f"{type(error).__name__}: {error}"
    action_result: Any = None
    action_error: str | None = None
    if start_error is None:
        try:
            action_result = action()
        except Exception as error:
            action_error = f"{type(error).__name__}: {error}"
    end_ns = time.monotonic_ns()
    stop_error: str | None = None
    if start_error is None and action_error is None:
        try:
            profile_control(port, "stop_profile")
        except Exception as error:
            stop_error = f"{type(error).__name__}: {error}"
    elif start_error is None:
        stop_error = "profiler stop skipped after request failure; server shutdown required"
    deadline = time.monotonic() + existing_worker().REQUEST_TIMEOUT_SECONDS
    traces: list[dict[str, Any]] = []
    previous_trace_snapshot: dict[str, tuple[int, int]] | None = None
    stable_trace_snapshot: dict[str, tuple[int, int]] | None = None
    nonfinal_paths: list[str] = []
    integrity_errors: dict[str, str] = {}
    while True:
        traces = changed_traces(trace_dir, before, use_gzip)
        nonfinal_paths = _changed_nonfinal_traces(trace_dir, before_all, use_gzip)
        classified = _classify_traces(traces)
        complete_snapshot = {
            row["path"]: (row["size_bytes"], row["mtime_ns"])
            for row in traces
        }
        worker_ranks = {
            rank for row in classified["worker"]
            if (rank := _trace_rank(row["path"])) is not None
        }
        required_ranks = set(range(expected_worker_ranks)) if expected_worker_ranks is not None else None
        ranks_complete = (
            bool(worker_ranks) and (required_ranks is None or worker_ranks == required_ranks)
            if expected_worker_ranks is not None
            else bool(traces)
        )
        duplicate_ranks = {
            rank for rank in worker_ranks
            if sum(_trace_rank(row["path"]) == rank for row in classified["worker"]) > 1
        }
        candidate_stable = (
            ranks_complete
            and complete_snapshot
            and complete_snapshot == previous_trace_snapshot
            and not duplicate_ranks
        )
        integrity_errors = _trace_integrity_errors(trace_dir, traces, use_gzip) if candidate_stable else {}
        stable = candidate_stable and not integrity_errors
        if stable:
            stable_trace_snapshot = complete_snapshot
            break
        previous_trace_snapshot = complete_snapshot
        if start_error or action_error or stop_error or time.monotonic() >= deadline:
            break
        time.sleep(min(TRACE_STABILITY_POLL_SECONDS, max(0.01, deadline - time.monotonic())))

    traces = changed_traces(trace_dir, before, use_gzip)
    nonfinal_paths = _changed_nonfinal_traces(trace_dir, before_all, use_gzip)
    classified = _classify_traces(traces)
    integrity_errors = _trace_integrity_errors(trace_dir, traces, use_gzip)
    final_snapshot = {
        row["path"]: (row["size_bytes"], row["mtime_ns"])
        for row in traces
    }
    if stable_trace_snapshot != final_snapshot:
        stable_trace_snapshot = None
    worker_ranks = sorted({
        rank for row in classified["worker"]
        if (rank := _trace_rank(row["path"])) is not None
    })
    final_rank_counts: dict[int, int] = {}
    for row in classified["worker"]:
        rank = _trace_rank(row["path"])
        if rank is not None:
            final_rank_counts[rank] = final_rank_counts.get(rank, 0) + 1
    duplicate_ranks = sorted(
        rank for rank, count in final_rank_counts.items() if count > 1
    )
    required_ranks = sorted(set(range(expected_worker_ranks))) if expected_worker_ranks is not None else None
    collisions = sorted(seen_paths.intersection(row["path"] for row in traces))
    seen_paths.update(row["path"] for row in traces)
    errors = [error for error in (start_error, action_error, stop_error) if error]
    if not traces:
        errors.append("vLLM wrote no new trace for this profiler window")
    if nonfinal_paths:
        errors.append("non-final or partial trace files observed: " + ", ".join(nonfinal_paths))
    for path, error in sorted(integrity_errors.items()):
        errors.append(f"trace integrity error for {path}: {error}")
    if expected_worker_ranks is not None and classified["unknown"]:
        errors.append(
            "trace role is unknown for: " + ", ".join(row["path"] for row in classified["unknown"])
        )
    if expected_worker_ranks is not None:
        missing = sorted(set(required_ranks or ()) - set(worker_ranks))
        if missing:
            errors.append(f"missing worker trace ranks: {missing}")
        if set(worker_ranks) - set(required_ranks or ()):
            errors.append(
                f"unexpected worker trace ranks: {sorted(set(worker_ranks) - set(required_ranks or ()))}"
            )
        if duplicate_ranks:
            errors.append(f"multiple worker traces for ranks: {duplicate_ranks}")
    if not stable_trace_snapshot:
        errors.append("traces did not become complete, readable, and size/mtime stable before timeout")
    if collisions:
        errors.append("trace filename was reused across profiler windows; phase attribution is unknown")
    return {
        "start_ns": start_ns,
        "end_ns": end_ns,
        # Only worker traces enter phase analysis. Frontend traces remain in
        # archive_traces for retention and are explicitly reported as ignored.
        "traces": [row["path"] for row in classified["worker"]],
        "archive_traces": [row["path"] for row in traces],
        "ignored_frontend_traces": [row["path"] for row in classified["frontend"]] if ignore_frontend else [],
        "trace_file_count": len(classified["worker"]),
        "archive_trace_file_count": len(traces),
        "nonfinal_trace_paths": nonfinal_paths,
        "trace_integrity_errors": integrity_errors,
        "worker_trace_count": len(classified["worker"]),
        "observed_worker_ranks": worker_ranks,
        "required_worker_ranks": required_ranks,
        "trace_stable": bool(stable_trace_snapshot),
        "errors": errors,
        "reused_trace_paths": collisions,
    }, action_result


def _start_server(
    command: list[str],
    layout: dict[str, Any],
    log_path: Path,
    *,
    routing_dir: Path | None = None,
) -> tuple[subprocess.Popen[bytes], dict[str, str]]:
    vllm_worker = existing_worker()
    if shutil.which("vllm") is None:
        raise RuntimeError("The pinned image does not provide the vllm executable")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in layout["gpu_ids"])
    if routing_dir is not None:
        existing_pythonpath = environment.get("PYTHONPATH", "")
        pythonpath_items = [str(TASK_DIR), str(vllm_worker.REPO_ROOT)]
        if existing_pythonpath:
            pythonpath_items.append(existing_pythonpath)
        environment["PYTHONPATH"] = os.pathsep.join(pythonpath_items)
        environment["FRONTIER_EXPERT_ROUTING_OUTPUT"] = str(routing_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_stream = log_path.open("wb")
    try:
        process = subprocess.Popen(
            command,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
    finally:
        log_stream.close()
    try:
        vllm_worker.wait_for_health(process, int(command[command.index("--port") + 1]))
    except BaseException as error:
        try:
            vllm_worker.stop_server(process)
        except Exception as cleanup_error:
            raise RuntimeError(f"server startup: {error}; cleanup: {cleanup_error}") from error
        raise
    return process, environment


def _serve_command(
    config: dict[str, Any], layout: dict[str, Any], model_path: Path, port: int,
    trace_dir: Path | None, *, diagnostic: bool,
) -> list[str]:
    return build_server_command(
        config,
        layout,
        str(model_path),
        port,
        trace_dir,
        diagnostic=diagnostic,
    )


def _shutdown_run(process, backgrounds, root, result):
    """Stop the server before draining failed streams and reading its final log."""
    errors = result.setdefault("cleanup_errors", [])
    if process is not None:
        try:
            result["shutdown"] = existing_worker().stop_server(process)
            shutdown = result["shutdown"]
            if isinstance(shutdown, dict) and shutdown.get("shutdown_clean") is False:
                errors.append("server shutdown reported shutdown_clean=False")
        except Exception as error:
            errors.append(f"server shutdown: {type(error).__name__}: {error}")
    for background in backgrounds:
        try:
            background.finish()
        except Exception as error:
            errors.append(f"background cleanup: {type(error).__name__}: {error}")
    log_path = root / "engine.log"
    if log_path.exists():
        try:
            result["engine_selection"] = existing_worker().parse_engine_log(log_path.read_text(encoding="utf-8", errors="replace"))
            result["engine_log_tail"] = existing_worker().tail_text(log_path)
        except Exception as error:
            errors.append(f"engine log: {type(error).__name__}: {error}")
    if errors:
        result["status"] = "failed"


def _append_trace_archive_error(result: dict[str, Any], error: BaseException) -> None:
    message = f"{type(error).__name__}: {error}"
    previous = result.get("trace_archive_error")
    combined = f"{previous}; {message}" if previous else message
    result["trace_archive_error"] = combined
    existing = result.get("error")
    archive_message = f"trace archive: {combined}"
    if existing:
        if archive_message not in existing:
            result["error"] = f"{existing}; {archive_message}"
    else:
        result["error"] = archive_message


def _archive_traces(local_dir, trace_dir, archived, paths):
    """Copy each trace independently and retain all evidence when one copy fails."""
    reused = []
    errors = []
    for name in paths:
        destination = None
        created_destination = False
        try:
            source = local_dir / name
            stat = source.stat()
            snapshot = (stat.st_size, stat.st_mtime_ns)
            if archived.get(name) == snapshot:
                continue
            destination = trace_dir / name
            if name in archived:
                destination = trace_dir / "reused" / name
                reused.append(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as incoming, destination.open("xb") as outgoing:
                created_destination = True
                shutil.copyfileobj(incoming, outgoing)
            archived[name] = snapshot
        except Exception as error:
            if created_destination and destination is not None:
                try:
                    destination.unlink()
                except FileNotFoundError:
                    pass
                except Exception as cleanup_error:
                    errors.append(
                        f"{name}: {type(error).__name__}: {error}; "
                        f"failed to remove partial archive ({type(cleanup_error).__name__}: {cleanup_error})"
                    )
                    continue
            errors.append(f"{name}: {type(error).__name__}: {error}")
    if reused:
        errors.append(f"trace filename was reused; retained under reused/: {reused}")
    if errors:
        raise RuntimeError("; ".join(errors))


def _clean_run(config, layout, model_path, run_root):
    vllm_worker = existing_worker()
    clean_root = run_root / "clean"
    trace_dir = clean_root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=False)
    # Keep profiler writes local and retain the directory if archiving fails.
    local_traces = Path(tempfile.mkdtemp(prefix="frontier-expert-traces-", dir="/tmp"))
    archived = {}
    port = vllm_worker.reserve_local_port()
    command = _serve_command(config, layout, model_path, port, local_traces, diagnostic=False)
    profiler_config = config["server"]["profiler_config"]
    use_gzip = profiler_config.get("torch_profiler_use_gzip")
    phases = {}
    seen_paths = set()
    backgrounds = []
    process = None
    result = {"status": "incomplete", "command": command, "engine_log": str(clean_root / "engine.log"),
              "trace_directory": str(trace_dir), "trace_local_directory": str(local_traces), "phases": phases}

    def record_phase_error(phase, error):
        entry = phases.setdefault(
            phase,
            {
                "start_ns": time.monotonic_ns(),
                "end_ns": None,
                "label_basis": "client request window; native step kind requires trace evidence",
                "errors": [],
            },
        )
        entry["errors"].append(f"{type(error).__name__}: {error}")
        entry["end_ns"] = time.monotonic_ns()

    def run_phase(phase, action):
        entry, value = _run_profile_phase(
            port,
            local_traces,
            phase,
            action,
            seen_paths,
            expected_worker_ranks=layout["tensor_parallel_size"],
            ignore_frontend=profiler_config.get("ignore_frontend", True),
            use_gzip=use_gzip,
        )
        entry["label_basis"] = "client request window; native step kind requires trace evidence"
        phases[phase] = entry
        if entry["errors"]:
            raise RuntimeError(f"{phase}: {'; '.join(entry['errors'])}")
        try:
            _archive_traces(
                local_traces,
                trace_dir,
                archived,
                entry.get("archive_traces", entry.get("traces", [])),
            )
        except Exception as error:
            _append_trace_archive_error(result, error)
            raise
        return value

    run_phase.phase_error = record_phase_error

    try:
        process, environment = _start_server(command, layout, clean_root / "engine.log")
        result["cuda_visible_devices"] = environment.get("CUDA_VISIBLE_DEVICES")
        _collect_requests(
            config,
            port,
            model_path,
            result,
            backgrounds,
            run_phase,
        )
        result["status"] = "succeeded"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        _shutdown_run(process, backgrounds, clean_root, result)
        try:
            _archive_traces(
                local_traces, trace_dir, archived,
                sorted(str(path.relative_to(local_traces)) for path in local_traces.rglob("*") if path.is_file()),
            )
        except Exception as error:
            result["status"] = "failed"
            _append_trace_archive_error(result, error)
        write_json(clean_root / "phase_manifest.json", _phase_manifest(phases, result))
        write_json(clean_root / "run.json", result)
    return result


def _diagnostic_run(config, layout, model_path, run_root):
    from routing import load_records, route_alignment_errors

    vllm_worker = existing_worker()
    diagnostic_root = run_root / "diagnostic"
    routing_dir = diagnostic_root / "routing"
    routing_dir.mkdir(parents=True, exist_ok=False)
    # High-frequency per-layer writes stay on worker-local storage, including
    # startup failure records. Keep the directory for recovery if archiving fails.
    local_routing = Path(tempfile.mkdtemp(prefix="frontier-expert-routing-", dir="/tmp"))
    port = vllm_worker.reserve_local_port()
    command = _serve_command(config, layout, model_path, port, None, diagnostic=True)
    phases = {}
    backgrounds = []
    process = None
    result = {"status": "incomplete", "command": command, "engine_log": str(diagnostic_root / "engine.log"),
              "routing_directory": str(routing_dir), "routing_local_directory": str(local_routing),
              "phases": phases}

    def record_phase_error(phase, error):
        entry = phases.setdefault(
            phase,
            {
                "start_ns": time.monotonic_ns(),
                "end_ns": None,
                "label_basis": "client request window; not an observed engine step kind",
                "errors": [],
            },
        )
        entry["errors"].append(f"{type(error).__name__}: {error}")
        entry["end_ns"] = time.monotonic_ns()

    def run_phase(phase, action):
        start_ns = time.monotonic_ns()
        entry = {
            "start_ns": start_ns,
            "end_ns": None,
            "label_basis": "client request window; not an observed engine step kind",
            "errors": [],
        }
        try:
            return action()
        except Exception as error:
            entry["errors"].append(f"{type(error).__name__}: {error}")
            raise
        finally:
            entry["end_ns"] = time.monotonic_ns()
            phases[phase] = entry

    run_phase.phase_error = record_phase_error

    try:
        process, environment = _start_server(command, layout, diagnostic_root / "engine.log", routing_dir=local_routing)
        result["cuda_visible_devices"] = environment.get("CUDA_VISIBLE_DEVICES")
        _collect_requests(
            config,
            port,
            model_path,
            result,
            backgrounds,
            run_phase,
        )
        result["status"] = "succeeded"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        _shutdown_run(process, backgrounds, diagnostic_root, result)
        try:
            shutil.copytree(local_routing, routing_dir, dirs_exist_ok=True)
            observer_records, observer_errors = load_records(routing_dir)
            model_config = json.loads((model_path / "config.json").read_text())
            alignment_errors = route_alignment_errors(
                observer_records, layout["tensor_parallel_size"], model_config["num_hidden_layers"],
            )
            route_records = [row for row in observer_records if row.get("kind") == "route"]
            result.update(observer_route_record_count=len(route_records), observer_errors=observer_errors,
                          observer_alignment_errors=alignment_errors,
                          observer_files=sorted(path.name for path in routing_dir.glob("*.jsonl")),
                          observer_record_count=len(observer_records) + len(observer_errors))
            if observer_errors or alignment_errors or result.get("status") != "succeeded":
                result["status"] = "failed"
                result["observer_status"] = "incomplete"
            else:
                result["observer_status"] = "complete"
        except Exception as error:
            result["status"] = "failed"
            result["observer_status"] = "incomplete"
            result["observer_archive_error"] = f"{type(error).__name__}: {error}"
        write_json(diagnostic_root / "phase_manifest.json", _phase_manifest(phases, result))
        write_json(diagnostic_root / "run.json", result)
    return result


def _check_runtime(config: dict[str, Any], probe: dict[str, Any], device: str) -> None:
    for error in (probe.get("torch_error"), probe.get("libcuda", {}).get("error")):
        if error:
            raise RuntimeError(f"CUDA environment probe failed: {error}")
    expected = config["runtime"]
    version = probe["versions"]["vllm"] or ""
    if not version.startswith(expected["vllm_version"]):
        raise RuntimeError(f"expected vLLM {expected['vllm_version']}, observed {version!r}")
    if probe["cuda_available"] is not True or (probe["gpu_count"] or 0) < config["node_gpu_count"]:
        raise RuntimeError(f"expected {config['node_gpu_count']} CUDA-visible GPUs, probe={probe}")
    existing_worker().verify_gpu_names(probe["gpu_names"], device, config["node_gpu_count"])


def main() -> int:
    device = os.environ.get(DEVICE_ENV)
    get_gpu_device(device)
    config = load_config()
    vllm_worker = existing_worker()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_root = artifact_root(device) / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    submitter = existing_submitter()
    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "incomplete",
        "pinned_image": submitter.PINNED_IMAGE,
        "artifact_root": str(run_root),
        "layouts": {},
        "errors": [],
    }
    try:
        environment_probe = vllm_worker.probe_environment()
        summary["environment_probe"] = environment_probe
        _check_runtime(config, environment_probe, device)
        prepared_before = vllm_worker.verify_prepared_models()
        summary["prepared_inputs"] = {"before_run_models": vllm_worker.prepared_input_record(prepared_before)}
        model_path = prepared_before[config["model"]["stem"]]["directory"]
        summary["model_directory"] = str(model_path)
        for layout in config["layouts"]:
            layout_root = run_root / layout["name"]
            layout_root.mkdir(parents=True, exist_ok=False)
            layout_result: dict[str, Any] = {"layout": layout, "clean": None, "diagnostic": None, "errors": []}
            try:
                layout_result["clean"] = _clean_run(config, layout, model_path, layout_root)
                if layout_result["clean"]["status"] != "succeeded":
                    layout_result["errors"].append("clean trace run failed")
            except Exception as error:
                layout_result["errors"].append(f"clean run: {type(error).__name__}: {error}")
            try:
                layout_result["diagnostic"] = _diagnostic_run(config, layout, model_path, layout_root)
                if layout_result["diagnostic"]["status"] != "succeeded":
                    layout_result["errors"].append("diagnostic routing run failed")
            except Exception as error:
                layout_result["errors"].append(f"diagnostic run: {type(error).__name__}: {error}")
            if layout_result["errors"]:
                summary["errors"].extend(f"{layout['name']}: {message}" for message in layout_result["errors"])
            summary["layouts"][layout["name"]] = layout_result
            write_json(run_root / "summary.json", summary)
        prepared_after = vllm_worker.verify_prepared_models()
        summary["prepared_inputs"]["after_run_models"] = vllm_worker.prepared_input_record(prepared_after)
        summary["status"] = "succeeded" if not summary["errors"] else "failed"
    except Exception as error:
        summary["errors"].append(f"{type(error).__name__}: {error}")
        summary["traceback"] = traceback.format_exc()
        summary["status"] = "failed"
    finally:
        write_json(run_root / "summary.json", summary)
        print(json.dumps(summary, separators=(",", ":"), ensure_ascii=False), flush=True)
    return 0 if summary["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())

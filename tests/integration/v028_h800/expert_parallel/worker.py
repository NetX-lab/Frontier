#!/usr/bin/env python3
"""Run clean profiler and separate routing-observer cases on one 8-GPU node."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import tempfile
import time
import traceback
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


def trace_snapshot(trace_dir: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in trace_dir.rglob("*.pt.trace.json*")
        if path.is_file()
    }


def changed_traces(trace_dir: Path, before: dict[str, tuple[int, int]]) -> list[dict[str, Any]]:
    changed = []
    for name, stat in trace_snapshot(trace_dir).items():
        if before.get(name) == stat:
            continue
        path = Path(name)
        changed.append({"path": str(path.relative_to(trace_dir)), "size_bytes": stat[0]})
    return sorted(changed, key=lambda row: row["path"])


def profile_control(port: int, endpoint: str) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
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


def _collect_requests(config, port, model_path, result, backgrounds, run_phase):
    requests = config["requests"]
    for name in ("warmup", "prefill"):
        spec = requests[name]
        action = lambda spec=spec: completion_request(port, model_path, spec["prompt_tokens"], spec["max_tokens"])
        result["warmup" if name == "warmup" else "prefill_request"] = (
            action() if name == "warmup" else run_phase(name, action)
        )

    result["background_requests"] = {}
    for phase in ("mixed", "decode"):
        background = _BackgroundRequest(port, model_path, requests["background_decode"])
        backgrounds.append(background)
        result["background_requests"][phase] = background.state
        background.thread.start()
        background.wait_first_token()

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
) -> tuple[dict[str, Any], Any]:
    before = trace_snapshot(trace_dir)
    profile_control(port, "start_profile")
    start_ns = time.monotonic_ns()
    action_result: Any = None
    action_error: str | None = None
    try:
        action_result = action()
    except Exception as error:
        action_error = f"{type(error).__name__}: {error}"
    end_ns = time.monotonic_ns()
    stop_error: str | None = None
    if action_error is None:
        try:
            profile_control(port, "stop_profile")
        except Exception as error:
            stop_error = f"{type(error).__name__}: {error}"
    else:
        stop_error = "profiler stop skipped after request failure; server shutdown required"
    deadline = time.monotonic() + existing_worker().REQUEST_TIMEOUT_SECONDS
    traces = changed_traces(trace_dir, before)
    while not traces and not action_error and not stop_error and time.monotonic() < deadline:
        time.sleep(1)
        traces = changed_traces(trace_dir, before)
    collisions = sorted(seen_paths.intersection(row["path"] for row in traces))
    seen_paths.update(row["path"] for row in traces)
    entry = {
        "start_ns": start_ns,
        "end_ns": end_ns,
        "traces": [row["path"] for row in traces],
        "trace_file_count": len(traces),
        "errors": [error for error in (action_error, stop_error) if error],
        "reused_trace_paths": collisions,
    }
    if not traces:
        entry["errors"].append("vLLM wrote no new trace for this profiler window")
    if collisions:
        entry["errors"].append("trace filename was reused across profiler windows; phase attribution is unknown")
    return entry, action_result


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


def _clean_run(config, layout, model_path, run_root):
    vllm_worker = existing_worker()
    clean_root = run_root / "clean"
    trace_dir = clean_root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=False)
    port = vllm_worker.reserve_local_port()
    command = _serve_command(config, layout, model_path, port, trace_dir, diagnostic=False)
    phases = {}
    seen_paths = set()
    backgrounds = []
    process = None
    result = {"status": "incomplete", "command": command, "engine_log": str(clean_root / "engine.log"),
              "trace_directory": str(trace_dir), "phases": phases}

    def run_phase(phase, action):
        entry, value = _run_profile_phase(port, trace_dir, phase, action, seen_paths)
        entry["label_basis"] = "client request window; native step kind requires trace evidence"
        phases[phase] = entry
        if entry["errors"]:
            raise RuntimeError(f"{phase}: {'; '.join(entry['errors'])}")
        return value

    try:
        process, environment = _start_server(command, layout, clean_root / "engine.log")
        result["cuda_visible_devices"] = environment.get("CUDA_VISIBLE_DEVICES")
        _collect_requests(config, port, model_path, result, backgrounds, run_phase)
        result["status"] = "succeeded"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        _shutdown_run(process, backgrounds, clean_root, result)
        write_json(clean_root / "phase_manifest.json", {"schema_version": 1, "phases": phases})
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
              "routing_directory": str(routing_dir), "routing_local_directory": str(local_routing)}

    def run_phase(phase, action):
        start_ns = time.monotonic_ns()
        try:
            return action()
        finally:
            phases[phase] = {"start_ns": start_ns, "end_ns": time.monotonic_ns(),
                             "label_basis": "client request window; not an observed engine step kind"}

    try:
        process, environment = _start_server(command, layout, diagnostic_root / "engine.log", routing_dir=local_routing)
        result["cuda_visible_devices"] = environment.get("CUDA_VISIBLE_DEVICES")
        _collect_requests(config, port, model_path, result, backgrounds, run_phase)
        result["status"] = "succeeded"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        _shutdown_run(process, backgrounds, diagnostic_root, result)
        write_json(diagnostic_root / "phase_manifest.json", {"schema_version": 1, "phases": phases})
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
            if observer_errors or alignment_errors:
                result["status"] = "failed"
                result["observer_status"] = "incomplete"
            else:
                result["observer_status"] = "complete"
        except Exception as error:
            result["status"] = "failed"
            result["observer_status"] = "incomplete"
            result["observer_archive_error"] = f"{type(error).__name__}: {error}"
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

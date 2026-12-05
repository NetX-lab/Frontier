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
    first_token: threading.Event | None = None,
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
            if choices and first_token is not None:
                first_token.set()
            for choice in choices:
                ids = choice.get("token_ids")
                if isinstance(ids, list):
                    result["generated_token_ids"] += len(ids)
                result["stream_chunks"] += 1
            if not choices and event.get("usage"):
                result["usage"] = event["usage"]
        if first_token is not None and result["stream_chunks"] == 0:
            raise RuntimeError("completion ended without a generated-token stream chunk")
        return result
    finally:
        connection.close()


def _background_request(
    port: int,
    model_path: Path,
    request: dict[str, Any],
    first_token: threading.Event,
) -> None:
    try:
        request["result"] = completion_request(
            port,
            model_path,
            request["prompt_tokens"],
            request["max_tokens"],
            first_token,
        )
    except Exception as error:
        request["error"] = f"{type(error).__name__}: {error}"
        first_token.set()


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
    try:
        profile_control(port, "stop_profile")
    except Exception as error:
        stop_error = f"{type(error).__name__}: {error}"
    deadline = time.monotonic() + existing_worker().REQUEST_TIMEOUT_SECONDS
    traces = changed_traces(trace_dir, before)
    while not traces and time.monotonic() < deadline:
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
    diagnostic_dir: Path | None = None,
) -> tuple[subprocess.Popen[bytes], dict[str, str]]:
    vllm_worker = existing_worker()
    if shutil.which("vllm") is None:
        raise RuntimeError("The pinned image does not provide the vllm executable")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in layout["gpu_ids"])
    if diagnostic_dir is not None:
        existing_pythonpath = environment.get("PYTHONPATH", "")
        pythonpath_items = [str(TASK_DIR), str(vllm_worker.REPO_ROOT)]
        if existing_pythonpath:
            pythonpath_items.append(existing_pythonpath)
        environment["PYTHONPATH"] = os.pathsep.join(pythonpath_items)
        environment["FRONTIER_EXPERT_ROUTING_OUTPUT"] = str(diagnostic_dir / "routing")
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
    vllm_worker.wait_for_health(process, int(command[command.index("--port") + 1]))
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


def _clean_run(
    config: dict[str, Any],
    layout: dict[str, Any],
    model_path: Path,
    run_root: Path,
) -> dict[str, Any]:
    vllm_worker = existing_worker()
    clean_root = run_root / "clean"
    trace_dir = clean_root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=False)
    port = vllm_worker.reserve_local_port()
    command = _serve_command(config, layout, model_path, port, trace_dir, diagnostic=False)
    process, environment = _start_server(command, layout, clean_root / "engine.log")
    phases: dict[str, Any] = {}
    seen_paths: set[str] = set()
    result: dict[str, Any] = {
        "status": "incomplete",
        "command": command,
        "cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES"),
        "engine_log": str(clean_root / "engine.log"),
        "trace_directory": str(trace_dir),
        "phases": phases,
    }
    try:
        warmup = config["requests"]["warmup"]
        result["warmup"] = completion_request(
            port, model_path, warmup["prompt_tokens"], warmup["max_tokens"]
        )
        prefill = config["requests"]["prefill"]
        phases["prefill"], result["prefill_request"] = _run_profile_phase(
            port, trace_dir, "prefill",
            lambda: completion_request(port, model_path, prefill["prompt_tokens"], prefill["max_tokens"]),
            seen_paths,
        )

        background_spec = config["requests"]["background_decode"]
        background_state: dict[str, Any] = {
            "prompt_tokens": background_spec["prompt_tokens"],
            "max_tokens": background_spec["max_tokens"],
        }
        first_token = threading.Event()
        background_thread = threading.Thread(
            target=_background_request,
            args=(port, model_path, background_state, first_token),
            name=f"background-{layout['name']}",
            daemon=True,
        )
        background_thread.start()
        if not first_token.wait(timeout=vllm_worker.REQUEST_TIMEOUT_SECONDS):
            raise TimeoutError("background decode did not produce its first token")
        if "error" in background_state:
            raise RuntimeError(f"background decode failed: {background_state['error']}")

        mixed = config["requests"]["mixed_arrival"]
        phases["mixed"], result["mixed_request"] = _run_profile_phase(
            port, trace_dir, "mixed",
            lambda: completion_request(port, model_path, mixed["prompt_tokens"], mixed["max_tokens"]),
            seen_paths,
        )
        if not background_thread.is_alive():
            raise RuntimeError("background decode ended before the pure-decode profiler window")

        def finish_background() -> dict[str, Any]:
            background_thread.join(timeout=vllm_worker.REQUEST_TIMEOUT_SECONDS)
            if background_thread.is_alive():
                raise TimeoutError("background decode did not finish before request timeout")
            if "error" in background_state:
                raise RuntimeError(f"background decode failed: {background_state['error']}")
            return background_state.get("result", {})

        phases["decode"], result["decode_request"] = _run_profile_phase(
            port, trace_dir, "decode", finish_background, seen_paths
        )
        result["status"] = "succeeded" if all(not item["errors"] for item in phases.values()) else "failed"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()
        result["status"] = "failed"
    finally:
        result["shutdown"] = vllm_worker.stop_server(process)
        log_text = (clean_root / "engine.log").read_text(encoding="utf-8", errors="replace")
        result["engine_selection"] = vllm_worker.parse_engine_log(log_text)
        result["engine_log_tail"] = vllm_worker.tail_text(clean_root / "engine.log")
        write_json(clean_root / "phase_manifest.json", {"schema_version": 1, "phases": phases})
        write_json(clean_root / "run.json", result)
    return result


def _diagnostic_run(
    config: dict[str, Any],
    layout: dict[str, Any],
    model_path: Path,
    run_root: Path,
) -> dict[str, Any]:
    vllm_worker = existing_worker()
    diagnostic_root = run_root / "diagnostic"
    routing_dir = diagnostic_root / "routing"
    routing_dir.mkdir(parents=True, exist_ok=False)
    port = vllm_worker.reserve_local_port()
    command = _serve_command(config, layout, model_path, port, None, diagnostic=True)
    process, environment = _start_server(
        command,
        layout,
        diagnostic_root / "engine.log",
        diagnostic_dir=diagnostic_root,
    )
    phases: dict[str, Any] = {}
    result: dict[str, Any] = {
        "status": "incomplete",
        "command": command,
        "cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES"),
        "engine_log": str(diagnostic_root / "engine.log"),
        "routing_directory": str(routing_dir),
    }
    try:
        warmup = config["requests"]["warmup"]
        result["warmup"] = completion_request(port, model_path, warmup["prompt_tokens"], warmup["max_tokens"])

        prefill = config["requests"]["prefill"]
        start_ns = time.monotonic_ns()
        result["prefill_request"] = completion_request(port, model_path, prefill["prompt_tokens"], prefill["max_tokens"])
        phases["prefill"] = {"start_ns": start_ns, "end_ns": time.monotonic_ns()}

        background_spec = config["requests"]["background_decode"]
        background_state: dict[str, Any] = {
            "prompt_tokens": background_spec["prompt_tokens"],
            "max_tokens": background_spec["max_tokens"],
        }
        first_token = threading.Event()
        background_thread = threading.Thread(
            target=_background_request,
            args=(port, model_path, background_state, first_token),
            name=f"diagnostic-background-{layout['name']}",
            daemon=True,
        )
        background_thread.start()
        if not first_token.wait(timeout=vllm_worker.REQUEST_TIMEOUT_SECONDS):
            raise TimeoutError("diagnostic background decode did not produce its first token")
        if "error" in background_state:
            raise RuntimeError(f"diagnostic background decode failed: {background_state['error']}")

        mixed = config["requests"]["mixed_arrival"]
        start_ns = time.monotonic_ns()
        result["mixed_request"] = completion_request(port, model_path, mixed["prompt_tokens"], mixed["max_tokens"])
        phases["mixed"] = {"start_ns": start_ns, "end_ns": time.monotonic_ns()}
        if not background_thread.is_alive():
            raise RuntimeError("diagnostic background decode ended before its pure-decode window")
        start_ns = time.monotonic_ns()
        background_thread.join(timeout=vllm_worker.REQUEST_TIMEOUT_SECONDS)
        if background_thread.is_alive():
            raise TimeoutError("diagnostic background decode did not finish before request timeout")
        if "error" in background_state:
            raise RuntimeError(f"diagnostic background decode failed: {background_state['error']}")
        phases["decode"] = {"start_ns": start_ns, "end_ns": time.monotonic_ns()}
        result["decode_request"] = background_state.get("result")
        result["status"] = "succeeded"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()
        result["status"] = "failed"
    finally:
        result["shutdown"] = vllm_worker.stop_server(process)
        log_text = (diagnostic_root / "engine.log").read_text(encoding="utf-8", errors="replace")
        result["engine_selection"] = vllm_worker.parse_engine_log(log_text)
        result["engine_log_tail"] = vllm_worker.tail_text(diagnostic_root / "engine.log")
        write_json(diagnostic_root / "phase_manifest.json", {"schema_version": 1, "phases": phases})
        from routing import load_records
        observer_records, observer_errors = load_records(routing_dir)
        route_records = [row for row in observer_records if row.get("kind") == "route"]
        result["observer_route_record_count"] = len(route_records)
        result["observer_errors"] = observer_errors
        if not route_records:
            result["status"] = "failed"
            result["error"] = "routing observer produced no selected-expert records"
        elif observer_errors:
            result["status"] = "failed"
            result["error"] = "routing observer recorded errors; diagnostic evidence is incomplete"
        observer_files = sorted(str(path.name) for path in routing_dir.glob("*.jsonl"))
        result["observer_files"] = observer_files
        result["observer_record_count"] = sum(
            len(path.read_text(encoding="utf-8", errors="replace").splitlines())
            for path in routing_dir.glob("*.jsonl")
        )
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

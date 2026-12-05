#!/usr/bin/env python3
"""Run the Ticket 01 native vLLM load probes inside the pinned image."""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import http.client
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[3]
GPU_DEVICE_MODULE_DIR = REPO_ROOT / "tests" / "fixtures"
if str(GPU_DEVICE_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(GPU_DEVICE_MODULE_DIR))

from v028_gpu_devices import DEVICE_ENV, SUPPORTED_GPU_DEVICES, get_gpu_device
from parse_engine_log import parse_engine_log
from prepared_inputs import PREPARED_ROOT, verify_prepared_models
from vllm_worker_probe import RECEIPT_ENV, validate_lm_head_receipts, validate_initialization_receipts


TASK_ROOT = Path(__file__).resolve().parent
UPSTREAM_MANIFEST = TASK_ROOT / "upstream" / "files_manifest.json"
WORKER_SUMMARY_ROOT = REPO_ROOT / "cache" / "v028_h800_t01" / "worker-summaries"
WORKER_SUMMARY_ENV = "T01_WORKER_SUMMARY_PATH"
REQUESTED_OUTPUT_TOKENS = 16
STARTUP_TIMEOUT_SECONDS = 900
SHUTDOWN_TIMEOUT_SECONDS = 90
REQUEST_TIMEOUT_SECONDS = 180


def loaded_cuda_library_path() -> dict[str, Any]:
    """Record the driver mapped by the loader, without changing its search path."""
    library = None
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libcuda.so."):
            library = Path(fields[5])
            break
    return {
        "selected_directory": str(library.parent) if library else None,
        "libcuda_path": str(library) if library else None,
        "libcuda_realpath": str(library) if library else None,
    }


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def cuda_driver_api_version() -> tuple[int | None, str | None]:
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cuda.cuDriverGetVersion.restype = ctypes.c_int
        version = ctypes.c_int()
        result = cuda.cuDriverGetVersion(ctypes.byref(version))
        if result != 0:
            return None, f"cuDriverGetVersion returned CUDA error {result}"
        return version.value, None
    except OSError as exc:
        return None, str(exc)


def probe_environment() -> dict[str, Any]:
    versions = {
        "vllm": package_version("vllm"),
        "torch": package_version("torch"),
        "triton": package_version("triton"),
        "flashinfer_python": package_version("flashinfer-python") or package_version("flashinfer"),
    }
    driver_api, driver_error = cuda_driver_api_version()
    probe: dict[str, Any] = {
        "python": sys.version.split()[0],
        "hostname": socket.gethostname(),
        "platform_node_name": os.environ.get("NODE_NAME"),
        "versions": versions,
        "libcuda": {"cuda_driver_api_version": driver_api, "error": driver_error},
        "cuda_available": None,
        "gpu_count": None,
        "gpu_names": [],
        "torch_cuda_version": None,
        "torch_error": None,
        "nvidia_smi_driver_version": None,
    }
    try:
        import torch

        probe["cuda_available"] = bool(torch.cuda.is_available())
        probe["gpu_count"] = int(torch.cuda.device_count())
        probe["gpu_names"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        probe["torch_cuda_version"] = torch.version.cuda
    except Exception as exc:  # The error is retained as evidence for the worker log.
        probe["torch_error"] = f"{type(exc).__name__}: {exc}"
    probe["libcuda"].update(loaded_cuda_library_path())
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        if result.returncode == 0:
            probe["nvidia_smi_driver_version"] = sorted(set(result.stdout.splitlines()))
        else:
            probe["nvidia_smi_error"] = result.stderr.strip()[:1000]
    else:
        probe["nvidia_smi_note"] = "nvidia-smi is not installed in this image; libcuda API and torch CUDA data are recorded."
    return probe


def reserve_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def wait_for_health(process: subprocess.Popen[bytes], port: int) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    last_error = "health endpoint has not answered"
    while time.monotonic() < deadline:
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(f"vllm serve exited before health check with status {returncode}")
        connection = None
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            connection.request("GET", "/health")
            response = connection.getresponse()
            response.read()
            if response.status == 200:
                return
            last_error = f"health returned HTTP {response.status}"
        except OSError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        finally:
            if connection is not None:
                connection.close()
        time.sleep(2)
    raise TimeoutError(f"vLLM health timed out after {STARTUP_TIMEOUT_SECONDS}s: {last_error}")


def completion_request(port: int, model_path: Path) -> dict[str, Any]:
    payload = {
        "model": str(model_path),
        "prompt": list(range(512)),
        "max_tokens": REQUESTED_OUTPUT_TOKENS,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    result: dict[str, Any] = {
        "http_status": None,
        "stream_chunks_received": 0,
        "tokens_received": None,
        "tokens_requested": REQUESTED_OUTPUT_TOKENS,
        "token_count_source": None,
        "error": None,
    }
    token_id_count = 0
    saw_token_ids = False
    completion_usage = None
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=REQUEST_TIMEOUT_SECONDS)
    try:
        connection.request(
            "POST",
            "/v1/completions",
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = connection.getresponse()
        result["http_status"] = response.status
        if response.status != 200:
            result["error"] = response.read(8192).decode("utf-8", errors="replace")
            return result
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            event_data = line[len("data:"):].strip()
            if event_data == "[DONE]":
                break
            try:
                event = json.loads(event_data)
            except json.JSONDecodeError as exc:
                result["error"] = f"Invalid SSE JSON: {exc}"
                continue
            if event.get("error"):
                result["error"] = event["error"]
            usage = event.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                completion_usage = usage["completion_tokens"]
            for choice in event.get("choices") or []:
                result["stream_chunks_received"] += 1
                token_ids = choice.get("token_ids")
                if isinstance(token_ids, list):
                    saw_token_ids = True
                    token_id_count += len(token_ids)
                logprob_tokens = (choice.get("logprobs") or {}).get("tokens")
                if not saw_token_ids and isinstance(logprob_tokens, list):
                    token_id_count += len(logprob_tokens)
                    saw_token_ids = True
        if saw_token_ids:
            result["tokens_received"] = token_id_count
            result["token_count_source"] = "streamed choice token_ids or logprobs.tokens"
        elif completion_usage is not None:
            result["tokens_received"] = completion_usage
            result["token_count_source"] = "stream_options.include_usage completion_tokens"
        else:
            result["error"] = result["error"] or "Stream ended without observable generated token IDs or usage count"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        connection.close()
    return result


def stop_server(process: subprocess.Popen[bytes]) -> dict[str, Any]:
    running_at_shutdown = process.poll() is None
    if not running_at_shutdown:
        return {
            "server_running_at_shutdown": False,
            "shutdown_clean": False,
            "shutdown_signal": None,
            "exit_status": process.returncode,
        }
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS)
        return {
            "server_running_at_shutdown": True,
            "shutdown_clean": process.returncode == 0,
            "shutdown_signal": "SIGINT",
            "exit_status": process.returncode,
        }
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
            return {
                "server_running_at_shutdown": True,
                "shutdown_clean": False,
                "shutdown_signal": "SIGTERM after SIGINT timeout",
                "exit_status": process.returncode,
            }
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
            return {
                "server_running_at_shutdown": True,
                "shutdown_clean": False,
                "shutdown_signal": "SIGKILL after graceful shutdown timeout",
                "exit_status": process.returncode,
            }
    except ProcessLookupError:
        return {
            "server_running_at_shutdown": True,
            "shutdown_clean": False,
            "shutdown_signal": "process exited during shutdown",
            "exit_status": process.poll(),
        }


def evaluate_case(request: dict[str, Any], shutdown: dict[str, Any]) -> dict[str, Any]:
    """Apply the native request and graceful-shutdown acceptance conditions."""
    errors = []
    if shutdown.get("server_running_at_shutdown") is not True:
        errors.append("server was not running when shutdown began")
    if shutdown.get("shutdown_clean") is not True:
        errors.append("server shutdown was not clean")
    if request.get("http_status") != 200:
        errors.append(f"completion request returned HTTP {request.get('http_status')}, expected 200")
    requested = request.get("tokens_requested")
    received = request.get("tokens_received")
    if not isinstance(requested, int) or received != requested:
        errors.append(f"completion returned {received} tokens, expected {requested}")
    if request.get("error"):
        errors.append(f"completion request error: {request['error']}")
    return {"status": "succeeded" if not errors else "failed", "errors": errors}


def read_lm_head_evidence(
    receipt_directory: Path, expected_vocab_size: int, expected_tp_size: int
) -> dict[str, Any]:
    receipts = []
    errors = []
    for receipt_path in sorted(receipt_directory.glob("tp-*-pid-*.json")):
        try:
            receipts.append(json.loads(receipt_path.read_text()))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"could not read LM-head receipt {receipt_path}: {type(exc).__name__}: {exc}")
    validation = validate_lm_head_receipts(receipts, expected_vocab_size, expected_tp_size)
    if errors:
        validation["errors"] = errors + validation["errors"]
        validation["status"] = "failed"
    validation["receipt_directory"] = str(receipt_directory)
    validation["raw_receipts"] = receipts
    return validation


def read_initialization_evidence(receipt_directory: Path, expected_tp_size: int) -> dict[str, Any]:
    receipts = []
    errors = []
    for path in sorted(receipt_directory.glob("initialized-tp-*-pid-*.json")):
        try:
            receipts.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"could not read initialization receipt {path}: {type(exc).__name__}: {exc}")
    validation = validate_initialization_receipts(receipts, expected_tp_size)
    if errors:
        validation["errors"] = errors + validation["errors"]
        validation["status"] = "failed"
    return validation


def run_case(
    stem: str,
    layout: dict[str, Any],
    model_path: Path,
    skip_tokenizer_init: bool,
    log_path: Path,
    lm_head_receipt_dir: Path | None = None,
    expected_vocab_size: int | None = None,
) -> dict[str, Any]:
    port = reserve_local_port()
    command = [
        "vllm",
        "serve",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(layout["tensor_parallel_size"]),
        "--load-format",
        "dummy",
        "--no-enable-prefix-caching",
        "--max-model-len",
        "8192",
    ]
    if layout.get("enable_expert_parallel"):
        command.append("--enable-expert-parallel")
    if skip_tokenizer_init:
        command.append("--skip-tokenizer-init")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = layout["cuda_visible_devices"]
    if lm_head_receipt_dir is not None:
        lm_head_receipt_dir.mkdir(parents=True, exist_ok=True)
        environment[RECEIPT_ENV] = str(lm_head_receipt_dir)
        extra_python_paths = (str(TASK_ROOT / "vllm_diagnostics"), str(TASK_ROOT), str(REPO_ROOT))
        environment["PYTHONPATH"] = os.pathsep.join(
            (*extra_python_paths, environment.get("PYTHONPATH", ""))
        ).rstrip(os.pathsep)
    if shutil.which("vllm") is None:
        raise RuntimeError("The pinned image does not provide the vllm executable")

    with log_path.open("wb") as log_stream:
        process = subprocess.Popen(
            command,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
    result: dict[str, Any] = {
        "skip_tokenizer_init": skip_tokenizer_init,
        "command": command,
        "cuda_visible_devices": environment["CUDA_VISIBLE_DEVICES"],
        "server_log": str(log_path),
        "health": "not checked",
        "request": None,
    }
    try:
        wait_for_health(process, port)
        result["health"] = "HTTP 200"
        result["request"] = completion_request(port, model_path)
    except Exception as exc:
        result["health"] = "failed"
        result["request"] = {"http_status": None, "stream_chunks_received": 0, "tokens_received": None, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutdown = stop_server(process)
        result.update(shutdown)
    result["engine_selection"] = parse_engine_log(log_path.read_text(errors="replace"))
    verdict = evaluate_case(result["request"], shutdown)
    result["status"] = verdict["status"]
    result["errors"] = verdict["errors"]
    if lm_head_receipt_dir is not None and expected_vocab_size is not None:
        result["lm_head_evidence"] = read_lm_head_evidence(
            lm_head_receipt_dir,
            expected_vocab_size,
            layout["tensor_parallel_size"],
        )
        initialized = read_initialization_evidence(
            lm_head_receipt_dir, layout["tensor_parallel_size"])
        result["initialization_evidence"] = initialized
        if initialized["status"] != "verified":
            result["errors"].extend(initialized["errors"])
            result["status"] = "failed"
    return result


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_shared_summary(path: Path, summary: dict[str, Any]) -> None:
    resolved_path = path.resolve()
    repo_root = REPO_ROOT.resolve()
    prepared_root = PREPARED_ROOT.resolve()
    if not resolved_path.is_relative_to(repo_root):
        raise RuntimeError(f"Worker summary path is outside the mounted worktree: {resolved_path}")
    if resolved_path == prepared_root or prepared_root in resolved_path.parents:
        raise RuntimeError(f"Worker summary path must be outside prepared model directories: {resolved_path}")
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = resolved_path.with_name(resolved_path.name + f".tmp-{os.getpid()}")
    write_json(temporary_path, summary)
    os.replace(temporary_path, resolved_path)


def prepared_input_record(prepared: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        stem: {
            "directory": str(model["directory"]),
            "files": [
                {"name": filename, "sha256": expected_hash}
                for filename, expected_hash in model["expected"]["files"].items()
            ],
        }
        for stem, model in prepared.items()
    }


def tail_text(path: Path, lines: int = 50) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def verify_gpu_names(gpu_names: list[str], device: str, gpu_count: int) -> None:
    expected = get_gpu_device(device)["gpu_name_substring"]
    if len(gpu_names) < gpu_count:
        raise RuntimeError(f"Expected {gpu_count} observed {expected} GPU names, got {gpu_names}")
    wrong_names = [
        (index, name)
        for index, name in enumerate(gpu_names[:gpu_count])
        if expected not in name
    ]
    if wrong_names:
        raise RuntimeError(
            f"Expected {expected} GPUs in device slots 0-{gpu_count - 1}, "
            f"observed {wrong_names}"
        )


def main() -> int:
    device = os.environ.get(DEVICE_ENV)
    selected_device = get_gpu_device(device)
    runs_root = Path(selected_device["artifact_root"]) / "t01"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    temporary_run = runs_root / f".{run_id}.tmp"
    final_run = runs_root / run_id
    summary_path = Path(os.environ.get(WORKER_SUMMARY_ENV, WORKER_SUMMARY_ROOT / f"{run_id}.json"))
    summary: dict[str, Any] = {
        "run_id": run_id,
        "device": device,
        "artifact_root": selected_device["artifact_root"],
        "status": "incomplete",
        "models": {},
        "errors": [],
    }
    try:
        temporary_run.mkdir(parents=True, exist_ok=False)
        prepared_before = verify_prepared_models()
        summary["prepared_inputs"] = {
            "status": "verified_before_run",
            "root": str(PREPARED_ROOT),
            "models": prepared_input_record(prepared_before),
        }

        environment_probe = probe_environment()
        for error in (environment_probe.get("torch_error"), environment_probe["libcuda"].get("error")):
            if error:
                summary["errors"].append(f"CUDA environment probe failed: {error}")
        write_json(temporary_run / "environment_probe.json", environment_probe)
        if environment_probe["versions"]["vllm"] is None or not environment_probe["versions"]["vllm"].startswith("0.28.0"):
            summary["errors"].append(f"Expected vLLM 0.28.0, observed {environment_probe['versions']['vllm']}")
        if not environment_probe["cuda_available"] or (environment_probe["gpu_count"] or 0) < 2:
            summary["errors"].append(f"Expected at least two CUDA-visible GPUs, probe={environment_probe}")
        try:
            verify_gpu_names(environment_probe["gpu_names"], device, 2)
        except RuntimeError as error:
            summary["errors"].append(f"{error}; observed {environment_probe['gpu_names']}")

        manifest = json.loads(UPSTREAM_MANIFEST.read_text())
        layouts = {
            "llama3.1-8b": {
                "output_name": "llama_tp1",
                "tensor_parallel_size": 1,
                "enable_expert_parallel": False,
                "cuda_visible_devices": "0",
            },
            "qwen3-a3b-30b-moe": {
                "output_name": "qwen3_tp2_ep2",
                "tensor_parallel_size": 2,
                "enable_expert_parallel": True,
                "cuda_visible_devices": "0,1",
            },
        }
        environment_ready = not summary["errors"]
        for stem, layout in layouts.items():
            model = manifest["models"][stem]
            model_path = prepared_before[stem]["directory"]
            model_config = json.loads((REPO_ROOT / model["frontier_config"]).read_text())
            expected_vocab_size = int(model_config["vocab_size"])
            layout_result: dict[str, Any] = {
                "model": stem,
                "tensor_parallel_size": layout["tensor_parallel_size"],
                "expert_parallel_size": layout["tensor_parallel_size"] if layout["enable_expert_parallel"] else 1,
                "enable_expert_parallel": layout["enable_expert_parallel"],
                "model_directory": str(model_path),
                "runs": [],
            }
            if environment_ready:
                for skip_tokenizer_init in (False, True):
                    suffix = "skip_tokenizer_init_on" if skip_tokenizer_init else "skip_tokenizer_init_off"
                    log_path = temporary_run / "logs" / f"{layout['output_name']}_{suffix}.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    receipt_dir = temporary_run / "evidence" / f"{layout['output_name']}_{suffix}" / "lm_head"
                    case_result = run_case(
                        stem,
                        layout,
                        model_path,
                        skip_tokenizer_init,
                        log_path,
                        receipt_dir,
                        expected_vocab_size,
                    )
                    case_result["server_log"] = str(log_path.relative_to(temporary_run))
                    if case_result["status"] != "succeeded":
                        summary["errors"].extend(
                            f"{stem}/{suffix}: {error}" for error in case_result["errors"]
                        )
                    lm_head_evidence = case_result.get("lm_head_evidence")
                    if not lm_head_evidence or lm_head_evidence["status"] != "verified":
                        errors = (lm_head_evidence or {}).get("errors") or ["LM-head evidence was not collected"]
                        summary["errors"].extend(
                            f"{stem}/{suffix}: {error}" for error in errors
                        )
                    layout_result["runs"].append(case_result)
            else:
                layout_result["status"] = "not run because environment probe did not match the selected device"
            layout_output = temporary_run / layout["output_name"]
            layout_output.mkdir(parents=True, exist_ok=True)
            write_json(layout_output / "engine_selection.json", layout_result)
            model_status = "succeeded" if environment_ready and all(
                run.get("status") == "succeeded"
                and (run.get("lm_head_evidence") or {}).get("status") == "verified"
                for run in layout_result["runs"]
            ) else "failed"
            summary["models"][stem] = {
                "status": model_status,
                "layout": layout["output_name"],
                "model_directory": str(model_path),
                "tensor_parallel_size": layout["tensor_parallel_size"],
                "expected_unpadded_vocabulary_size_from_bound_config": expected_vocab_size,
                "runs": len(layout_result["runs"]),
            }

        prepared_after = verify_prepared_models()
        summary["prepared_inputs"]["status"] = "verified_before_and_after_run"
        summary["prepared_inputs"]["after_run_models"] = prepared_input_record(prepared_after)

        summary["status"] = "succeeded" if not summary["errors"] else "failed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["errors"].append(f"{type(exc).__name__}: {exc}")
        try:
            (temporary_run / "worker_error.txt").write_text(traceback.format_exc())
        except OSError:
            pass
    finally:
        if "prepared_inputs" in summary and "after_run_models" not in summary["prepared_inputs"]:
            try:
                prepared_after = verify_prepared_models()
                summary["prepared_inputs"]["after_run_models"] = prepared_input_record(prepared_after)
                summary["prepared_inputs"]["status"] = "verified_before_and_after_run"
            except Exception as exc:
                summary["prepared_inputs"]["status"] = "failed_after_run"
                summary["errors"].append(
                    f"Prepared input verification after the run failed: {type(exc).__name__}: {exc}"
                )
        summary["status"] = "succeeded" if not summary["errors"] else "failed"
        summary["output_directory"] = str(final_run)
        try:
            write_json(temporary_run / "summary.json", summary)
            os.rename(temporary_run, final_run)
        except Exception as exc:
            summary["status"] = "failed"
            summary["errors"].append(f"Could not finalize cloud run artifacts: {type(exc).__name__}: {exc}")
        summary["worker_summary_path"] = str(summary_path)
        try:
            write_shared_summary(summary_path, summary)
        except Exception as exc:
            summary["status"] = "failed"
            summary["errors"].append(
                f"Could not write submitter-readable worker summary: {type(exc).__name__}: {exc}"
            )
            print(
                "T01_WORKER_SUMMARY_WRITE_ERROR "
                + f"{type(exc).__name__}: {exc}",
                flush=True,
            )
        else:
            print(f"T01_WORKER_SUMMARY {summary_path}", flush=True)
        print(json.dumps(summary, separators=(",", ":"), ensure_ascii=False), flush=True)
    return 0 if summary["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())

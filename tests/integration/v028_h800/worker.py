#!/usr/bin/env python3
"""Run the Ticket 01 native vLLM load probes inside the pinned H800 image."""

from __future__ import annotations

import ctypes
import ctypes.util
from datetime import datetime, timezone
import hashlib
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

from parse_engine_log import parse_engine_log


REPO_ROOT = Path(__file__).resolve().parents[3]
TASK_ROOT = Path(__file__).resolve().parent
UPSTREAM_MANIFEST = TASK_ROOT / "upstream" / "files_manifest.json"
CLOUD_ROOT = Path("/mnt/codesign-exp/ycfeng")
ARTIFACT_ROOT = CLOUD_ROOT / "frontier_v028_h800"
MODEL_ROOT = ARTIFACT_ROOT / "models"
RUNS_ROOT = ARTIFACT_ROOT / "t01"
REQUIRED_TOKENIZER_FILES = ("generation_config.json", "tokenizer.json", "tokenizer_config.json")
STARTUP_TIMEOUT_SECONDS = 900
SHUTDOWN_TIMEOUT_SECONDS = 90
REQUEST_TIMEOUT_SECONDS = 180


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_cuda_library_path() -> dict[str, Any]:
    """Apply the image's libcuda loader-path fix before importing torch."""
    candidates = ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu")
    selected = None
    for directory in candidates:
        if (Path(directory) / "libcuda.so.1").exists():
            selected = directory
            current = os.environ.get("LD_LIBRARY_PATH", "")
            if directory not in current.split(":"):
                os.environ["LD_LIBRARY_PATH"] = f"{directory}:{current}" if current else directory
            break
    return {
        "selected_directory": selected,
        "libcuda_path": str(Path(selected, "libcuda.so.1")) if selected else None,
        "libcuda_realpath": os.path.realpath(str(Path(selected, "libcuda.so.1"))) if selected else None,
    }


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def cuda_driver_api_version() -> tuple[int | None, str | None]:
    library = ctypes.util.find_library("cuda") or "libcuda.so.1"
    try:
        cuda = ctypes.CDLL(library)
        version = ctypes.c_int()
        result = cuda.cuDriverGetVersion(ctypes.byref(version))
        if result != 0:
            return None, f"cuDriverGetVersion returned CUDA error {result}"
        return version.value, None
    except OSError as exc:
        return None, str(exc)


def probe_environment(cuda_path: dict[str, Any]) -> dict[str, Any]:
    versions = {
        "vllm": package_version("vllm"),
        "torch": package_version("torch"),
        "triton": package_version("triton"),
        "flashinfer_python": package_version("flashinfer-python") or package_version("flashinfer"),
    }
    driver_api, driver_error = cuda_driver_api_version()
    probe: dict[str, Any] = {
        "python": sys.version.split()[0],
        "versions": versions,
        "libcuda": {**cuda_path, "cuda_driver_api_version": driver_api, "error": driver_error},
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


def expected_model_manifest(model: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    files = model.get("files", {})
    required = set(REQUIRED_TOKENIZER_FILES)
    missing = [name for name in sorted(required) if files.get(name, {}).get("http_status") != 200 or not files.get(name, {}).get("sha256")]
    if missing:
        raise RuntimeError(f"Pinned upstream files are unavailable: {', '.join(missing)}")

    frontier_config = REPO_ROOT / model["frontier_config"]
    expected_config_hash = model.get("frontier_config_sha256")
    if not expected_config_hash or sha256_file(frontier_config) != expected_config_hash:
        raise RuntimeError(f"Checked-in model config no longer matches collected manifest: {frontier_config}")

    expected_files: dict[str, str] = {"config.json": expected_config_hash}
    download_paths: dict[str, str] = {}
    for filename in model.get("download_files", []):
        record = files[filename]
        if record.get("http_status") != 200 or not record.get("sha256"):
            if filename == "special_tokens_map.json":
                continue
            raise RuntimeError(f"Pinned upstream file is unavailable: {filename}")
        expected_files[filename] = record["sha256"]
        download_paths[filename] = record["url"]
    special_tokens = files.get("special_tokens_map.json", {})
    if special_tokens.get("attempts") and special_tokens.get("http_status") != 200:
        raise RuntimeError("special_tokens_map.json exists upstream but could not be downloaded and verified")

    manifest = {
        "schema_version": 1,
        "repo_id": model["repo_id"],
        "revision": model["revision"],
        "files": dict(sorted(expected_files.items())),
    }
    return manifest, download_paths


def verify_model_directory(path: Path, expected: dict[str, Any]) -> None:
    for filename, expected_hash in expected["files"].items():
        candidate = path / filename
        if not candidate.is_file():
            raise RuntimeError(f"Published model directory lacks {filename}: {path}")
        actual = sha256_file(candidate)
        if actual != expected_hash:
            raise RuntimeError(f"Published model file changed: {candidate} expected {expected_hash}, observed {actual}")


def fetch_pinned_file(url: str, destination: Path, expected_hash: str) -> None:
    command = [
        "curl",
        "--noproxy",
        "*",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--max-time",
        "300",
        "--output",
        str(destination),
        "--write-out",
        "%{http_code}\n%{size_download}\n",
        url,
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    lines = result.stdout.splitlines()
    status = int(lines[0]) if lines and lines[0].isdigit() else None
    if result.returncode != 0 or status != 200:
        raise RuntimeError(
            f"Download failed for {url}: HTTP {status}, curl exit {result.returncode}; {result.stderr.strip()}"
        )
    actual_hash = sha256_file(destination)
    if actual_hash != expected_hash:
        raise RuntimeError(f"SHA-256 mismatch for {url}: expected {expected_hash}, observed {actual_hash}")


def prepare_model(stem: str, model: dict[str, Any]) -> Path:
    expected, download_paths = expected_model_manifest(model)
    final_path = MODEL_ROOT / stem
    manifest_path = final_path / "MANIFEST.sha256.json"
    if final_path.exists():
        if not manifest_path.is_file():
            raise RuntimeError(f"Existing model directory has no manifest; refusing to edit it: {final_path}")
        existing = json.loads(manifest_path.read_text())
        if existing != expected:
            raise RuntimeError(f"Existing model directory has a different manifest; refusing to edit it: {final_path}")
        verify_model_directory(final_path, expected)
        return final_path

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_ROOT / f".{stem}.tmp-{os.getpid()}-{uuid4().hex}"
    temporary_path.mkdir(exist_ok=False)
    source_config = REPO_ROOT / model["frontier_config"]
    shutil.copyfile(source_config, temporary_path / "config.json")
    for filename, source_url in download_paths.items():
        fetch_pinned_file(source_url, temporary_path / filename, model["files"][filename]["sha256"])
    (temporary_path / "MANIFEST.sha256.json").write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n")
    verify_model_directory(temporary_path, expected)
    os.rename(temporary_path, final_path)
    return final_path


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
        "max_tokens": 16,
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
    if process.poll() is not None:
        return {"shutdown_clean": True, "shutdown_signal": None, "exit_status": process.returncode}
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS)
        return {"shutdown_clean": True, "shutdown_signal": "SIGINT", "exit_status": process.returncode}
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
            return {"shutdown_clean": False, "shutdown_signal": "SIGTERM after SIGINT timeout", "exit_status": process.returncode}
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
            return {"shutdown_clean": False, "shutdown_signal": "SIGKILL after graceful shutdown timeout", "exit_status": process.returncode}
    except ProcessLookupError:
        return {"shutdown_clean": process.poll() is not None, "shutdown_signal": "process exited during shutdown", "exit_status": process.poll()}


def run_case(
    stem: str,
    layout: dict[str, Any],
    model_path: Path,
    skip_tokenizer_init: bool,
    log_path: Path,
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
        result.update(stop_server(process))
    result["engine_selection"] = parse_engine_log(log_path.read_text(errors="replace"))
    if result["request"].get("error"):
        result["error"] = result["request"]["error"]
    return result


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def tail_text(path: Path, lines: int = 50) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def main() -> int:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    temporary_run = RUNS_ROOT / f".{run_id}.tmp"
    final_run = RUNS_ROOT / run_id
    summary: dict[str, Any] = {"run_id": run_id, "status": "incomplete", "models": {}, "errors": []}
    temporary_run.mkdir(parents=True, exist_ok=False)
    try:
        cuda_path = configure_cuda_library_path()
        environment_probe = probe_environment(cuda_path)
        write_json(temporary_run / "environment_probe.json", environment_probe)
        if environment_probe["versions"]["vllm"] is None or not environment_probe["versions"]["vllm"].startswith("0.28.0"):
            summary["errors"].append(f"Expected vLLM 0.28.0, observed {environment_probe['versions']['vllm']}")
        if not environment_probe["cuda_available"] or (environment_probe["gpu_count"] or 0) < 2:
            summary["errors"].append(f"Expected at least two CUDA-visible GPUs, probe={environment_probe}")
        if not all("H800" in name for name in environment_probe["gpu_names"][:2]):
            summary["errors"].append(f"Expected H800 GPUs in device slots 0-1, observed {environment_probe['gpu_names']}")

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
        ready_models: dict[str, tuple[dict[str, Any], Path]] = {}
        for stem, layout in layouts.items():
            model = manifest["models"].get(stem)
            if not model or not model.get("revision"):
                message = f"No pinned upstream manifest is available for {stem}; model was skipped"
                summary["models"][stem] = {"status": "skipped", "error": message}
                summary["errors"].append(message)
                continue
            try:
                model_path = prepare_model(stem, model)
                ready_models[stem] = (layout, model_path)
                summary["models"][stem] = {"status": "prepared", "model_directory": str(model_path)}
            except Exception as exc:
                message = f"{stem}: {type(exc).__name__}: {exc}"
                summary["models"][stem] = {"status": "failed", "error": message}
                summary["errors"].append(message)

        environment_ready = not any(
            item.startswith("Expected vLLM") or item.startswith("Expected at least two") or item.startswith("Expected H800")
            for item in summary["errors"]
        )
        for stem, (layout, model_path) in ready_models.items():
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
                    case_result = run_case(stem, layout, model_path, skip_tokenizer_init, log_path)
                    case_result["server_log"] = str(log_path.relative_to(temporary_run))
                    if case_result.get("error"):
                        summary["errors"].append(f"{stem}/{suffix}: {case_result['error']}")
                    layout_result["runs"].append(case_result)
            else:
                layout_result["status"] = "not run because environment probe did not match the pinned H800 image"
            layout_output = temporary_run / layout["output_name"]
            layout_output.mkdir(parents=True, exist_ok=True)
            write_json(layout_output / "engine_selection.json", layout_result)
            summary["models"][stem].update({"layout": layout["output_name"], "runs": len(layout_result["runs"])})

        summary["status"] = "succeeded" if not summary["errors"] else "failed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["errors"].append(f"{type(exc).__name__}: {exc}")
        (temporary_run / "worker_error.txt").write_text(traceback.format_exc())
    finally:
        summary["output_directory"] = str(final_run)
        write_json(temporary_run / "summary.json", summary)
        os.rename(temporary_run, final_run)
        print(json.dumps(summary, separators=(",", ":"), ensure_ascii=False), flush=True)
    return 0 if summary["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())

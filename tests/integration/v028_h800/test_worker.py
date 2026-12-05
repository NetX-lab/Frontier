from __future__ import annotations

import ctypes
import os
import sys
import types
from pathlib import Path
import textwrap

import pytest

import worker


FAKE_VLLM = r'''#!/usr/bin/env python3
import json
import os
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

mode = os.environ["T01_FAKE_VLLM_MODE"]
if mode == "early_exit":
    raise SystemExit(23)
port = int(sys.argv[sys.argv.index("--port") + 1])
token_count = int(os.environ.get("T01_FAKE_TOKEN_COUNT", "16"))

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for token in range(token_count):
            event = {"choices": [{"token_ids": [token]}]}
            self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
        if mode != "exit_after_response":
            self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        if mode == "exit_after_response":
            os._exit(0)

    def log_message(self, format, *args):
        pass

server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
server.daemon_threads = True

def stop_cleanly(signum, frame):
    raise SystemExit(0 if mode == "clean" or mode == "short_tokens" else 9)

signal.signal(signal.SIGINT, stop_cleanly)
try:
    server.serve_forever()
finally:
    server.server_close()
'''


@pytest.fixture
def fake_vllm_path(tmp_path: Path, monkeypatch) -> Path:
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    executable = binary_dir / "vllm"
    executable.write_text(textwrap.dedent(FAKE_VLLM))
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary_dir}{os.pathsep}{os.environ['PATH']}")
    return executable


def run_fake_case(tmp_path: Path, mode: str, token_count: int = 16, **evidence_args):
    log_path = tmp_path / f"{mode}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["T01_FAKE_VLLM_MODE"] = mode
    os.environ["T01_FAKE_TOKEN_COUNT"] = str(token_count)
    return worker.run_case(
        "fixture",
        {"tensor_parallel_size": 1, "cuda_visible_devices": "0"},
        tmp_path / "model",
        False,
        log_path,
        **evidence_args,
    )


def test_fake_server_early_exit_fails_case(fake_vllm_path, tmp_path, monkeypatch):
    monkeypatch.setenv("T01_FAKE_VLLM_MODE", "early_exit")
    monkeypatch.setenv("T01_FAKE_TOKEN_COUNT", "16")
    result = run_fake_case(tmp_path, "early_exit")
    assert result["status"] == "failed"
    assert result["server_running_at_shutdown"] is False
    assert result["shutdown_clean"] is False
    assert any("server was not running" in error for error in result["errors"])


def test_fake_server_exit_after_successful_response_but_before_shutdown_fails_case(
    fake_vllm_path, tmp_path, monkeypatch
):
    monkeypatch.setenv("T01_FAKE_VLLM_MODE", "exit_after_response")
    monkeypatch.setenv("T01_FAKE_TOKEN_COUNT", "16")
    result = run_fake_case(tmp_path, "exit_after_response")
    assert result["request"]["http_status"] == 200
    assert result["request"]["tokens_received"] == 16
    assert result["server_running_at_shutdown"] is False
    assert result["shutdown_clean"] is False
    assert result["status"] == "failed"
    assert any("server was not running" in error for error in result["errors"])


def test_fake_server_unclean_shutdown_fails_case(fake_vllm_path, tmp_path, monkeypatch):
    monkeypatch.setenv("T01_FAKE_VLLM_MODE", "unclean")
    monkeypatch.setenv("T01_FAKE_TOKEN_COUNT", "16")
    result = run_fake_case(tmp_path, "unclean")
    assert result["request"]["http_status"] == 200
    assert result["request"]["tokens_received"] == 16
    assert result["server_running_at_shutdown"] is True
    assert result["shutdown_clean"] is False
    assert result["status"] == "failed"


def test_fake_server_short_token_count_fails_case(fake_vllm_path, tmp_path, monkeypatch):
    monkeypatch.setenv("T01_FAKE_VLLM_MODE", "short_tokens")
    monkeypatch.setenv("T01_FAKE_TOKEN_COUNT", "8")
    result = run_fake_case(tmp_path, "short_tokens", token_count=8)
    assert result["server_running_at_shutdown"] is True
    assert result["shutdown_clean"] is True
    assert result["request"]["http_status"] == 200
    assert result["request"]["tokens_received"] == 8
    assert result["status"] == "failed"
    assert any("expected 16" in error for error in result["errors"])


def test_fake_server_with_exact_tokens_and_clean_shutdown_passes(fake_vllm_path, tmp_path, monkeypatch):
    monkeypatch.setenv("T01_FAKE_VLLM_MODE", "clean")
    monkeypatch.setenv("T01_FAKE_TOKEN_COUNT", "16")
    result = run_fake_case(tmp_path, "clean")
    assert result["server_running_at_shutdown"] is True
    assert result["shutdown_clean"] is True
    assert result["request"]["http_status"] == 200
    assert result["request"]["tokens_received"] == result["request"]["tokens_requested"] == 16
    assert result["status"] == "succeeded"


@pytest.mark.parametrize("device", worker.SUPPORTED_GPU_DEVICES)
def test_gpu_name_check_rejects_the_other_device(device):
    other_device = next(name for name in worker.SUPPORTED_GPU_DEVICES if name != device)
    gpu_name = f"NVIDIA {worker.get_gpu_device(other_device)['gpu_name_substring']}"
    with pytest.raises(RuntimeError, match="Expected"):
        worker.verify_gpu_names([gpu_name, gpu_name], device, 2)


@pytest.mark.parametrize("result, expected", [(0, (13000, None)), (35, (None, "cuDriverGetVersion returned CUDA error 35"))])
def test_cuda_driver_api_uses_loader_soname_and_checked_typed_call(monkeypatch, result, expected):
    def driver_version(pointer):
        assert driver_version.argtypes == [ctypes.POINTER(ctypes.c_int)]
        assert driver_version.restype is ctypes.c_int
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 13000
        return result

    calls = []

    def load(name):
        calls.append(name)
        return types.SimpleNamespace(cuDriverGetVersion=driver_version)

    monkeypatch.setattr(worker.ctypes, "CDLL", load)
    assert worker.cuda_driver_api_version() == expected
    assert calls == ["libcuda.so.1"]


def test_cuda_driver_api_preserves_load_error(monkeypatch):
    def load(name):
        raise OSError("driver library unavailable")

    monkeypatch.setattr(worker.ctypes, "CDLL", load)
    assert worker.cuda_driver_api_version() == (None, "driver library unavailable")


def test_environment_records_mapped_libcuda_after_cuda_init_without_changing_loader(monkeypatch):
    monkeypatch.setattr(worker.socket, "gethostname", lambda: "worker-host")
    monkeypatch.setenv("NODE_NAME", "platform-node")
    inherited = "/usr/local/cuda-13.0/compat:/inherited/lib"
    monkeypatch.setenv("LD_LIBRARY_PATH", inherited)
    mapped_path = "/usr/local/cuda-13.0/compat/libcuda.so.580.65.06"
    initialized = []

    def device_name(index):
        initialized.append(index)
        return "NVIDIA H200"

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=device_name),
        version=types.SimpleNamespace(cuda="13.0"),
    ))
    monkeypatch.setattr(worker, "package_version", lambda name: "fixture")
    monkeypatch.setattr(worker, "cuda_driver_api_version", lambda: (13000, None))
    monkeypatch.setattr(worker.shutil, "which", lambda name: None)
    original_read_text = Path.read_text

    def read_maps(path, *args, **kwargs):
        if str(path) == "/proc/self/maps":
            assert initialized == [0]
            return (
                "100-200 r-xp 0 00:01 1 /host/lib/libcudart.so.13\n"
                f"200-300 r-xp 0 00:01 2 {mapped_path}\n"
                f"300-400 r--p 0 00:01 2 {mapped_path}\n"
            )
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_maps)
    probe = worker.probe_environment()
    assert probe["hostname"] == "worker-host"
    assert probe["platform_node_name"] == "platform-node"
    assert os.environ["LD_LIBRARY_PATH"] == inherited
    assert probe["libcuda"]["libcuda_path"] == mapped_path
    assert probe["libcuda"]["libcuda_realpath"] == mapped_path
    assert probe["libcuda"]["selected_directory"] == str(Path(mapped_path).parent)
    assert probe["libcuda"]["cuda_driver_api_version"] == 13000
    assert probe["torch_cuda_version"] == "13.0"


@pytest.mark.parametrize("device", worker.SUPPORTED_GPU_DEVICES)
@pytest.mark.parametrize("count", [0, 1])
def test_gpu_name_check_rejects_incomplete_probe(device, count):
    names = [f"NVIDIA {device.upper()}"] * count
    with pytest.raises(RuntimeError, match="Expected 2 observed"):
        worker.verify_gpu_names(names, device, 2)


def test_successful_serving_without_initialization_receipts_fails_evidence(
    fake_vllm_path, tmp_path, monkeypatch
):
    monkeypatch.setenv("T01_FAKE_VLLM_MODE", "clean")
    monkeypatch.setenv("T01_FAKE_TOKEN_COUNT", "16")
    result = run_fake_case(
        tmp_path, "clean", lm_head_receipt_dir=tmp_path / "receipts",
        expected_vocab_size=128256,
    )
    assert result["request"]["http_status"] == 200
    assert result["shutdown_clean"] is True
    assert result["initialization_evidence"]["status"] == "failed"
    assert result["status"] == "failed"
    assert any("Initialization evidence is missing TP ranks" in error for error in result["errors"])


def test_corrupt_initialization_receipt_retains_a_failed_verdict(tmp_path):
    (tmp_path / "initialized-tp-0-pid-1.json").write_text("{truncated")
    result = worker.read_initialization_evidence(tmp_path, 1)
    assert result["status"] == "failed"
    assert any("JSONDecodeError" in error for error in result["errors"])
    assert any("missing TP ranks" in error for error in result["errors"])

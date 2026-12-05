from __future__ import annotations

import os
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


def run_fake_case(tmp_path: Path, mode: str, token_count: int = 16):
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

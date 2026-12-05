"""CPU fault injection for request lifetimes and local routing retention."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "tests/integration/v028_h800/expert_parallel"


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(TASK))
    spec = importlib.util.spec_from_file_location("expert_worker_test", TASK / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    helper = SimpleNamespace(REQUEST_TIMEOUT_SECONDS=2, reserve_local_port=lambda: 1234,
                             stop_server=lambda process: {"shutdown_clean": True},
                             parse_engine_log=lambda text: {}, tail_text=lambda path: "",
                             REPO_ROOT=ROOT)
    monkeypatch.setattr(module, "existing_worker", lambda: helper)
    return module


@pytest.mark.parametrize("ids,expected_error", [([7, 8], None), ([7], "requested 2"), ([], "requested 2")])
def test_http_sse_first_token_and_exact_count(worker, ids, expected_error):
    """Exercise the real HTTPResponse iterator, including empty initial choices."""
    empty_sent = threading.Event()
    allow_tokens = threading.Event()
    first_token = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert payload["return_token_ids"] is True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"text":"", "token_ids":[]}]}\n\n')
            self.wfile.flush()
            empty_sent.set()
            assert allow_tokens.wait(2)
            event = {"choices": [{"token_ids": ids}]}
            self.wfile.write(("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode())

    server = HTTPServer(("127.0.0.1", 0), Handler)
    serving = threading.Thread(target=server.handle_request)
    serving.start()
    outcome = {}

    def request():
        try:
            outcome["result"] = worker.completion_request(server.server_port, Path("model"), 3, 2, first_token.set)
        except Exception as error:
            outcome["error"] = str(error)

    client = threading.Thread(target=request)
    client.start()
    try:
        assert empty_sent.wait(2)
        assert not first_token.is_set()
        allow_tokens.set()
        client.join(3)
        assert not client.is_alive()
        assert first_token.is_set() == bool(ids)
        if expected_error:
            assert expected_error in outcome["error"]
        else:
            assert outcome["result"]["generated_token_ids"] == 2
            assert outcome["result"]["first_token_ns"] > 0
    finally:
        allow_tokens.set()
        client.join(3)
        serving.join(3)
        server.server_close()


def test_clean_flush_drains_mixed_and_decode_has_an_independent_request(worker, monkeypatch, tmp_path):
    config = worker.load_config()
    background_started = []
    mixed_finished = threading.Event()
    decode_started = threading.Event()
    phases = []
    monkeypatch.setattr(worker, "_start_server", lambda *a, **kw: (object(), {}))

    def request(port, model, prompt, count, first_token=None):
        if first_token:
            index = len(background_started)
            background_started.append((prompt, count))
            first_token()
            assert (mixed_finished if index == 0 else decode_started).wait(2)
        elif count == config["requests"]["mixed_arrival"]["max_tokens"]:
            mixed_finished.set()
        return {"generated_token_ids": count}

    def profile(port, endpoint):
        if endpoint == "start_profile":
            phases.append(endpoint)
            if len(phases) == 3:
                assert len(background_started) == 2
                decode_started.set()
        else:
            # The mixed request finishes during its action, before this simulated
            # blocking trace flush. Decode must not reuse that finished stream.
            if len(phases) == 2:
                assert mixed_finished.is_set() and len(background_started) == 1
            trace = tmp_path / "clean/traces" / f"phase{len(phases)}.pt.trace.json"
            trace.write_text('{}')

    monkeypatch.setattr(worker, "completion_request", request)
    monkeypatch.setattr(worker, "profile_control", profile)
    result = worker._clean_run(config, config["layouts"][0], tmp_path / "model", tmp_path)
    assert result["status"] == "succeeded", result
    assert background_started == [(64, 256), (64, 256)]
    assert result["background_requests"]["mixed"] is not result["background_requests"]["decode"]
    assert all(phase["trace_file_count"] == 1 for phase in result["phases"].values())


def test_background_error_before_first_token_is_retained_and_cleaned_up(worker, monkeypatch, tmp_path):
    config = worker.load_config()
    stopped = []
    monkeypatch.setattr(worker, "_start_server", lambda *a, **kw: (object(), {}))
    monkeypatch.setattr(worker.existing_worker(), "stop_server", lambda process: stopped.append(process))
    monkeypatch.setattr(worker, "_run_profile_phase", lambda port, traces, phase, action, seen: ({"errors": []}, action()))

    def request(port, model, prompt, count, first_token=None):
        if first_token:
            raise ValueError("background stream broke")
        return {}

    monkeypatch.setattr(worker, "completion_request", request)
    result = worker._clean_run(config, config["layouts"][0], tmp_path, tmp_path)
    assert result["status"] == "failed" and "background stream broke" in result["error"]
    assert "first_token_ns" not in result["background_requests"]["mixed"]
    assert result["background_requests"]["mixed"]["error"] == "ValueError: background stream broke"
    assert stopped and result["cleanup_errors"]


def test_missing_decode_trace_fails_even_when_request_finished(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker.existing_worker(), "REQUEST_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(worker, "profile_control", lambda *args: None)
    entry, value = worker._run_profile_phase(1, tmp_path, "decode", lambda: {"generated_token_ids": 256}, set())
    assert value["generated_token_ids"] == 256
    assert "vLLM wrote no new trace" in " ".join(entry["errors"])


def test_startup_failure_stops_spawned_process(worker, monkeypatch, tmp_path):
    process = object()
    stopped = []
    monkeypatch.setattr(worker.shutil, "which", lambda name: "/usr/bin/vllm")
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: process)
    def unhealthy(*args):
        raise RuntimeError("health failed")
    monkeypatch.setattr(worker.existing_worker(), "wait_for_health", unhealthy, raising=False)
    monkeypatch.setattr(worker.existing_worker(), "stop_server", lambda p: stopped.append(p))
    with pytest.raises(RuntimeError, match="health failed"):
        worker._start_server(["vllm", "--port", "123"], {"gpu_ids": [0]}, tmp_path / "engine.log")
    assert stopped == [process]


@pytest.mark.parametrize("missing", [None, "global_rank", "layer_id", "rank", "layer"])
def test_diagnostic_archives_local_records_after_shutdown_and_rejects_missing_identity(worker, monkeypatch, tmp_path, missing):
    config = worker.load_config()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    local = tmp_path / "worker-local"
    local.mkdir()
    monkeypatch.setattr(worker.tempfile, "mkdtemp", lambda **kwargs: str(local))
    cloud = tmp_path / "cloud"
    stopped = []
    def start(command, layout, log, *, routing_dir):
        assert routing_dir == local and cloud not in routing_dir.parents
        rows = [{"kind": "route", "global_rank": rank, "layer_id": layer, "observed_call_ordinal": 10}
                for rank in range(2) for layer in range(2)]
        if missing in ("global_rank", "layer_id"):
            rows[0][missing] = None
        elif missing == "rank":
            rows = [row for row in rows if row["global_rank"] == 0]
        elif missing == "layer":
            rows = [row for row in rows if row["layer_id"] == 0]
        (local / "routing_rank-0_pid-1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return object(), {}
    def stop(process):
        stopped.append(True)
        (local / "routing_rank-0_pid-2.jsonl").write_text('{"kind":"observer_installed"}\n')
        return {"shutdown_clean": True}
    monkeypatch.setattr(worker, "_start_server", start)
    monkeypatch.setattr(worker.existing_worker(), "stop_server", stop)
    monkeypatch.setattr(worker, "_collect_requests", lambda *args: None)
    result = worker._diagnostic_run(config, config["layouts"][0], model, cloud)
    assert stopped and (cloud / "diagnostic/routing/routing_rank-0_pid-2.jsonl").exists()
    assert result["status"] == ("succeeded" if missing is None else "failed")
    assert result["observer_status"] == ("complete" if missing is None else "incomplete")


def test_diagnostic_retains_startup_observer_failure(worker, monkeypatch, tmp_path):
    config = worker.load_config()
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setattr(worker.tempfile, "mkdtemp", lambda **kwargs: str(local))
    def startup(*args, **kwargs):
        (local / "observer_error_startup.jsonl").write_text('{"error":"hook failed"}\n')
        raise RuntimeError("server startup failed")
    monkeypatch.setattr(worker, "_start_server", startup)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"num_hidden_layers":1}')
    result = worker._diagnostic_run(config, config["layouts"][0], model, tmp_path)
    assert result["error"] == "RuntimeError: server startup failed"
    assert result["observer_errors"] == [{"error": "hook failed"}]
    assert (tmp_path / "diagnostic/routing/observer_error_startup.jsonl").exists()


def test_mixed_foreground_and_background_errors_both_survive(worker, monkeypatch, tmp_path):
    config = worker.load_config()
    arrival = threading.Event()
    backgrounds = []
    result = {}
    def request(port, model, prompt, count, first_token=None):
        if first_token:
            first_token()
            assert arrival.wait(2)
            raise RuntimeError("background failed after token")
        if count == config["requests"]["mixed_arrival"]["max_tokens"]:
            arrival.set()
            raise RuntimeError("arrival failed")
        return {}
    monkeypatch.setattr(worker, "completion_request", request)
    with pytest.raises(RuntimeError, match="arrival failed.*background failed after token"):
        worker._collect_requests(config, 1, tmp_path, result, backgrounds, lambda phase, action: action())
    assert not backgrounds[0].thread.is_alive()
    assert "background failed after token" in result["background_requests"]["mixed"]["error"]


def test_request_failure_skips_flush_until_server_cleanup(worker, monkeypatch, tmp_path):
    endpoints = []
    monkeypatch.setattr(worker, "profile_control", lambda port, endpoint: endpoints.append(endpoint))
    def failed():
        raise TimeoutError("background still active")
    entry, _ = worker._run_profile_phase(1, tmp_path, "mixed", failed, set())
    assert endpoints == ["start_profile"]
    assert "background still active" in " ".join(entry["errors"])
    assert "server shutdown required" in " ".join(entry["errors"])

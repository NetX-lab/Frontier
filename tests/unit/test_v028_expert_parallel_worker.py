"""CPU fault injection for request lifetimes and local artifact retention."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import gzip
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "tests/integration/v028_h800/expert_parallel"


def _write_gzip(path: Path, payload: bytes | str) -> None:
    if isinstance(payload, str):
        payload = payload.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as stream:
        stream.write(payload)


def _read_gzip(path: Path) -> bytes:
    with gzip.open(path, "rb") as stream:
        return stream.read()


@pytest.fixture
def worker(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(TASK))
    spec = importlib.util.spec_from_file_location("expert_worker_test", TASK / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    helper = SimpleNamespace(REQUEST_TIMEOUT_SECONDS=2, reserve_local_port=lambda: 1234,
                             stop_server=lambda process: {"shutdown_clean": True},
                             parse_engine_log=lambda text: {}, tail_text=lambda path: "",
                             REPO_ROOT=ROOT)
    monkeypatch.setattr(module, "existing_worker", lambda: helper)
    def local_tempfile(*, prefix, dir):
        assert dir == "/tmp"
        assert prefix == "frontier-expert-traces-"
        local = tmp_path / "worker-local"
        local.mkdir()
        return str(local)
    monkeypatch.setattr(module.tempfile, "mkdtemp", local_tempfile)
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
            local = tmp_path / "worker-local"
            for rank in (0, 1):
                trace = local / f"dp0_pp0_tp{rank}_dcp0_ep{rank}_rank{rank}.phase{len(phases)}.pt.trace.json.gz"
                _write_gzip(trace, "{}")

    monkeypatch.setattr(worker, "completion_request", request)
    monkeypatch.setattr(worker, "profile_control", profile)
    result = worker._clean_run(config, config["layouts"][0], tmp_path / "model", tmp_path)
    assert result["status"] == "succeeded", result
    assert background_started == [(64, 256), (64, 256)]
    assert result["background_requests"]["mixed"] is not result["background_requests"]["decode"]
    assert all(phase["trace_file_count"] == 2 for phase in result["phases"].values())


def test_background_error_before_first_token_is_retained_and_cleaned_up(worker, monkeypatch, tmp_path):
    config = worker.load_config()
    stopped = []
    monkeypatch.setattr(worker, "_start_server", lambda *a, **kw: (object(), {}))
    monkeypatch.setattr(worker.existing_worker(), "stop_server", lambda process: stopped.append(process))
    monkeypatch.setattr(worker, "_run_profile_phase", lambda port, traces, phase, action, seen, **kwargs: ({"errors": [], "traces": []}, action()))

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


@pytest.mark.parametrize("endpoint", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("failure", [None, "http", "timeout"])
def test_profile_control_uses_request_timeout_and_closes(worker, monkeypatch, endpoint, failure):
    calls = []
    def read(limit):
        if failure == "timeout":
            raise TimeoutError("profile control timed out")
        return b"profile response"
    response = SimpleNamespace(status=500 if failure == "http" else 200, read=read)
    connection = SimpleNamespace(
        request=lambda *args: calls.append(args),
        getresponse=lambda: response,
        close=lambda: calls.append("closed"),
    )
    def connect(host, port, *, timeout):
        assert (host, port) == ("127.0.0.1", 1234)
        assert timeout == worker.existing_worker().REQUEST_TIMEOUT_SECONDS
        return connection
    monkeypatch.setattr(worker.http.client, "HTTPConnection", connect)
    if failure:
        with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError,
                           match="timed out" if failure == "timeout" else "HTTP 500"):
            worker.profile_control(1234, endpoint)
    else:
        worker.profile_control(1234, endpoint)
    assert calls == [("POST", "/" + endpoint), "closed"]


def test_clean_archives_completed_phases_before_next_phase(worker, monkeypatch, tmp_path):
    config = worker.load_config()
    local = tmp_path / "worker-local"
    cloud = tmp_path / "cloud"
    durable = cloud / "clean/traces"
    phases = ["prefill", "mixed", "decode"]
    active = []
    def start(command, *args):
        profiler = json.loads(command[command.index("--profiler-config") + 1])
        assert profiler["torch_profiler_dir"] == str(local)
        assert cloud not in local.parents
        return object(), {}
    def profile(port, endpoint):
        if endpoint == "start_profile":
            active.append(phases[len(active)])
        else:
            names = [
                f"dp0_pp0_tp{rank}_dcp0_ep{rank}_rank{rank}.{active[-1]}.pt.trace.json.gz"
                for rank in (0, 1)
            ]
            for name in names:
                source = local / name
                _write_gzip(source, active[-1])
                assert not (durable / name).exists()
    def collect(config, port, model, result, backgrounds, run_phase):
        for phase in phases:
            assert run_phase(phase, lambda: phase) == phase
            names = [
                f"dp0_pp0_tp{rank}_dcp0_ep{rank}_rank{rank}.{phase}.pt.trace.json.gz"
                for rank in (0, 1)
            ]
            assert all(_read_gzip(durable / name) == phase.encode() for name in names)
            assert result["phases"][phase]["traces"] == names
    def stop(process):
        (local / "shutdown-evidence.txt").write_text("server stopped")
        assert not (durable / "shutdown-evidence.txt").exists()
        return {"shutdown_clean": True}
    monkeypatch.setattr(worker, "_start_server", start)
    monkeypatch.setattr(worker, "profile_control", profile)
    monkeypatch.setattr(worker, "_collect_requests", collect)
    monkeypatch.setattr(worker.existing_worker(), "stop_server", stop)
    result = worker._clean_run(config, config["layouts"][0], tmp_path / "model", cloud)
    assert result["status"] == "succeeded", result
    assert result["trace_directory"] == str(durable)
    assert result["trace_local_directory"] == str(local)
    assert (durable / "shutdown-evidence.txt").read_text() == "server stopped"
    manifest = json.loads((cloud / "clean/phase_manifest.json").read_text())
    assert manifest["phases"] == result["phases"]
    for phase in phases:
        for name in manifest["phases"][phase]["traces"]:
            assert not Path(name).is_absolute()
            assert (durable / name).read_bytes() == (local / name).read_bytes()


@pytest.mark.parametrize("failure", ["startup", "start", "request", "stop"])
def test_clean_failure_archives_partial_evidence_after_shutdown(worker, monkeypatch, tmp_path, failure):
    config = worker.load_config()
    local = tmp_path / "worker-local"
    cloud = tmp_path / "cloud"
    durable = cloud / "clean/traces"
    process = object()
    events = []
    def health(*args):
        if failure == "startup":
            (local / "startup.pt.trace.json.partial").write_text("startup evidence")
            raise RuntimeError("startup failed")
    def stop(server):
        assert server is process
        assert not list(durable.rglob("*.pt.trace.json*"))
        events.append("shutdown")
        (local / "shutdown.pt.trace.json.partial").write_text("shutdown evidence")
        return {"shutdown_clean": True}
    def profile(port, endpoint):
        events.append(endpoint)
        (local / "phase.pt.trace.json.partial").write_text(endpoint)
        if (failure, endpoint) in (("start", "start_profile"), ("stop", "stop_profile")):
            raise TimeoutError(f"{failure} failed")
    def action():
        events.append("request")
        if failure == "request":
            raise ValueError("request failed")
    def collect(config, port, model, result, backgrounds, run_phase):
        run_phase("prefill", action)
    monkeypatch.setattr(worker.shutil, "which", lambda name: "/usr/bin/vllm")
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(worker.existing_worker(), "wait_for_health", health, raising=False)
    monkeypatch.setattr(worker.existing_worker(), "stop_server", stop)
    monkeypatch.setattr(worker, "profile_control", profile)
    monkeypatch.setattr(worker, "_collect_requests", collect)
    result = worker._clean_run(config, config["layouts"][0], tmp_path / "model", cloud)
    assert result["status"] == "failed"
    assert f"{failure} failed" in result["error"]
    assert events[-1] == "shutdown" and events.count("shutdown") == 1
    if failure == "request":
        assert "stop_profile" not in events
    for source in local.iterdir():
        assert (durable / source.name).read_bytes() == source.read_bytes()
    assert json.loads((cloud / "clean/run.json").read_text()) == result


def test_archive_continues_after_partial_copy_and_removes_partial(worker, monkeypatch, tmp_path):
    local = tmp_path / "local"
    durable = tmp_path / "durable"
    local.mkdir()
    (local / "first.trace").write_bytes(b"partial then fail")
    (local / "second.trace").write_bytes(b"complete")
    real_copy = worker.shutil.copyfileobj

    def copy(incoming, outgoing):
        if Path(outgoing.name).name == "first.trace":
            outgoing.write(b"partial")
            raise OSError("first trace archive failed")
        real_copy(incoming, outgoing)

    monkeypatch.setattr(worker.shutil, "copyfileobj", copy)
    archived = {}
    with pytest.raises(RuntimeError, match="first.trace.*archive failed"):
        worker._archive_traces(local, durable, archived, ["first.trace", "second.trace"])

    assert not (durable / "first.trace").exists()
    assert (durable / "second.trace").read_bytes() == b"complete"
    assert "first.trace" not in archived
    assert archived["second.trace"][0] == len(b"complete")


def test_clean_reused_trace_retains_both_versions(worker, monkeypatch, tmp_path):
    config = worker.load_config()
    local = tmp_path / "worker-local"
    durable = tmp_path / "clean/traces"
    name = "dp0_pp0_tp0_dcp0_ep0_rank0.pt.trace.json.gz"
    writes = []
    monkeypatch.setattr(worker, "_start_server", lambda *args: (object(), {}))
    def profile(port, endpoint):
        if endpoint == "stop_profile":
            writes.append("first" if not writes else "second version")
            _write_gzip(local / name, writes[-1])
    def collect(config, port, model, result, backgrounds, run_phase):
        run_phase("prefill", lambda: None)
        run_phase("mixed", lambda: None)
    def stop(process):
        assert _read_gzip(durable / name) == b"first"
        assert not (durable / "reused" / name).exists()
        return {"shutdown_clean": True}
    monkeypatch.setattr(worker, "profile_control", profile)
    monkeypatch.setattr(worker, "_collect_requests", collect)
    monkeypatch.setattr(worker.existing_worker(), "stop_server", stop)
    single_rank_layout = dict(config["layouts"][0])
    single_rank_layout["tensor_parallel_size"] = 1
    single_rank_layout["expert_parallel_size"] = 1
    single_rank_layout["gpu_ids"] = [0]
    result = worker._clean_run(config, single_rank_layout, tmp_path / "model", tmp_path)
    assert result["status"] == "failed"
    assert "trace filename was reused" in result["error"]
    assert result["phases"]["mixed"]["reused_trace_paths"] == [name]
    assert _read_gzip(durable / name) == b"first"
    assert _read_gzip(durable / "reused" / name) == b"second version"
    assert _read_gzip(local / name) == b"second version"
    assert "retained under reused/" in result["trace_archive_error"]


@pytest.mark.parametrize("failure", [None, "request", "stop"])
def test_clean_archive_error_preserves_original_error_and_local_files(worker, monkeypatch, tmp_path, failure):
    config = worker.load_config()
    local = tmp_path / "worker-local"
    monkeypatch.setattr(worker, "_start_server", lambda *args: (object(), {}))
    def profile(port, endpoint):
        (local / "dp0_pp0_tp0_dcp0_ep0_rank0.phase.pt.trace.json").write_text("raw evidence")
        if endpoint == "stop_profile" and failure == "stop":
            raise TimeoutError("stop failed")
    def action():
        if failure == "request":
            raise ValueError("request failed")
    def collect(config, port, model, result, backgrounds, run_phase):
        run_phase("prefill", action)
    def copy(*args):
        raise OSError("archive unavailable")
    monkeypatch.setattr(worker, "profile_control", profile)
    monkeypatch.setattr(worker, "_collect_requests", collect)
    monkeypatch.setattr(worker.shutil, "copyfileobj", copy)
    single_rank_layout = dict(config["layouts"][0])
    single_rank_layout["tensor_parallel_size"] = 1
    single_rank_layout["expert_parallel_size"] = 1
    single_rank_layout["gpu_ids"] = [0]
    result = worker._clean_run(config, single_rank_layout, tmp_path / "model", tmp_path)
    assert result["status"] == "failed"
    assert (f"{failure} failed" if failure else "archive unavailable") in result["error"]
    assert result["trace_archive_error"]
    assert result["trace_local_directory"] == str(local)
    assert (local / "dp0_pp0_tp0_dcp0_ep0_rank0.phase.pt.trace.json").read_text() == "raw evidence"
    assert result["shutdown"] == {"shutdown_clean": True}


def test_trace_role_requires_a_worker_basename_and_parses_vllm_rank(worker):
    assert worker._trace_role("rank-0_extra/trace.pt.trace.json.gz") == "unknown"
    assert worker._trace_role("unrelated_tp0_name.pt.trace.json") == "unknown"
    assert worker._trace_role("api_server.async_llm.pt.trace.json.gz") == "frontend"
    actual = "dp0_pp0_tp3_dcp0_ep3_rank3.1792946186223519831.pt.trace.json.gz"
    assert worker._trace_role(actual) == "worker"
    assert worker._trace_rank(actual) == 3


def test_profile_phase_excludes_partial_and_temp_files_and_waits_for_stability(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker.existing_worker(), "REQUEST_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr(worker, "profile_control", lambda *args: None)
    local = tmp_path / "traces"
    local.mkdir()

    def action():
        (local / "dp0_pp0_tp0_dcp0_ep0_rank0.partial.pt.trace.json.partial").write_text("partial")
        (local / "dp0_pp0_tp1_dcp0_ep1_rank1.tmp.pt.trace.json.tmp").write_text("tmp")
        for rank in (0, 1):
            (local / f"dp0_pp0_tp{rank}_dcp0_ep{rank}_rank{rank}.step.pt.trace.json").write_text("stable")

    entry, _ = worker._run_profile_phase(1, local, "decode", action, set(), expected_worker_ranks=2)
    assert any("non-final or partial trace files observed" in error for error in entry["errors"])
    assert entry["trace_stable"] is True
    assert len(entry["traces"]) == 2
    assert all(path.endswith(".pt.trace.json") for path in entry["traces"])
    assert all(not path.endswith((".partial", ".tmp")) for path in entry["archive_traces"])


def test_complete_trace_filter_rejects_partial_and_temp_suffixes(worker):
    assert worker._is_complete_trace(Path("rank0.pt.trace.json")) is True
    assert worker._is_complete_trace(Path("rank0.pt.trace.json.gz")) is True
    assert worker._is_complete_trace(Path("rank0.partial.pt.trace.json")) is False
    assert worker._is_complete_trace(Path("rank0.pt.trace.json.partial")) is False
    assert worker._is_complete_trace(Path("rank0.tmp.pt.trace.json.gz")) is False
    assert worker._is_complete_trace(Path("rank0.pt.trace.json.tmp")) is False


def test_profile_phase_missing_rank_fails_closed(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker.existing_worker(), "REQUEST_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(worker, "profile_control", lambda *args: None)
    local = tmp_path / "traces"
    local.mkdir()

    def action():
        (local / "dp0_pp0_tp0_dcp0_ep0_rank0.step.pt.trace.json").write_text("rank0")

    entry, _ = worker._run_profile_phase(1, local, "decode", action, set(), expected_worker_ranks=2)
    assert any("missing worker trace ranks" in error for error in entry["errors"])


def test_profile_phase_reports_late_duplicate_from_final_timeout_snapshot(
    worker, monkeypatch, tmp_path
):
    monkeypatch.setattr(worker.existing_worker(), "REQUEST_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(worker, "profile_control", lambda *args: None)
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    first = trace_dir / "dp0_pp0_tp0_dcp0_ep0_rank0.first.pt.trace.json"
    late = trace_dir / "dp0_pp0_tp0_dcp0_ep0_rank0.late.pt.trace.json"
    original_changed_traces = worker.changed_traces
    changed_calls = 0

    def changed_traces(trace_dir, before, use_gzip=None):
        nonlocal changed_calls
        changed_calls += 1
        if changed_calls == 2:
            late.write_text("{}")
        return original_changed_traces(trace_dir, before, use_gzip)

    monkeypatch.setattr(worker, "changed_traces", changed_traces)

    def action():
        first.write_text("{}")

    entry, value = worker._run_profile_phase(
        1,
        trace_dir,
        "decode",
        action,
        set(),
        expected_worker_ranks=1,
    )

    assert value is None
    assert changed_calls == 2
    assert entry["traces"] == [first.name, late.name]
    assert entry["archive_traces"] == [first.name, late.name]
    assert entry["trace_file_count"] == 2
    assert entry["archive_trace_file_count"] == 2
    assert "multiple worker traces for ranks: [0]" in entry["errors"]
    assert "traces did not become complete, readable, and size/mtime stable before timeout" in entry["errors"]

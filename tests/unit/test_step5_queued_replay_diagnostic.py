"""CPU orchestration and real CLI checks for the queued replay diagnostic."""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import weakref

import pytest

from frontier.profiling.collectives.vllm_collective_benchmark import CollectiveRunner

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests/integration/step5_comm/queued_replay_diagnostic.py"
spec = importlib.util.spec_from_file_location("queued_replay_diagnostic", SCRIPT)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


@pytest.fixture
def config(tmp_path):
    return dict(engine=dict(tensor_parallel_size=8, data_parallel_size=4,
                            pipeline_parallel_size=1, enable_expert_parallel=True,
                            dtype="bfloat16", async_scheduling=False, disable_custom_all_reduce=True),
                model_config=str(ROOT / "data/config/models/stepfun-ai__Step-5-Preview.json"),
                grid=dict(cuda_graph_batch_sizes=[16], native_call_names=["moe_dispatch_all_gatherv_bf16"]),
                warmup_calls=7, repeats=30, calls_per_repeat=5, passes=3, shuffle_seed=19,
                diagnostic_repeats=3, phases=[dict(name="before5", calls_per_repeat=5),
                    dict(name="single1", calls_per_repeat=1), dict(name="after5", calls_per_repeat=5)],
                output_dir=str(tmp_path / "output"))


def read_rows(config, filename):
    return [json.loads(line) for line in (Path(config["output_dir"]) / filename).read_text().splitlines()]


class Observer:
    def __init__(self, runner, label):
        self.runner, self.label = runner, label
        self.is_profile = label == "profiler"
        self.names = []
        runner.observer_label = label

    def __enter__(self):
        r = self.runner
        assert len(read_rows(r.config, "measurements.jsonl")) == 9
        assert len(r.numeric) == 9
        r.order.append(("enter", self.label))
        if r.failure == ("profiler_enter" if self.is_profile else "scope_enter"):
            raise RuntimeError(r.failure)
        if self.is_profile:
            r.profile = self
        else:
            r.scope = self.label
            r.profile.names.append(self.label)
        return self

    def __exit__(self, *exception):
        r = self.runner
        r.order.append(("exit", self.label))
        if self.is_profile:
            r.profile = None
        else:
            r.scope = None
        if r.failure in (("profiler_exit", "native_and_exit") if self.is_profile else ("scope_exit",)):
            raise RuntimeError("observer exit failure")
        return True  # Native errors must propagate even if an observer suppresses them.

    def events(self):
        if self.runner.failure == "events":
            raise RuntimeError("event extraction failed")
        names = self.names + ["cudaGraphLaunch", "ncclAllReduce_alignment", "sleep", "ncclAllGather"]
        result = [SimpleNamespace(name=name, device_type="CPU" if i < len(self.names) + 1 else "CUDA",
                                  id=i, thread=17, device_index=0,
                                  time_range=SimpleNamespace(start=i * 10.0, end=i * 10.0 + 2))
                  for i, name in enumerate(names)]
        if self.runner.failure == "event_fields":
            del result[-1].time_range
        return result

    def export_chrome_trace(self, path):
        if self.runner.failure == "export":
            raise OSError("trace storage unavailable")
        Path(path).write_text('{"traceEvents": []}')


class FakeRunner(CollectiveRunner):
    """Use real prepare/call_record with CPU stand-ins for graphs and ranks."""

    def __init__(self, parallel, settings, *, engine, config, failure=None, rank=0):
        self.parallel, self.settings, self.config = parallel, settings, config
        self.failure, self.rank, self.instance_rank, self.instance = failure, rank, rank, 0
        self.instance_cpu, self.device = "instance_cpu", f"cuda:{rank % 8}"
        self.hosts = [f"host{i // 8}" for i in range(32)]
        self.groups = {"dp": SimpleNamespace(world_size=4, graph_capture=lambda: context(None))}
        self.order, self.numeric, self.replays, self.graphs, self.owners = [], [], [], [], []
        self.profile = self.scope = self.capture = None
        self.sleep_cycles_per_us = 0.1
        self.identity_errors = []
        self.native_error = RuntimeError("native GPU replay failed")
        self.torch = SimpleNamespace(
            cuda=SimpleNamespace(CUDAGraph=self.new_graph, graph=self.capture_graph, synchronize=lambda: None),
            distributed=SimpleNamespace(barrier=self.barrier, all_gather_object=self.all_gather_object),
            profiler=SimpleNamespace(profile=self.new_profile,
                ProfilerActivity=SimpleNamespace(CPU="CPU", CUDA="CUDA"),
                record_function=lambda name: Observer(self, name)),
            autograd=SimpleNamespace(DeviceType=SimpleNamespace(CUDA="CUDA")))

    def new_graph(self):
        graph = SimpleNamespace(calls=0)
        def replay():
            assert graph.calls == self.settings["calls_per_repeat"]
            assert all(owner() is not None for owner in self.owners)
        graph.replay = replay
        self.graphs.append(graph)
        return graph

    @contextmanager
    def capture_graph(self, graph, **kwargs):
        self.capture = graph
        yield
        self.capture = None

    def _issue(self, call):
        def issue():
            self.order.append(("issue", self.settings["calls_per_repeat"]))
            if self.capture is not None:
                self.capture.calls += 1
        issue.buffer_receipt = {"inputs": [{"shape": [16, n]} for n in call.columns]}
        issue.execution_policy = {"branches": ["pynccl_comm.all_gatherv"], "diagnostic_errors": []}
        self.owners.append(weakref.ref(issue))
        return issue

    def barrier(self, *, group):
        assert group == self.instance_cpu
        self.order.append(("barrier", len(self.numeric)))

    def all_gather_object(self, result, entered, *, group):
        assert group == self.instance_cpu
        assert isinstance(entered, bool)
        result[:] = [entered] * 32
        target = "peer_profiler_enter" if self.observer_label == "profiler" else "peer_scope_enter"
        if self.failure == target:
            result[19] = False
        self.order.append(("preflight", self.observer_label))

    def gather(self, local):
        if self.instance_rank:
            return None
        values = [deepcopy(local) for _ in range(32)]
        for rank, value in enumerate(values):
            if "rank" in value:
                value["rank"] = rank
                value["host"] = self.hosts[rank]
        return values

    def communicators(self):
        if self.failure == "runtime":
            raise RuntimeError("runtime receipt failed")
        return {"torch": "cpu_fixture", "hosts": self.hosts, "nccl_environment": {"NCCL_DEBUG": "INFO"}}

    def time_call(self, call, run):
        assert self.profile is None and self.scope is None
        assert self.settings["repeats"] == 30 and self.settings["warmup_calls"] == 7
        run()
        # Change calibration between passes to expose recomputing old budgets later.
        index = len(self.numeric)
        self.sleep_cycles_per_us = (0.3, 3.7, 7.1)[index % 3]
        budget = 31 + index
        self.numeric.append((run, self.settings["calls_per_repeat"], budget))
        self.order.append(("numeric", index))
        return dict(call_us=[2.0] * 30, launch_call_us=[3.0] * 30,
                    queue_held=[True, False] * 15, launch_enqueue_us=[4.0] * 30,
                    enqueue_us=[5.0] * 30, queue_sleep_us=budget / self.sleep_cycles_per_us)

    def new_profile(self, **kwargs):
        assert len(self.numeric) == 9
        if self.failure == "profiler_create":
            self.observer_label = "profiler"
            raise RuntimeError("profiler construction failed")
        return Observer(self, "profiler")

    def gpu_repeat(self, run, group, sleep_cycles):
        assert self.profile is not None and self.scope is not None
        assert self.order[-1][0] == "preflight"
        assert group is self.groups["dp"]
        run()
        self.replays.append((run, self.settings["calls_per_repeat"], sleep_cycles))
        if self.failure == "native_and_exit":
            raise self.native_error
        return 2.5, False, 8.0


@contextmanager
def context(value):
    yield SimpleNamespace(stream=value)


def run_fake(monkeypatch, config, failure=None, rank=0):
    parallel, scenario, call, settings, plan = diag.plan_case(config)
    runner = FakeRunner(parallel, settings, engine=config["engine"], config=config, failure=failure, rank=rank)
    monkeypatch.setattr(diag, "CollectiveRunner", lambda *args, **kwargs: runner)
    diag.execute(config, parallel, scenario, call, settings, plan)
    return runner


def test_numerics_precede_profiler_and_original_graphs_and_budgets_are_reused(monkeypatch, config):
    monkeypatch.delenv("FRONTIER_STEP5_PROFILE_MANIFEST", raising=False)
    monkeypatch.setenv("NCCL_DEBUG", "INFO")
    runner = run_fake(monkeypatch, config)
    assert os.environ["NCCL_DEBUG"] == "INFO"
    assert [g.calls for g in runner.graphs] == [5, 1]
    assert sum(action == "issue" for action, _ in runner.order) == 2 * 7 + 5 + 1
    assert len(runner.replays) == 27
    for index, observed in enumerate(runner.replays):
        assert observed == runner.numeric[index // 3]
    assert runner.numeric[0][0] is runner.numeric[-1][0]
    assert runner.numeric[3][0] is not runner.numeric[0][0]
    numeric = read_rows(config, "measurements.jsonl")
    assert len(numeric) == 9
    assert [(r["phase"], r["calls_per_repeat"], r["pass"]) for r in numeric] == [
        (phase, count, p) for phase, count in [("before5", 5), ("single1", 1), ("after5", 5)] for p in range(3)]
    for i, row in enumerate(numeric):
        assert row["per_rank_queue_sleep_cycles"] == [31 + i] * 32
        assert row["per_rank_queue_held"] == [[True, False] * 15] * 32
        assert row["per_rank_call_us"] == [[2.0] * 30] * 32
        assert row["concurrent_dp_rails"] == 8
        assert len(row["buffer_receipt"]) == len(row["execution_policy"]) == 32
    diagnostics = read_rows(config, "queued_diagnostics.jsonl")
    assert len(diagnostics) == 9
    for i, row in enumerate(diagnostics):
        assert len(row["per_rank"]) == 32
        for rank in row["per_rank"]:
            assert not rank["errors"] and rank["queue_sleep_cycles"] == 31 + i
            assert len(rank["samples"]) == 3
            assert rank["sleep_cycles_per_us"] == numeric[i]["per_rank_sleep_cycles_per_us"][0]
            assert rank["queue_sleep_us"] == numeric[i]["per_rank_queue_sleep_us"][0]
            assert {e["name"] for e in rank["events"]} >= {"sleep", "ncclAllReduce_alignment", "cudaGraphLaunch"}
            assert len([e for e in rank["events"] if e["kind"] == "scope"]) == 3
            for sample in rank["samples"]:
                assert sample["queue_held"] is False and sample["skipped"] is False
                assert sample["call_us"] == 2.5 and sample["event_total_us"] == 2.5 * row["calls_per_repeat"]
                assert sample["enqueue_us"] == 8.0 and sample["host_wall_ns"] > 0
        assert len(row["per_rank_host_wall_ns"]) == len(row["per_rank_host_perf_counter_ns"]) == 32
    output = Path(config["output_dir"])
    assert len(list(output.glob("*.trace.json"))) == 9
    assert not (output / "forward_totals.csv").exists()
    assert json.loads((output / "plan.json").read_text())["runtime"]["torch"] == "cpu_fixture"


@pytest.mark.parametrize("failure", ["profiler_create", "profiler_enter", "peer_profiler_enter",
    "scope_enter", "peer_scope_enter", "profiler_exit", "scope_exit", "events", "event_fields", "export"])
def test_auxiliary_faults_preserve_raw_numerics_and_all_repeat_slots(monkeypatch, config, failure):
    monkeypatch.delenv("FRONTIER_STEP5_PROFILE_MANIFEST", raising=False)
    runner = run_fake(monkeypatch, config, failure)
    assert len(read_rows(config, "measurements.jsonl")) == 9
    rows = read_rows(config, "queued_diagnostics.jsonl")
    assert len(rows) == 9
    skipped = failure in {"profiler_create", "profiler_enter", "peer_profiler_enter", "scope_enter", "peer_scope_enter"}
    assert len(runner.replays) == (0 if skipped else 27)
    for row in rows:
        assert len(row["per_rank"]) == 32
        for rank in row["per_rank"]:
            assert rank["errors"]
            assert len(rank["samples"]) == 3
            assert all(sample["skipped"] is skipped for sample in rank["samples"])
            if failure.startswith("peer_"):
                assert any("[19]" in error for error in rank["errors"])
            if failure == "event_fields":
                assert rank["events"][-1]["name"] == "ncclAllGather"
            if failure == "export":
                assert rank["trace_path"] is None and rank["events"]


def test_native_gpu_error_propagates_even_if_profiler_exit_also_fails(monkeypatch, config):
    parallel, scenario, call, settings, plan = diag.plan_case(config)
    runner = FakeRunner(parallel, settings, engine=config["engine"], config=config, failure="native_and_exit")
    monkeypatch.setattr(diag, "CollectiveRunner", lambda *args, **kwargs: runner)
    with pytest.raises(RuntimeError, match="native GPU replay failed") as error:
        diag.execute(config, parallel, scenario, call, settings, plan)
    assert error.value is runner.native_error
    assert len(read_rows(config, "measurements.jsonl")) == 9


@pytest.mark.parametrize("option", ["--help", "--list-cases"])
def test_real_cli_ignores_shadow_tests_package(tmp_path, config, option):
    shadow = tmp_path / "shadow"
    (shadow / "tests").mkdir(parents=True)
    (shadow / "tests/__init__.py").write_text('raise RuntimeError("ambient tests imported")\n')
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    result = subprocess.run([sys.executable, str(SCRIPT), "--config", str(path), option], cwd=shadow,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(shadow), str(ROOT), str(ROOT / "tests/unit")]),
             "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": "/data/ycfeng/tmp"},
        text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert not Path(config["output_dir"]).exists()
    if option == "--help":
        assert "--list-cases" in result.stdout
    else:
        plan = json.loads(result.stdout)
        assert plan["cases"] == 1 and plan["measurements"] == 9
        assert plan["call"]["columns"] == [4096, 8, 8]
        assert plan["call"]["dtypes"] == ["bfloat16", "float32", "int32"]
        assert plan["call"]["shard_rows"] == [16] * 32 and plan["call"]["calls_per_forward"] == 3
        assert plan["bytes"] == [132096, 528384]
        assert plan["group_ranks"] == [[r, r + 8, r + 16, r + 24] for r in range(8)]


@pytest.mark.parametrize("change", [
    {"grid": {"cuda_graph_batch_sizes": [8], "native_call_names": ["moe_dispatch_all_gatherv_bf16"]}},
    {"grid": {"cuda_graph_batch_sizes": [16, 16], "native_call_names": ["moe_dispatch_all_gatherv_bf16"]}},
    {"grid": {"cuda_graph_batch_sizes": [16]}},
    {"grid": {"cuda_graph_batch_sizes": [16], "native_call_names": ["moe_dispatch_all_gatherv_fp8"]}},
    {"grid": {"native_call_names": ["moe_dispatch_all_gatherv_bf16"], "scenarios": [dict(
        name="graph_decode_b16", tokens_per_dp_rank=[16] * 4, logit_rows_per_dp_rank=[16] * 4,
        cuda_graph=True, active_dp_rails=[0])]}},
    {"diagnostic_repeats": 1}, {"passes": 1}, {"phases": [{"name": "before5", "calls_per_repeat": 1}]},
])
def test_wrong_selection_is_rejected_on_cpu(config, change):
    with pytest.raises(ValueError):
        diag.plan_case({**config, **change})


def test_wrong_topology_is_rejected_on_cpu(config):
    config["engine"]["data_parallel_size"] = 2
    with pytest.raises(ValueError, match="TP8/DP4/PP1"):
        diag.plan_case(config)


def test_nonroot_rank_joins_preflight_and_preserves_root_records(monkeypatch, config):
    run_fake(monkeypatch, config)
    output = Path(config["output_dir"])
    before = {name: (output / name).read_bytes() for name in (
        "plan.json", "measurements.jsonl", "queued_diagnostics.jsonl")}
    runner = run_fake(monkeypatch, config, rank=19)
    assert len(runner.numeric) == 9 and len(runner.replays) == 27
    assert sum(action == "preflight" for action, _ in runner.order) == 9 * 4
    assert before == {name: (output / name).read_bytes() for name in before}
    assert len(list(output.glob("rank19_*.trace.json"))) == 9


def test_runtime_receipt_error_is_soft_and_retained_per_rank(monkeypatch, config):
    run_fake(monkeypatch, config, failure="runtime")
    plan = json.loads((Path(config["output_dir"]) / "plan.json").read_text())
    assert len(plan["per_rank_runtime"]) == 32
    assert all("runtime receipt failed" in r["errors"][0] for r in plan["per_rank_runtime"])
    assert len(read_rows(config, "measurements.jsonl")) == 9
    assert len(read_rows(config, "queued_diagnostics.jsonl")) == 9

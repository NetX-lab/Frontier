"""The NCCL exchange, its H200 payloads and the native benchmark output on CPU."""
import csv
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from frontier.profiling.collectives import vllm_collective_benchmark as benchmark
from frontier.profiling.collectives.all_to_allv import all_to_allv_plan, case_manifest, validated_measurements
from frontier.profiling.collectives.vllm_forward_collectives import AllToAllvCall, ServingParallelism, call_bytes
from tests.comparison.calibration.htsim_all_to_allv import DEFINITIONS
from tests.integration.dsv4_operator_costs.dispatch_arms.worker import pass_benchmark
from tests.integration.step5_comm.submit import resource_arguments
from tests.unit.test_collective_benchmark_helpers import _parallel, _runner
from tests.unit.vllm_version_fixtures import matching_vllm


def job_for(n):
    return json.loads((DEFINITIONS / f"h200_ep{n}/run.json").read_text())


@pytest.mark.parametrize("n,sizes", [
    (16, [8264, 131072, 6346752, 50397184, 100663296]),
    (32, [8264, 262144, 6346752, 50528256, 100794368, 151060480, 201326592]),
])
def test_all_payloads_and_realized_matrices(n, sizes):
    job = job_for(n)
    config = pass_benchmark(job, job["passes"][0], Path("clean"))
    model = json.loads(Path(config["model_config"]).read_text())
    parallel = ServingParallelism.from_engine(config["engine"])
    plan = all_to_allv_plan(model, parallel, config)
    manifest = case_manifest(config, plan, range(n))
    assert manifest["prices"] == {"regime": "clean", "sweeps": [0, 1, 2]}
    assert manifest["timing_regime"] == "clean" and manifest["run_id"] == job["run_id"]
    cases = manifest["cases"]
    assert [(c["nominal_bytes"], c["family"]) for c in cases] == [
        (b, family) for b in sizes for family in ("uniform", "heavy_pair", "routing")]
    for case in cases:
        b, matrix = case["nominal_bytes"], case["matrix"]
        assert case["participants"] == list(range(n))
        assert len(matrix) == n and all(len(row) == n and row[i] == 0 for i, row in enumerate(matrix))
        assert case["row_bytes"] == list(map(sum, matrix))
        assert case["column_bytes"] == list(map(sum, zip(*matrix)))
        assert case["group_bytes"] == sum(case["row_bytes"]) == sum(case["column_bytes"])
        pairs = [v for i, row in enumerate(matrix) for j, v in enumerate(row) if i != j]
        assert (len(set(pairs)) == 1) == (case["family"] == "uniform")
        if case["family"] == "uniform":
            assert set(pairs) == {b // (n - 1)}
        elif case["family"] == "heavy_pair":
            assert sum(v > 0 for v in pairs) == 1
            assert matrix[0][8] == case["group_bytes"] == n * (n - 1) * (b // (n - 1))
        else:
            assert case["routing_seed"] == 28 and case["bytes_per_token"] == 8192
            assert all(v % 8192 == 0 for v in pairs)
            assert 0 < case["group_bytes"] <= n * b
    assert plan == all_to_allv_plan(model, parallel, config)
    config["grid"]["all_to_allv"]["routing_seed"] = 29
    changed = all_to_allv_plan(model, parallel, config)
    assert all(a.matrix != b.matrix for (_, a), (_, b) in zip(plan, changed) if a.family == "routing")


@pytest.mark.parametrize("n", [16, 32])
def test_submitted_price_sweeps_use_clean_logging_and_one_eager_exchange(n):
    job = job_for(n)
    stage, = job["passes"]
    config = pass_benchmark(job, stage, Path("clean"))
    env = {**resource_arguments(job)["envs"], **stage["envs"]}
    assert (env["NCCL_DEBUG"], env["NCCL_DEBUG_SUBSYS"]) == ("INFO", "INIT,NET,GRAPH")
    assert config["timing_regime"] == config["prices"]["regime"] == "clean"
    assert config["record_tuning_spans"] is False and config["calls_per_repeat"] == 1
    assert config["prices"]["sweeps"] == list(range(config["passes"])) == [0, 1, 2]
    assert config["gpus_per_node"] == job["gpus_per_node"] == job["resources"]["gpu"]


def test_heavy_pair_follows_worker_allocation_even_with_a_stale_grid_value():
    job = job_for(16)
    job["gpus_per_node"] = job["resources"]["gpu"] = 4
    job["resources"]["replica"] = 4
    job["benchmark"]["grid"]["all_to_allv"]["gpus_per_server"] = 8
    config = pass_benchmark(job, job["passes"][0], Path("clean"))
    plan = all_to_allv_plan(json.loads(Path(config["model_config"]).read_text()),
                           ServingParallelism.from_engine(config["engine"]), config)
    assert all(c.matrix[0][4] == sum(c.shard_rows) > 0 for _, c in plan if c.family == "heavy_pair")


@pytest.mark.parametrize("backend", ["nccl", "cuda:nccl", "cpu:gloo,cuda:nccl", "cpu:nccl,cuda:gloo"])
def test_all_ranks_time_and_profile_one_preallocated_exchange(monkeypatch, backend):
    matrix = ((0, 0, 7, 0), (0, 0, 3, 0), (0, 0, 0, 0), (0, 0, 0, 0))
    call = AllToAllvCall("c", "all_to_allv", "ep", 0, (1,), ("uint8",), (7, 3, 0, 0), 1, "test",
                         matrix=matrix, family="test", nominal_bytes=10)
    wrapper = "vllm.distributed.device_communicators.pynccl_wrapper"
    monkeypatch.setitem(sys.modules, wrapper, NS(NCCLLibrary=type("Lib", (), {"ncclReduce": None})))
    for rank in range(4):
        runner = _runner(_parallel(tp=2, dp=2), rank)
        runner.groups["ep"].rank_in_group = rank
        events = []
        def allocate(shape, *, dtype, device):
            events.append(("allocate", shape, dtype, device))
            return object()
        def exchange(dest, source, *, input_split_sizes, output_split_sizes, group):
            assert input_split_sizes == list(matrix[rank])
            assert output_split_sizes == [row[rank] for row in matrix]
            assert group == "ep_device"
            events.append(("exchange", id(source), id(dest)))
        runner.torch = NS(empty=allocate, uint8="uint8", cuda=NS(synchronize=lambda: None),
            distributed=NS(barrier=lambda **kw: None, get_backend=lambda g: backend, all_to_all_single=exchange),
            profiler=NS(ProfilerActivity=NS(CPU="cpu", CUDA="cuda"),
                        profile=lambda **kw: nullcontext(NS(events=lambda: []))))
        with pytest.raises(ValueError, match="one eager call"):
            runner.prepare(call)
        runner.settings["calls_per_repeat"] = 1
        with pytest.raises(ValueError, match="one eager call"):
            runner.prepare(replace(call, captured=True))
        if backend == "cpu:nccl,cuda:gloo":
            with pytest.raises(ValueError, match="NCCL device group"):
                runner.prepare(call)
            assert not events
            continue
        def time_call(call, run):
            outgoing, incoming = call_bytes(call, runner.parallel, rank)
            assert events[:2] == [("allocate", (n,), "uint8", runner.device) for n in (outgoing, incoming)]
            warmup, = events[2:]
            events.clear()
            run()
            assert events == [warmup]  # same two buffers, only one send/receive in the timed region
            return {}
        runner.time_call = time_call
        receipts = []
        runner.gather = receipts.append
        runner.measure(NS(name="s"), call)
        assert receipts == [{"bytes": (sum(matrix[rank]), sum(row[rank] for row in matrix))}]
        events.clear()
        runner.kernel_names(call)
        assert len(events) == 4 and events[-1] == events[-2] and events[-1][0] == "exchange"
        assert receipts[-1]["rank"] == rank
    assert benchmark.last_entry([[100, 3], [1, 170], [150, 50], [1, 1]], [[0, 1, 2, 3]], 1) == [150, 170]


def synthetic_run(job, monkeypatch, *, times=None, regime="clean", rank_logging=None):
    """Exercise the normal plan, sweep loop, timing records, sidecar and summary writer."""
    root = Path(job["output_dir"])
    stage = dict(job["passes"][0], name=regime)
    config = pass_benchmark(job, stage, root / regime)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / f"{regime}-config.json"
    config_path.write_text(json.dumps(config))
    class Runner:
        rank = 0
        instance_cpu = None
        device = "cuda:0"
        torch = NS(
            __version__="2.9.0",
            version=NS(cuda="12.8", hip=None),
            distributed=NS(barrier=lambda **kw: None),
            cuda=NS(
                is_available=lambda: True,
                get_device_name=lambda *_: "NVIDIA H200",
                get_device_capability=lambda *_: (9, 0),
            ),
        )
        _last_kernel_evidence = {}
        def __init__(self, parallel, settings, **kw):
            self.runner = _runner(parallel)
            self.groups = self.runner.groups
            self.hosts = [f"host{r // 8}" for r in range(parallel.world_size)]
            self.sweeps = {}
        def attest_runtime(self, *, vllm_version, **kw):
            return {"_mock_vllm_version": vllm_version}
        def gather(self, value):
            if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], dict) and "_mock_vllm_version" in value[0]:
                from frontier.config.vllm_versions import VLLM_VERSIONS
                from frontier.profiling.common.worker_attestation import attest_worker_runtime
                from frontier.provenance.contract import DeclaredInstrumentation
                vver = value[0]["_mock_vllm_version"]
                spec = VLLM_VERSIONS[vver]
                versions = {
                    "vllm": spec.installed_version,
                    "torch": "2.7.0" if vver == "v0.10.2" else "2.9.0",
                    "torch_cuda": "12.6" if vver == "v0.10.2" else "12.8",
                    "torch_hip": None,
                    "triton": "3.0.0" if vver == "v0.10.2" else "3.5.1",
                    "flashinfer_python": "0.3.0" if vver == "v0.10.2" else "0.6.4",
                    "flashinfer": "0.3.0" if vver == "v0.10.2" else "0.6.4",
                    "deep_gemm": None if vver == "v0.10.2" else "2.1.0",
                    "amd_aiter": None,
                    "aiter": None,
                }
                return [
                    (
                        attest_worker_runtime(
                            vllm_version_label=vver, op_family="collectives", mode="native",
                            executed_provider="vllm_group_coordinator",
                            declared_instrumentation=DeclaredInstrumentation(kind="collective_observer", hooks=("CollectiveRunner",)),
                            worker_kind="torchrun_rank", global_rank=r, local_rank=r % 8,
                            node_rank=r // 8, node_id=self.hosts[r], platform="cuda",
                            torch_module=self.torch, runtime_versions=versions,
                            device_name="NVIDIA H200", device_capability="9.0",
                            device_uuid=f"GPU-mock-{r}",
                        ).to_dict(),
                        None,
                    )
                    for r in range(len(self.hosts))
                ]
            if isinstance(value, dict):
                peers = [{**value, **(rank_logging or {}).get(rank, {})} for rank in range(1, len(self.hosts))]
                return [value, *peers]
            return [value] * len(self.hosts)
        def communicators(self):
            return dict(hosts=self.hosts, group_ranks={"ep": self.groups["ep"].ranks}, vllm="0.28.0",
                        nccl_environment={name: os.environ[name] for name in ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS")})
        def participates(self, *args):
            return True
        def tuning_marker(self, *args):
            pass
        def measure(self, scenario, call):
            sweep = self.sweeps.get(scenario.name, 0)
            self.sweeps[scenario.name] = sweep + 1
            us = times(scenario.name, sweep) if times else 100.0
            n = len(call.matrix)
            data = [{"bytes": call_bytes(call, self.runner.parallel, r)} for r in range(n)]
            samples = [[us] * config["repeats"] for _ in range(n)]
            return dict(self.runner.call_record(scenario, call, data), calls_per_repeat=1,
                        per_rank_call_us=samples, per_rank_launch_call_us=samples,
                        per_rank_queue_held=[[False] + [True] * (config["repeats"] - 1) for _ in range(n)])
        def kernel_names(self, *args):
            return ["ncclDevKernel_SendRecv"]
    with monkeypatch.context() as patch:
        patch.setattr(benchmark, "CollectiveRunner", Runner)
        matching_vllm(patch, "v0.28.0")
        patch.setenv("NCCL_DEBUG", "INFO")
        patch.setenv("NCCL_DEBUG_SUBSYS", "INIT,NET,GRAPH" if regime == "clean" else "TUNING")
        for name, value in (rank_logging or {}).get(0, {}).items():
            patch.setenv(name, value)
        patch.setenv("NCCL_DEBUG_FILE", str(root / "unused-nccl.log"))
        patch.setattr(sys, "argv", ["benchmark", "--config", str(config_path), "--vllm_version", "v0.28.0"])
        benchmark.main()
    return root / regime


def test_raw_records_require_every_native_call_field(tmp_path, monkeypatch):
    directory = synthetic_run(dict(job_for(16), output_dir=str(tmp_path)), monkeypatch)
    config = json.loads((directory / "plan.json").read_text())["config"]
    manifest = json.loads((directory / "case_manifest.json").read_text())
    with (directory / "measurements.jsonl").open() as stream:
        record = json.loads(next(stream))
    for name, wrong in dict(dtypes=["bfloat16"], columns=[True], source="other", op="all_reduce", group="tp",
                            cuda_graph=None, calls_per_repeat=True).items():
        with pytest.raises(ValueError, match="native|signature"):
            next(validated_measurements([{**record, name: wrong}], manifest, config))
        with pytest.raises(ValueError, match="signature"):
            next(validated_measurements([{k: v for k, v in record.items() if k != name}], manifest, config))


@pytest.mark.parametrize("defect", [None, "missing", "duplicate", "conflict"])
def test_three_sweeps_resummarize_with_run_and_scenario_matrices(tmp_path, monkeypatch, defect):
    job = job_for(16)
    job["output_dir"] = str(tmp_path)
    directory = synthetic_run(job, monkeypatch)
    manifest_path = directory / "case_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    path = directory / "summary.csv"
    original = path.read_bytes()
    if defect:
        cases = manifest["cases"]
        if defect == "missing":
            cases.pop()
        elif defect == "duplicate":
            cases.append(cases[0])
        else:
            cases[0]["matrix"] = cases[1]["matrix"]
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="manifest|Duplicate matrix"):
            benchmark.resummarize(directory)
        assert path.read_bytes() == original
    else:
        # Mapping order is immaterial; participant and matrix order are not.
        manifest["cases"].reverse()
        manifest_path.write_text(json.dumps(manifest))
        benchmark.resummarize(directory)
        assert path.read_bytes() == original
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 45 and len(rows[0]) == 32
        assert {r["call"] for r in rows} == {"ep_all_to_allv"}
        for c in manifest["cases"]:
            assert {r["pass"] for r in rows if r["scenario"] == c["scenario"]} == {"0", "1", "2"}

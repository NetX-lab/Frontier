"""CPU coverage of P1 native planning, events, rank statistics and export."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
import itertools
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.profiling.collectives import step5_decode_sequence as sequence
from frontier.profiling.collectives.step5_decode_sequence_profile import (
    kernel_identity, profiled_group_statistics,
)
from frontier.profiling.collectives.step5_decode_sequence_runner import SequenceRunner, absolute_kernels
from frontier.profiling.collectives.vllm_collective_benchmark import CollectiveRunner
from frontier.profiling.collectives.vllm_forward_collectives import (
    ModelShape, ServingParallelism, ForwardScenario, call_bytes, forward_collectives,
)
from tests.integration.step5_pd import native_decode_critical_path as native
from tests.integration.step5_pd.decode_sequence_admission import compare_profiles

VLLM_VERSION = "step-5-preview"


SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "integration/step5_pd"
FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures/vllm_versions/step-5-preview/decode_sequence"

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "data/config/models/stepfun-ai__Step-5-Preview.json"
TEMPLATE_PATH = FIXTURE_ROOT / "decode_sequence_template_dp4_b16.json"


def engine(dp):
    return dict(tensor_parallel_size=8, data_parallel_size=dp, pipeline_parallel_size=1,
                enable_expert_parallel=True, all2all_backend="allgather_reducescatter",
                dtype="bfloat16", async_scheduling=False, disable_custom_all_reduce=False)


def make_case(dp=4, width=16, scales=(1., 1.), *, scenario=None, calls=None, template=None):
    model = ModelShape.from_hf_config(json.loads(MODEL_PATH.read_text()))
    parallel = ServingParallelism.from_engine(engine(dp))
    scenario = scenario or ForwardScenario(f"graph_decode_b{width}", (width,) * dp, (width,) * dp, True)
    calls = calls or forward_collectives(model, parallel, scenario, native_call_names=sequence.NATIVE_CALL_NAMES)
    case = sequence.map_sequence(template or json.loads(TEMPLATE_PATH.read_text()), model, parallel,
                                 scenario, calls, spin_scale=scales[0], expert_gap_scale=scales[1])
    return case, model, parallel, calls


def config(dp=4):
    return dict(engine=engine(dp), gpus_per_node=8, model_config=str(MODEL_PATH),
                output_dir="unused", warmup_calls=3, repeats=30, calls_per_repeat=5,
                passes=3, shuffle_seed=20261102,
                grid=dict(cuda_graph_batch_sizes=list(sequence.WIDTHS),
                          native_call_names=list(sequence.NATIVE_CALL_NAMES)),
                decode_sequence=dict(template=str(TEMPLATE_PATH), cases=[
                    dict(scenario=f"graph_decode_b{w}", spin_scale=s, expert_gap_scale=e)
                    for w, s, e in [(w, 1., 1.) for w in sequence.WIDTHS] +
                                  [(16 if dp == 4 else 32, s, e) for s, e in sequence.SENSITIVITY_SCALES]]))


@pytest.mark.parametrize("dp,width,scales", list(itertools.product(
    sequence.DP_SIZES, sequence.WIDTHS, ((1., 1.), *sequence.SENSITIVITY_SCALES))))
def test_real_model_maps_full_native_sequence(dp, width, scales):
    case, model, parallel, calls = make_case(dp, width, scales)
    assert len(case.positions) == 450
    assert case.describe()["position_counts_per_call"] == {sequence.TP_OP: 273,
        sequence.FP8_DISPATCH: 85, sequence.BF16_DISPATCH: 3, sequence.COMBINE: 88, "logits_all_gather": 1}
    assert len({c.name for c in calls}) == 10
    assert len(model.moe_layer_ids()) == 88
    for i, p in enumerate(case.positions):
        if p.op == sequence.COMBINE_OP:
            assert case.positions[i + 1].op == sequence.TP_OP
        assert p.call.captured
    assert sum(p.op == sequence.DISPATCH_OP and p.call.name == sequence.FP8_DISPATCH
               for p in case.positions) == 85
    template = json.loads(TEMPLATE_PATH.read_text())
    expected = sum(p["gap_before_us"] * scales[0] * (scales[1] if p["op"] == sequence.COMBINE_OP else 1)
                   for p in template["positions"])
    assert case.describe()["gap_total_us"] == pytest.approx(expected)
    assert parallel.world_size == dp * 8


@pytest.mark.parametrize("mutation,error", [
    ("four_calls", "all ten"), ("tp_bytes", "identical bytes"),
    ("call_counts", "calls_per_forward"), ("position_counts", "position counts"),
    ("combine_order", "directly followed"), ("negative_gap", "gaps"),
    ("nan_gap", "gaps"), ("first_gap", "first gap"),
    ("inactive_rank", "Every rank"), ("eager", "CUDA graph"),
    ("inactive_rail", "Every rank"), ("zero_logits", "all ten"),
])
def test_template_plan_fail_fast(mutation, error):
    case, model, parallel, calls = make_case()
    template = json.loads(TEMPLATE_PATH.read_text())
    scenario = case.scenario
    if mutation == "four_calls":
        calls = [c for c in calls if c.name in ("attention_all_reduce", *sequence.EXPORTED_CALLS)]
    elif mutation == "tp_bytes":
        calls = [replace(c, columns=(4097,)) if c.name == "attention_all_reduce" else c for c in calls]
    elif mutation == "call_counts":
        calls = [replace(c, calls_per_forward=84) if c.name == sequence.FP8_DISPATCH else c for c in calls]
    elif mutation == "position_counts":
        template["positions"].pop()
    elif mutation == "combine_order":
        template["positions"][10], template["positions"][13] = template["positions"][13], template["positions"][10]
    elif mutation in ("negative_gap", "nan_gap", "first_gap"):
        template["positions"][0]["gap_before_us"] = {"negative_gap": -1, "nan_gap": float("nan"), "first_gap": 1}[mutation]
    elif mutation == "inactive_rank":
        calls = [replace(c, shard_rows=(0, *c.shard_rows[1:])) if c.name == sequence.COMBINE else c for c in calls]
    elif mutation == "eager":
        scenario = replace(scenario, cuda_graph=False)
    elif mutation == "inactive_rail":
        scenario = replace(scenario, active_dp_rails=(0,))
    else:
        scenario = replace(scenario, logit_rows_per_dp_rank=(0,) * 4)
        calls = forward_collectives(model, parallel, scenario, native_call_names=None)
    with pytest.raises(ValueError, match=error):
        sequence.map_sequence(template, model, parallel, scenario, calls)


@pytest.mark.parametrize("dp", [2, 4])
def test_list_cases_without_torch_and_rejects_item5_four_calls(tmp_path, dp):
    path = tmp_path / "benchmark.json"
    cfg = config(dp)
    path.write_text(json.dumps(cfg))
    command = [sys.executable, "-B", "-m", "frontier.profiling.collectives.vllm_collective_benchmark",
               "--vllm_version", VLLM_VERSION, "--config", str(path), "--list-cases"]
    run = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    plans = [json.loads(l.partition(" ")[2]) for l in run.stdout.splitlines() if l.startswith("decode_sequence ")]
    assert len(plans) == 11
    assert len({r["scenario"] for r in plans}) == 7
    assert sum(r["spin_scale"] != 1 or r["expert_gap_scale"] != 1 for r in plans) == 4
    assert plans[4]["gap_total_us"] == pytest.approx(19979.47)
    cfg["grid"]["native_call_names"] = ["attention_all_reduce", *sequence.EXPORTED_CALLS]
    path.write_text(json.dumps(cfg))
    run = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert run.returncode != 0
    assert "all ten native_call_names" in run.stderr
    assert "torch" not in run.stderr


def offsets(ref, dispatch, combine, arrival):
    r1 = ref + arrival
    return dict(ref=ref, a0=ref + 10, a1=ref + 10 + dispatch, r0=r1 - combine, r1=r1, t1=r1 + 5)


def test_critical_rank_uses_local_reference_and_layer_means():
    ranks = [dict(rank=rank, outer_us=2000, layers=[
        offsets(1 if rank % 2 == 0 else 0, 10 if rank % 2 == 0 else 20, 30, 101 if rank % 2 == 0 else 101.5),
        offsets(1000, 30 if rank % 2 == 0 else 40, 50, 200 if rank % 2 == 0 else 190)]) for rank in range(4)]
    result = sequence.replay_statistics(ranks, (sequence.FP8_DISPATCH, sequence.BF16_DISPATCH), tp_size=2, dp_size=2)
    assert [s["critical_rank"] for s in result["critical_ranks"]] == [1, 0, 3, 2]
    assert result["calls"] == {sequence.FP8_DISPATCH: 20, sequence.BF16_DISPATCH: 30, sequence.COMBINE: 40}
    shifted = deepcopy(ranks)
    for rank in shifted:
        rank["outer_us"] += rank["rank"] * 2000
        for layer in rank["layers"]:
            for name in sequence.EVENT_NAMES:
                layer[name] += rank["rank"] * 2000
    assert sequence.replay_statistics(shifted, (sequence.FP8_DISPATCH, sequence.BF16_DISPATCH), tp_size=2, dp_size=2) == result
    ranks[0]["layers"][0]["t1"] = ranks[0]["layers"][0]["r1"] - 1
    with pytest.raises(ValueError, match="not ordered"):
        sequence.replay_statistics(ranks, (sequence.FP8_DISPATCH, sequence.BF16_DISPATCH), tp_size=2, dp_size=2)


def small_profile():
    exports = []
    for dp in range(2):
        for tp in range(2):
            ref = 11 if tp == 0 else 10
            combine_end = 112 if tp == 0 else 111.5
            # Native selects TP0 at 111; P1 selects TP1 (101.5 > 101).
            ks = [[0, ref, "AllReduce", "kernel"],
                  [20, 10 if tp == 0 else 20, "AllGather", "kernel"],
                  [80, combine_end - 80, "ReduceScatter", "kernel"],
                  [111 if tp == 0 else 110.5, 10, "AllReduce", "kernel"],
                  [130, 2, "AllReduce", "kernel"], [140, 2, "AllReduce", "kernel"],
                  [150, 2, "AllGather", "kernel"]]
            exports.append(dict(dp=dp, tp=tp, steps=[dict(ts=0, context=False, decode=1, kernels=ks)]))
    return exports


def test_profiled_p1_and_native_rules_with_overlap_use_native_analyzer():
    result = compare_profiles(small_profile(), (sequence.FP8_DISPATCH,), dp_size=2, tp_size=2, max_offset_us=5)
    stats = result["steps"][0]
    assert stats["rule_disagreement_fraction"] == 1
    assert stats["p1"]["raw"][sequence.FP8_DISPATCH] == 20
    assert stats["native"]["raw"][sequence.FP8_DISPATCH] == 10
    assert stats["p1"]["raw"][sequence.COMBINE] == 31.5
    assert stats["p1"]["clipped"][sequence.COMBINE] == 30.5
    assert stats["native"]["raw"][sequence.COMBINE] == 32
    assert stats["native"]["clipped"][sequence.COMBINE] == 31
    for phases in result["native_phases"]:
        assert phases["closure_error_us"] == pytest.approx(0)
        assert (phases["phases_ms"]["dp_reduce_scatter"] +
                phases["phases_ms"]["dp_reduce_scatter_wait_estimate"]) * 1000 == pytest.approx(31)
    assert result["matched_groups"] == 1


def preflight_readings():
    return [dict(delay_us=d, e0_us=d + 3, e1_us=d + 503, outer_us=d + 505)
            for d in sequence.PREFLIGHT_DELAYS_US]


def test_preflight_checks_refreshed_outer_offsets_and_exact_interval():
    readings = preflight_readings()
    assert sequence.validate_preflight(readings)["passed"]
    stale = [dict(r, e0_us=203, e1_us=703) for r in readings]
    with pytest.raises(ValueError, match="refresh"):
        sequence.validate_preflight(stale)
    bad = deepcopy(readings)
    bad[2]["e1_us"] += 10
    bad[2]["outer_us"] += 20
    with pytest.raises(ValueError, match="sleep interval"):
        sequence.validate_preflight(bad)
    bad[2]["e1_us"] = float("nan")
    with pytest.raises(ValueError, match="finite/ordered"):
        sequence.validate_preflight(bad)


def test_sequence_summary_uses_call_record_bytes_sample_std_and_domain():
    case, _, parallel, _ = make_case()
    call = next(p.call for p in case.positions if p.call.name == sequence.COMBINE)
    runner = object.__new__(CollectiveRunner)
    runner.parallel, runner.instance = parallel, 0
    runner.groups = {"dp": SimpleNamespace(world_size=4)}
    record = runner.call_record(case.scenario, call,
                               [{"bytes": call_bytes(call, parallel, r)} for r in range(parallel.world_size)])
    row = sequence.sequence_summary(record, [10, 20, 30], case, 1, ["ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL"])
    assert row["std_us"] == 10
    assert row["cv"] == .5
    assert row["timing_domain"] == "decode_sequence_critical_rail"
    assert row["op"] == "reduce_scatterv_into_output"
    assert row["max_input_bytes"] == 16 * 4 * 4096 * 2
    assert row["concurrent_dp_rails"] == 8
    assert row["tokens_per_dp_rank"] == "16/16/16/16"


def test_capture_uses_global_context_all_variants_and_528_external_events():
    case, _, _, _ = make_case()
    captured, event_options, issues, sleeps = [], [], [], []
    @contextmanager
    def global_capture(device):
        captured.append(device)
        yield SimpleNamespace(stream="global-stream")
    @contextmanager
    def graph_capture(graph, stream):
        assert stream == "global-stream"
        yield
    class Event:
        def __init__(self, **options):
            event_options.append(options)
        def record(self):
            pass
    class Graph:
        def replay(self):
            pass
    prepared = {}
    for p in case.positions:
        name = p.call.name
        def issue(name=name):
            issues.append(name)
            return name
        prepared[case.scenario.name, name] = (issue, None)
    runner = SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event,
        CUDAGraph=Graph, graph=graph_capture, synchronize=lambda: None, _sleep=sleeps.append)),
        ps=SimpleNamespace(graph_capture=global_capture), device="cuda:0", _prepared_calls=prepared,
        sleep_cycles_per_us=2.)
    sequence_runner = SequenceRunner(runner, [case], Path("unused"))
    result = sequence_runner._prepare(case)
    assert set(result["graphs"]) == {"timed", "plain", "spin_only"}
    assert captured == ["cuda:0"] * 3
    assert len(issues) == 450 * 2
    assert len(event_options) == 528
    assert all(o == dict(enable_timing=True, external=True) for o in event_options)
    assert len(sleeps) == 3 * sum(case.gap_us(p) > 0 for p in case.positions)
    assert sequence_runner._prepare(case) is result
    assert len(captured) == 3


def test_kineto_export_requires_absolute_ns_without_relative_fallback():
    class Event:
        def device_type(self):
            return "CUDA"
        def name(self):
            return "kernel"
        def start_ns(self):
            return 1760000000000000000
        def end_ns(self):
            return self.start_ns() + 500000
    profile = SimpleNamespace(profiler=SimpleNamespace(kineto_results=SimpleNamespace(events=lambda: [Event()])))
    torch = SimpleNamespace(autograd=SimpleNamespace(DeviceType=SimpleNamespace(CUDA="CUDA")))
    kernels = absolute_kernels(profile, torch)
    assert kernels[0][:2] == [1760000000000000., 500.]
    class RelativeEvent:
        def device_type(self):
            return "CUDA"
        def name(self):
            return "kernel"
        time_range = SimpleNamespace(start=0, end=500)
    profile.profiler.kineto_results.events = lambda: [RelativeEvent()]
    with pytest.raises(AttributeError, match="start_ns"):
        absolute_kernels(profile, torch)


def test_kernel_identity_native_names_and_counts_are_per_rank():
    kernels = [[i, 1, name, "kernel"] for name, count in sequence.KERNEL_COUNTS.items() for i in range(count)]
    exports = [dict(dp=0, tp=0, steps=[dict(kernels=kernels)])]
    assert not kernel_identity(exports)
    alternate = deepcopy(exports)
    alternate[0]["steps"][0]["kernels"][0][2] += "128"
    assert kernel_identity(alternate)
    exports[0]["steps"][0]["kernels"].append([1000, 1, "ncclDevKernel_AllGatherV_RING_LL", "kernel"])
    assert kernel_identity(exports)


def test_weighted_delta_keeps_bf16_multiplicity():
    assert sequence.step_delta_us(10, 30, 20) == 2700


def test_gpu_repeat_reads_inner_events_after_outer_completion():
    recorded, completed = [], []
    class Event:
        def __init__(self, **kwargs):
            pass
        def record(self):
            recorded.append(self)
        def query(self):
            return False
        def synchronize(self):
            completed.append(self)
        def elapsed_time(self, other):
            assert completed == [recorded[-1]]
            return .05
    runner = object.__new__(CollectiveRunner)
    runner.torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event),
                                   distributed=SimpleNamespace(barrier=lambda **kw: None))
    runner.settings = dict(calls_per_repeat=5)
    reads = []
    value, _, _ = runner.gpu_repeat(lambda: None, SimpleNamespace(cpu_group="cpu"), 0,
        calls_per_repeat=1, read_events=lambda begin, end: reads.append(begin.elapsed_time(end)))
    assert value == 50
    assert reads == [.05]


def test_preflight_external_constructor_failure_has_no_fallback():
    def event(**kwargs):
        assert kwargs == dict(enable_timing=True, external=True)
        raise TypeError("external is unsupported in this image")
    runner = SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(Event=event)))
    with pytest.raises(TypeError, match="external is unsupported"):
        SequenceRunner(runner, [], Path("unused")).preflight()


@pytest.mark.parametrize("corrupt", [False, True])
def test_numerical_replay_checks_rank_order_and_sums(corrupt):
    import numpy as np
    case, _, parallel, _ = make_case(dp=2, width=1)
    class Tensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)
        @property
        def shape(self):
            return self.array.shape
        @property
        def ndim(self):
            return self.array.ndim
        @property
        def dtype(self):
            return self.array.dtype
        def to(self, dtype):
            return Tensor(self.array.astype(dtype))
        def copy_(self, other):
            self.array[:] = other.array
        def float(self):
            return self.array
    torch = SimpleNamespace(bfloat16=np.float32,
        full=lambda shape, value, **kw: Tensor(np.full(shape, value)),
        cat=lambda tensors, dim: Tensor(np.concatenate([t.array for t in tensors], axis=dim)),
        isfinite=np.isfinite, equal=np.array_equal, allclose=np.allclose,
        cuda=SimpleNamespace(synchronize=lambda: None))
    calls = {p.call.name: p.call for p in case.positions}
    issues, outputs = {}, {}
    groups = {name: SimpleNamespace(ranks=list(range(8)) if name == "tp" else [0, 8]) for name in ("tp", "dp")}
    for name, call in calls.items():
        input_rows = call.shard_rows[0] * (2 if call.op == "reduce_scatterv_into_output" else 1)
        inputs = [Tensor(np.zeros((input_rows, c))) for c in call.columns]
        issues[name] = SimpleNamespace(inputs=inputs)
        if call.op in ("all_gather", "all_gatherv"):
            parts = [Tensor(np.zeros((t.shape[0] * len(groups[call.group].ranks), t.shape[1])))
                     if call.dim == 0 else Tensor(np.zeros((t.shape[0], t.shape[1] * 8))) for t in inputs]
            outputs[name] = parts if call.op == "all_gatherv" else parts[0]
        else:
            outputs[name] = Tensor(np.zeros((call.shard_rows[0], call.columns[0])))
    def replay():
        for name, call in calls.items():
            peers = len(groups[call.group].ranks)
            out = outputs[name]
            if call.op in ("all_gather", "all_gatherv"):
                tensors = out if isinstance(out, list) else [out]
                for tensor, inp in zip(tensors, issues[name].inputs):
                    values = range(peers, 0, -1) if corrupt and name == sequence.FP8_DISPATCH else range(1, peers + 1)
                    tensor.array[:] = np.concatenate([np.full(inp.shape, value) for value in values], axis=call.dim)
            else:
                out.array[:] = sum(range(1, peers + 1))
    gathered = []
    runner = SimpleNamespace(torch=torch, rank=0, device="cuda:0", groups=groups,
                             gather=lambda value: gathered.append(value) or [value] * parallel.world_size)
    prepared = dict(calls=calls, issues=issues, outputs={"plain": outputs}, graphs={"plain": SimpleNamespace(replay=replay)})
    sequence_runner = SequenceRunner(runner, [case], Path("unused"))
    sequence_runner._numerical(case, prepared)
    assert sequence_runner.checks["numerical"][case.key]["passed"] is not corrupt
    assert gathered[0]["calls"][sequence.COMBINE]
    assert gathered[0]["calls"]["embedding_all_reduce"]
    assert gathered[0]["calls"]["logits_all_gather"]


def test_failed_preflight_reaches_gather_and_is_recorded():
    created = []
    class Event:
        def __init__(self, **kwargs):
            created.append(self)
        def record(self):
            pass
    def gpu_repeat(run, group, cycles, *, calls_per_repeat, read_events):
        # The captured interval is half the programmed sleep on this rank.
        e0, _ = created
        read_events(SimpleNamespace(elapsed_time=lambda event: .1 if event is e0 else .35), None)
        return 1000., False, 0.
    gathered = []
    runner = SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event,
        CUDAGraph=lambda: SimpleNamespace(replay=lambda: None), graph=lambda graph, stream: nullcontext(),
        synchronize=lambda: None, _sleep=lambda cycles: None)),
        ps=SimpleNamespace(graph_capture=lambda device: nullcontext(SimpleNamespace(stream=None))),
        device="cuda:0", sleep_cycles_per_us=2., groups={"ep": None}, gpu_repeat=gpu_repeat, rank=0,
        gather=lambda value: gathered.append(value) or [value, dict(value, passed=True)])
    sequence_runner = SequenceRunner(runner, [], Path("unused"))
    local = sequence_runner.preflight()
    assert gathered == [local]
    assert local["passed"] is False and "outside 1%" in local["error"]
    assert sequence_runner.checks["preflight"]["passed"] is False


def test_unqueued_replay_and_invalid_offsets_are_recorded_not_raised(tmp_path):
    case, _, parallel, _ = make_case(dp=2, width=1)
    def gpu_repeat(run, group, cycles, *, calls_per_repeat, read_events=None):
        if read_events:
            read_events(SimpleNamespace(elapsed_time=lambda event: event), None)
        return 100., False, 1.
    gathered = []
    runner = SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)),
        groups={"ep": None}, gpu_repeat=gpu_repeat, queue_sleep_cycles=lambda launches, group: 10,
        sleep_cycles_per_us=2., instance_rank=0, rank=0, parallel=parallel,
        gather=lambda value: gathered.append(value) or [dict(value, rank=r) for r in range(parallel.world_size)])
    # Negative event offsets lie outside the outer window on every rank.
    events = [{name: -index for index, name in enumerate(sequence.EVENT_NAMES)} for _ in case.layer_dispatch]
    prepared = dict(graphs={"timed": SimpleNamespace(replay=lambda: None)}, events=events)
    sequence_runner = SequenceRunner(runner, [case], tmp_path)
    with (tmp_path / "measurements.jsonl").open("w") as sequence_runner.measurements:
        records = sequence_runner._time_variant(case, prepared, "timed", 0)
    assert len(gathered) == len(records) == sequence.MEASURED_REPLAYS
    assert all(r["ranks"][0]["queue_held"] is False and "statistics" not in r for r in records)
    assert all("inside the outer window" in r["statistics_error"] for r in records)
    assert len(sequence_runner.checks["errors"]) == sequence.MEASURED_REPLAYS


def test_profile_export_error_reaches_gather_and_is_recorded(tmp_path):
    case, _, parallel, _ = make_case(dp=2, width=1)
    class Event:
        def device_type(self):
            return "CUDA"
        def name(self):
            return "kernel"
        def start_ns(self):
            return 0
        def end_ns(self):
            return 500
    profile = SimpleNamespace(profiler=SimpleNamespace(kineto_results=SimpleNamespace(events=lambda: [Event()])))
    torch = SimpleNamespace(autograd=SimpleNamespace(DeviceType=SimpleNamespace(CUDA="CUDA")),
        distributed=SimpleNamespace(barrier=lambda group: None), cuda=SimpleNamespace(synchronize=lambda: None),
        profiler=SimpleNamespace(ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda"),
                                 profile=lambda activities: nullcontext(profile)))
    gathered = []
    runner = SimpleNamespace(torch=torch, instance_cpu=None, instance_rank=0, rank=0, parallel=parallel,
        gather=lambda value: gathered.append(value) or [dict(value, dp=r // 8, tp=r % 8)
                                                         for r in range(parallel.world_size)])
    prepared = dict(graphs={"plain": SimpleNamespace(replay=lambda: None)})
    sequence_runner = SequenceRunner(runner, [case], tmp_path)
    with (tmp_path / "profiled.jsonl").open("w") as sequence_runner.profiled:
        records = sequence_runner._profile(case, prepared, sequence.PASSES - 1)
    assert len(gathered) == len(records) == sequence.PROFILE_REPLAYS
    assert all("Invalid absolute Kineto" in r["statistics_error"] and "statistics" not in r for r in records)
    assert len(sequence_runner.checks["errors"]) == sequence.PROFILE_REPLAYS

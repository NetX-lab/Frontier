"""CPU contracts for native inner attention and non-admitted collection."""
import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.profiling.attention import main
from frontier.profiling.attention.cli import parse_args
from frontier.profiling.attention.runners import inspect_attention_runner_spec
from frontier.profiling.attention.runners import native
from frontier.profiling.common import runtime_identity
from frontier.profiling.common.timer_stats_store import TimerStatsStore
from frontier.provenance.envelope import (
    extract_provenance_envelope, validate_provenance_envelope, ProvenanceEnvelopeError,
)

ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "tests/fixtures/attention/native_gqa_sweep.json"
VERSIONS = {"vllm": "0.28.0", "torch": "2.9.0", "torch_cuda": "12.8",
            "torch_hip": None, "triton": "3.5.1", "flashinfer-python": "0.6.4",
            "flashinfer": "0.6.4", "deep_gemm": "2.1.0"}


def test_native_grid_dry_run_rejects_insufficient_gpus(monkeypatch, tmp_path):
    args = [
        "attention",
        "--vllm_version",
        "v0.28.0",
        "--models",
        "llama3.1-8b",
        "--num_tensor_parallel_workers",
        "2",
        "--num_gpus",
        "1",
        "--disable_ray",
        "--dry_run",
        "--max_seq_len",
        "64",
        "--max_model_len",
        "64",
        "--output_dir",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="num_gpus >= tensor parallel size"):
        main.main()


@pytest.mark.parametrize("model", ["llama3.1-8b", "qwen3-a3b-30b-moe"])
def test_real_cli_selects_native_by_default_and_explicit_backend(model, capsys, monkeypatch):
    for explicit in ([], ["--attention_backend", "FLASH_ATTN"]):
        monkeypatch.setattr(sys, "argv", ["attention", "--vllm_version", "v0.28.0",
            "--models", model, "--num_tensor_parallel_workers", "1", "--dry_run", "--disable_ray", "--num_gpus", "1",
            "--sweep_file", str(SWEEP), *explicit])
        main.main()
        output = capsys.readouterr().out
        plan = json.loads(output[output.index("{\n"):])
        assert plan["runner_supported"]
        assert plan["attention_backend"] == "FLASH_ATTN"
        assert plan["execution_mode"] == "native"
        assert plan["executed_provider"] == "vllm_native_attention"
        assert plan["profiled_steps"] == 3


def test_older_cli_and_runner_choices_preserved():
    assert parse_args(["--vllm_version", "v0.10.2"]).attention_backend == "FLASHINFER"
    assert parse_args(["--vllm_version", "step-5-preview"]).attention_backend == "FLASHINFER"
    for backend, platform in (("FLASHINFER", "cuda"), ("VLLM_ROCM", "rocm")):
        spec = inspect_attention_runner_spec("v0.10.2", backend, platform=platform)
        assert spec.supported and spec.execution_mode == "standalone"
    for version in ("v0.28.0", "step-5-preview"):
        assert not inspect_attention_runner_spec(version, "FLASHINFER").supported
    assert not inspect_attention_runner_spec("v0.28.0", "FLASH_ATTN", platform="rocm").supported


def test_native_import_without_gpu_packages():
    code = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'vllm', 'flashinfer', 'ray'}:
        raise ImportError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from frontier.profiling.attention.runners import native
'''
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.fixture
def runtime(monkeypatch):
    """Mock the engine and device timing boundary; retain runner and attestation."""
    fake_torch = SimpleNamespace(distributed=None, float16="float16",
                                 bfloat16="bfloat16", float32="float32")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(main, "torch", None)
    monkeypatch.setattr(main, "require_profiling_dependencies", lambda *a: None)
    monkeypatch.setattr(main, "check_vllm_version", lambda *a: None)
    monkeypatch.setattr(main, "bind_vllm_op_adapter", lambda *a: None)
    monkeypatch.setattr(runtime_identity, "collect_runtime_versions", lambda: dict(VERSIONS))
    monkeypatch.setattr(runtime_identity, "collect_device_identity", lambda: ("NVIDIA H800", "9.0"))
    current_worker = [None]
    monkeypatch.setattr(runtime_identity, "collect_device_uuid",
                        lambda *a: f"GPU-native-test-{current_worker[0].local_rank}")
    calls = []
    selected = ["FLASH_ATTN"]
    builder_args = []
    def builder(**kwargs):
        builder_args.append(kwargs)
        return object()
    backend = SimpleNamespace(get_name=lambda: selected[0], get_builder_cls=lambda: builder)
    layer = SimpleNamespace(attn_backend=backend, layer_name="model.layers.0.self_attn.attn",
                            get_kv_cache_spec=lambda config: SimpleNamespace(block_size=16))
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"attn": layer}),
        parallel_config=SimpleNamespace(distributed_executor_backend="uni", world_size=1))
    class Worker(SimpleNamespace):
        pass

    worker = Worker(rank=0, local_rank=0, parallel_config=config.parallel_config,
        model_runner=SimpleNamespace(vllm_config=config, device="cuda",
                                    kv_cache_config=SimpleNamespace(num_blocks=32)))
    workers = [worker]
    engine_args = []
    class Engine:
        def __init__(self, **kwargs):
            engine_args.append(kwargs)
            module, _, name = kwargs["worker_extension_cls"].rpartition(".")
            extension = getattr(importlib.import_module(module), name)
            for current in workers:
                worker_class = type(current)
                if extension not in worker_class.__bases__:
                    for attr in dir(extension):
                        if not attr.startswith("__"):
                            assert not hasattr(worker_class, attr)
                    worker_class.__bases__ += (extension,)
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=lambda: calls.append("shutdown")))
        def collective_rpc(self, callback, args):
            if not isinstance(callback, str):
                raise TypeError(f"Object of type {type(callback)} is not serializable")
            calls.append(callback)
            results = []
            for current in workers:
                current_worker[0] = current
                # JSON admits only simple payloads, without a pickle fallback.
                wire_args = json.loads(json.dumps(args))
                result = getattr(current, callback)(*wire_args)
                results.append(json.loads(json.dumps(result)))
            return results
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine))
    def timing(worker, queries, cached, is_prefill, method, output):
        calls.append((queries, cached, is_prefill, method))
        op = "attn_prefill" if is_prefill else "attn_decode"
        return {"time_stats": TimerStatsStore.get_stats_from_times({op: [0.1 + worker._frontier_attention[3]] * 5}),
                "execution_form": "cuda_graph" if not is_prefill and method == "record_function" else "eager",
                "trace_path": None, "worker_rank": worker._frontier_attention[3]}
    monkeypatch.setattr(native, "measure_worker", timing)
    return SimpleNamespace(calls=calls, selected=selected, builder_args=builder_args, engine_args=engine_args, worker=worker, workers=workers)


def cli_args(output, method="cuda_event", model="qwen3-a3b-30b-moe"):
    return ["attention", "--vllm_version", "v0.28.0", "--models", model,
        "--num_tensor_parallel_workers", "1", "--num_gpus", "1", "--disable_ray",
        "--output_dir", str(output), "--device", "h800", "--allow_unverified_runtime",
        "--max_model_len", "128", "--max_seq_len", "64", "--max_batch_size", "4",
        "--sweep_file", str(SWEEP), "--profile_method", method, "--yes"]


@pytest.mark.parametrize("precision", [None, "BF16"])
@pytest.mark.parametrize("method", ["cuda_event", "record_function"])
@pytest.mark.parametrize("model", ["llama3.1-8b", "qwen3-a3b-30b-moe"])
def test_real_collection_writes_non_admitted_native_attestation(runtime, monkeypatch, tmp_path, method, model, precision):
    args = cli_args(tmp_path, method, model)
    if precision is not None:
        args += ["--precision", precision]
    monkeypatch.setattr(sys, "argv", args)
    main.main()
    assert runtime.calls.count("frontier_attention_prepare") == 1
    assert runtime.calls.count("frontier_attention_measure") == 3
    assert len(runtime.engine_args) == 1
    assert runtime.engine_args[0]["dtype"] == "bfloat16"
    timings = [call for call in runtime.calls if isinstance(call, tuple)]
    assert timings == [([16], [0], True, method), ([1, 1], [16, 32], False, method),
                       ([1, 8], [32, 16], True, method)]
    assert runtime.calls[-1] == "shutdown"
    assert runtime.builder_args[0]["layer_names"] == ["model.layers.0.self_attn.attn"]
    csv, = tmp_path.rglob("*.csv")
    rows = pd.read_csv(csv)
    assert len(rows) == 3
    assert set(rows.profiling_precision) == {"BF16"}
    assert set(rows.execution_mode) == {"native"}
    assert set(rows.executed_provider) == {"vllm_native_attention"}
    assert rows.loc[rows.sweep_row_id == "mixed", "time_stats.attn_decode.median"].isna().all()
    sidecar, = tmp_path.rglob("*_provenance.json")
    payload = json.loads(sidecar.read_text())
    assert payload["verification_status"] == "unverified_debug"
    assert payload["precision"] == "BF16"
    envelope = extract_provenance_envelope(payload)
    assert envelope.verification_status == "quarantined_debug"
    assert envelope.execution_mode == "native"
    assert envelope.extra_metadata["attention_backend"] == "FLASH_ATTN"
    receipt, = envelope.participant_receipts
    assert receipt.runtime_versions == VERSIONS
    assert receipt.executed_provider == "vllm_native_attention"
    assert "attention_backend=FLASH_ATTN" in receipt.declared_instrumentation.hooks
    with pytest.raises(ProvenanceEnvelopeError):
        validate_provenance_envelope(envelope, require_admissible_for_timing=True)
    assert not list(tmp_path.rglob("CURRENT*"))
    assert not list(tmp_path.rglob("COMMITTED*"))


def test_backend_mismatch_stops_before_measurement(runtime, monkeypatch, tmp_path):
    runtime.selected[0] = "FLASHINFER"
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path))
    with pytest.raises(RuntimeError, match="backend mismatch"):
        main.main()
    assert runtime.calls == ["frontier_attention_prepare", "shutdown"]
    assert not runtime.builder_args
    assert not list(tmp_path.rglob("*.csv"))


def test_native_still_requires_explicit_diagnostic_opt_in(monkeypatch, tmp_path):
    args = cli_args(tmp_path)
    args.remove("--allow_unverified_runtime")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(RuntimeError, match="qualification"):
        main.main()
    assert not list(tmp_path.rglob("*.csv"))


@pytest.mark.parametrize("model, expert_parallel", [("qwen3-a3b-30b-moe", True), ("llama3.1-8b", False)])
@pytest.mark.parametrize("dtype, expected", [("fp16", "float16"), ("bf16", "bfloat16")])
def test_engine_uses_exact_model_config_and_preserves_native_policy(monkeypatch, tmp_path, dtype, expected, model, expert_parallel):
    seen = {}
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kw: seen.update(kw)))
    args = parse_args(cli_args(tmp_path)[1:])
    native.build_engine(args, model, 2, dtype, args.max_batch_size)
    assert seen["dtype"] == expected
    assert seen["worker_extension_cls"] == (
        "frontier.profiling.attention.runners.native.NativeAttentionWorkerExtension")
    assert seen["tensor_parallel_size"] == 2
    assert seen["data_parallel_size"] == 1
    assert seen["enable_expert_parallel"] is expert_parallel
    assert (Path(seen["model"]) / "config.json").read_bytes() == (ROOT / f"data/config/models/{model}.json").read_bytes()
    assert seen["load_format"] == "dummy"
    assert seen["enable_prefix_caching"] is False
    assert not ({"attention_backend", "enable_chunked_prefill", "async_scheduling", "enforce_eager", "compilation_config"} & seen.keys())


def test_qwen_norm_has_one_priced_owner(monkeypatch):
    from frontier.profiling.linear_op import main as linear_main
    from frontier.profiling.common.model_config import ModelConfig
    monkeypatch.setattr(sys, "argv", ["linear", "--vllm_version", "v0.28.0", "--models", "qwen3-a3b-30b-moe",
                                  "--num_tensor_parallel_workers", "2", "--num_tokens_list", "16", "--dry_run"])
    args = linear_main.parse_args()
    plan = linear_main._dry_run(args, [16])["models"]["qwen3-a3b-30b-moe"]["plans"][0]
    assert ModelConfig.from_model_name("qwen3-a3b-30b-moe").use_qk_norm
    assert plan["enabled_ops"].count("attn_pre_proj") == 1
    assert not {"q_norm", "k_norm"} & set(plan["enabled_ops"])
    assert {"q_norm", "k_norm"} <= set(native.EXCLUDED_OPERATORS)
    tree = ast.parse((ROOT / "frontier/profiling/linear_op/linear_op_impl.py").read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and any(isinstance(child, ast.Attribute) and child.attr == "use_qk_norm" for child in ast.walk(node))
                 and node.name == "CausalSelfAttention")
    forward = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    scope = next(node for node in ast.walk(forward) if isinstance(node, ast.With)
                 and any(isinstance(item.context_expr, ast.Attribute) and item.context_expr.attr == "_attn_pre_proj_timer" for item in node.items))
    calls = [node.func.attr for node in ast.walk(scope) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert calls.count("q_norm") == calls.count("k_norm") == 1


def test_native_common_metadata_has_disjoint_pages_and_checks_capacity(monkeypatch):
    import numpy as np

    class Tensor:
        def __init__(self, values):
            self.values = np.array(values)
        def to(self, device):
            return self
    torch = SimpleNamespace(tensor=lambda values, **kw: Tensor(values), int32="int32", int64="int64")
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend",
                        SimpleNamespace(CommonAttentionMetadata=lambda **kw: SimpleNamespace(**kw)))
    metadata = native.make_common_metadata(torch, [1, 8], [32, 16], 16, 5, "cuda")
    assert metadata.query_start_loc_cpu.values.tolist() == [0, 1, 9]
    assert metadata.seq_lens.values.tolist() == [33, 24]
    assert metadata.block_table_tensor.values.tolist() == [[0, 1, 2], [3, 4, 0]]
    assert metadata.slot_mapping.values.tolist() == [32, *range(64, 72)]
    assert metadata.num_actual_tokens == 9
    with pytest.raises(ValueError, match="needs 5 KV blocks; engine allocated 4"):
        native.make_common_metadata(torch, [1, 8], [32, 16], 16, 4, "cuda")


def test_grid_collection_preserves_all_three_partitions(runtime, monkeypatch, tmp_path):
    from frontier.profiling.attention.standalone.attention_input import AttentionInput
    from frontier.profiling.attention.standalone.mixed_attention_input import MixedAttentionInput
    from frontier.profiling.attention.standalone.true_mixed_batch_input import TrueMixedBatchInput
    args = cli_args(tmp_path)
    index = args.index("--sweep_file")
    args = args[:index] + args[index + 2:] + ["--enable_mixed_prefill", "--enable_true_mixed"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(main, "_build_attention_plan_grids", lambda *a, **kw: (
        [AttentionInput(16, 0, 1, True), AttentionInput(0, 16, 2, False)],
        [MixedAttentionInput([8] * 6)],
        [TrueMixedBatchInput([8] * 5, [16] * 5, [32] * 4)]))
    monkeypatch.setattr(main, "get_max_num_blocks", lambda *a, **kw: 32)
    main.main()
    tables = {path.name: pd.read_csv(path) for path in tmp_path.rglob("*.csv")}
    assert set(tables) == {"attention.csv", "attention_mixed.csv", "attention_true_mixed.csv", "attention_combined.csv"}
    assert len(tables["attention_combined.csv"]) == 4
    assert len(runtime.engine_args) == 1
    assert runtime.engine_args[0]["max_num_seqs"] == 9
    assert runtime.calls.count("frontier_attention_prepare") == 1
    assert runtime.calls.count("shutdown") == 1
    assert len(list(tmp_path.rglob("*_provenance.json"))) == 4


def test_native_output_cannot_use_official_profiling_root(monkeypatch):
    args = cli_args(ROOT / "data/profiling/vllm/v0.28.0")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(Exception, match="allow_unverified_runtime|official|data/profiling/vllm"):
        main.main()


def test_native_collection_requires_one_physical_topology(runtime, monkeypatch, tmp_path):
    args = cli_args(tmp_path)
    index = args.index("--num_tensor_parallel_workers")
    args.insert(index + 2, "2")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="one TP size per collection"):
        main.main()
    assert runtime.calls == []


def test_native_grid_dry_run_requires_one_physical_topology(monkeypatch, tmp_path):
    args = [
        "attention",
        "--vllm_version",
        "v0.28.0",
        "--models",
        "llama3.1-8b",
        "--num_tensor_parallel_workers",
        "1",
        "2",
        "--num_gpus",
        "2",
        "--disable_ray",
        "--dry_run",
        "--max_seq_len",
        "64",
        "--max_model_len",
        "64",
        "--output_dir",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="one TP size per collection"):
        main.main()


def test_native_grid_dry_run_accepts_single_tp(monkeypatch, tmp_path, capsys):
    args = [
        "attention",
        "--vllm_version",
        "v0.28.0",
        "--models",
        "llama3.1-8b",
        "--num_tensor_parallel_workers",
        "2",
        "--num_gpus",
        "2",
        "--disable_ray",
        "--dry_run",
        "--max_seq_len",
        "64",
        "--max_model_len",
        "64",
        "--output_dir",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", args)
    main.main()
    output = capsys.readouterr().out
    plan = json.loads(output[output.index("{\n"):])
    assert plan["mode"] == "grid"
    assert plan["runner_supported"] is True
    assert plan["execution_mode"] == "native"
    assert plan["models"]["llama3.1-8b"]["tensor_parallel_sizes"] == [2]


@pytest.mark.parametrize("model", ["llama3.1-8b", "qwen3-a3b-30b-moe"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_real_cli_rejects_fp16_for_bf16_model_before_engine(runtime, monkeypatch, tmp_path, model, dry_run):
    args = cli_args(tmp_path, model=model) + ["--precision", "FP16"]
    if dry_run:
        args.append("--dry_run")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="requested=FP16, model_config=BF16"):
        main.main()
    assert runtime.engine_args == []
    assert not list(tmp_path.rglob("*.csv"))


@pytest.mark.parametrize("executor, launcher, kind", [
    ("mp", "process_pool", "process_pool_worker"),
    ("ray", "ray", "ray_actor"),
])
def test_native_tp2_preserves_rank_evidence_and_one_sweep_row(runtime, monkeypatch, tmp_path, executor, launcher, kind):
    from copy import copy
    worker = runtime.worker
    worker.parallel_config.world_size = 2
    worker.parallel_config.distributed_executor_backend = executor
    other = copy(worker)
    other.rank = other.local_rank = 1
    other.model_runner = copy(worker.model_runner)
    other.model_runner.kv_cache_config = SimpleNamespace(num_blocks=5)
    runtime.workers[:] = [other, worker]  # RPC order must not determine representative rank.
    args = cli_args(tmp_path)
    args[args.index("--num_tensor_parallel_workers") + 1] = "2"
    args[args.index("--num_gpus") + 1] = "2"
    monkeypatch.setattr(sys, "argv", args)
    main.main()
    csv, = tmp_path.rglob("*.csv")
    rows = pd.read_csv(csv)
    assert len(rows) == rows.sweep_row_id.nunique() == 3
    assert set(rows.worker_rank) == {0}
    assert rows["time_stats.attn_prefill.median"].dropna().tolist() == [0.1, 0.1]
    evidence, = tmp_path.rglob("rank_measurements.jsonl")
    records = [json.loads(line) for line in evidence.read_text().splitlines()]
    assert len(records) == 3
    assert [rank["worker_rank"] for rank in records[0]["ranks"]] == [1, 0]
    assert records[0]["ranks"][0]["time_stats"]["attn_prefill"]["median"] == 1.1
    payload = json.loads(next(tmp_path.rglob("*_provenance.json")).read_text())
    envelope = extract_provenance_envelope(payload)
    assert envelope.launch_topology.launcher == launcher
    assert envelope.launch_topology.ep_size == 2
    assert {r.worker_kind for r in envelope.participant_receipts} == {kind}
    assert {r.global_rank for r in envelope.participant_receipts} == {0, 1}
    assert envelope.extra_metadata["native_executor_backend"] == executor
    assert [r["num_blocks"] for r in envelope.extra_metadata["native_worker_capacities"]] == [5, 32]
    assert "rank_measurements.jsonl" in json.dumps(payload)
    with pytest.raises(ProvenanceEnvelopeError):
        validate_provenance_envelope(envelope, require_admissible_for_timing=True)


def test_worker_rank_comes_from_initialized_distributed_runtime(runtime, monkeypatch):
    worker = runtime.worker
    worker.parallel_config.world_size = 2
    worker.parallel_config.distributed_executor_backend = "mp"
    worker.rank = 99  # Stale wrapper attribute; initialized distributed rank is authoritative.
    worker.local_rank = 1
    sys.modules["torch"].distributed = SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True,
        get_world_size=lambda: 2, get_rank=lambda: 1)
    monkeypatch.setattr(runtime_identity, "collect_device_uuid", lambda *a: "GPU-rank-1")
    result = native.prepare_worker(worker, "v0.28.0", "FLASH_ATTN", "cuda_event")
    assert worker._frontier_attention[3] == 1
    assert result["receipt"]["global_rank"] == 1
    assert result["receipt"]["worker_kind"] == "process_pool_worker"


def test_unobserved_executor_fails_before_timing(runtime, monkeypatch, tmp_path):
    runtime.worker.parallel_config.distributed_executor_backend = None
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path))
    with pytest.raises(ValueError, match="Unsupported observed native executor"):
        main.main()
    assert runtime.calls == ["frontier_attention_prepare", "shutdown"]


def test_listed_sweep_validates_all_actual_kv_capacity_before_timing(runtime, monkeypatch, tmp_path):
    runtime.worker.model_runner.kv_cache_config.num_blocks = 4
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path))
    with pytest.raises(ValueError, match="engine capacity 4 KV blocks"):
        main.main()
    assert runtime.calls == ["frontier_attention_prepare", "shutdown"]
    assert not list(tmp_path.rglob("*.csv"))
    assert not list(tmp_path.rglob("rank_measurements.jsonl"))


@pytest.mark.parametrize("explicit", [False, True])
def test_native_grid_filters_actual_capacity_and_reports_skips(runtime, monkeypatch, tmp_path, capsys, explicit):
    from frontier.profiling.attention.standalone.attention_input import AttentionInput
    from frontier.profiling.attention.standalone.mixed_attention_input import MixedAttentionInput
    from frontier.profiling.attention.standalone.true_mixed_batch_input import TrueMixedBatchInput
    runtime.worker.model_runner.kv_cache_config.num_blocks = 4
    args = cli_args(tmp_path)
    index = args.index("--sweep_file")
    args = args[:index] + args[index + 2:] + ["--enable_mixed_prefill", "--enable_true_mixed"]
    if explicit:
        args += ["--decode_kv_cache_size_list", "32"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(main, "get_max_num_blocks", lambda *a, **kw: pytest.fail("Standalone capacity estimator used"))
    monkeypatch.setattr(main, "_build_attention_plan_grids", lambda *a, **kw: (
        [AttentionInput(16, 0, 1, True), AttentionInput(0, 16, 1, False), AttentionInput(0, 32, 2, False)],
        [MixedAttentionInput([8] * 2), MixedAttentionInput([8] * 6)],
        [TrueMixedBatchInput([8], [0], [0]), TrueMixedBatchInput([8], [16], [32])]))
    if explicit:
        with pytest.warns(RuntimeWarning, match="discarded"), pytest.raises(ValueError, match="no physically legal pairing"):
            main.main()
    else:
        main.main()
    assert runtime.engine_args[0]["max_num_seqs"] == 6
    timings = [call for call in runtime.calls if isinstance(call, tuple)]
    assert len(timings) == 4
    assert all(sum((q + c + 15) // 16 for q, c in zip(call[0], call[1])) <= 4 for call in timings)
    output = capsys.readouterr().out
    for label in ("standard", "mixed", "true_mixed"):
        assert f"{label}: retained=" in output
    assert output.count("skipped=1, actual_kv_blocks=4") == 3
    assert runtime.calls[-1] == "shutdown"


@pytest.mark.parametrize("full, limit, tokens, is_prefill, captured", [
    (True, 4, 4, False, True),
    (True, 4, 3, False, True),
    (True, 4, 5, False, False),
    (False, 4, 4, False, False),
    (True, None, 4, False, False),
    (True, 4, 4, True, False),
])
def test_real_measure_worker_respects_native_graph_bounds(monkeypatch, tmp_path, full, limit, tokens, is_prefill, captured):
    from contextlib import nullcontext
    calls = []
    op = "attn_prefill" if is_prefill else "attn_decode"
    stats = TimerStatsStore.get_stats_from_times({op: [0.1] * 5})
    class Graph:
        def __init__(self):
            calls.append("capture")
        def replay(self):
            calls.append("replay")
    class Tracer:
        def __init__(self, path):
            assert path.endswith("worker_7")
            self.trace_path = str(Path(path) / "trace.json")
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get_operation_time_stats(self):
            return stats
    class Layer:
        layer_name = "attention"
        num_heads = num_kv_heads = 1
        head_size = head_size_v = 128
        dtype = "bfloat16"
        kv_cache = SimpleNamespace(zero_=lambda: None)
        def __call__(self, *args):
            return object()
    def capture_metadata(common):
        calls.append("capture_metadata")
        return object()
    builder = SimpleNamespace(build=lambda **kw: object(), build_for_cudagraph_capture=capture_metadata)
    compilation = SimpleNamespace(cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: full),
                                  max_cudagraph_capture_size=limit)
    config = SimpleNamespace(compilation_config=compilation)
    worker = SimpleNamespace(_frontier_attention=(Layer(), builder, SimpleNamespace(block_size=16), 7),
        model_runner=SimpleNamespace(vllm_config=config, kv_cache_config=SimpleNamespace(num_blocks=32), device="cuda"))
    torch = SimpleNamespace(randn=lambda *a, **kw: object(), inference_mode=nullcontext,
        cuda=SimpleNamespace(synchronize=lambda: None, CUDAGraph=Graph, graph=lambda graph: nullcontext()),
        profiler=SimpleNamespace(record_function=lambda name: nullcontext()))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(set_current_vllm_config=lambda c: nullcontext()))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(set_forward_context=lambda *a, **kw: nullcontext()))
    monkeypatch.setitem(sys.modules, "frontier.profiling.common.trace.record_function_tracer", SimpleNamespace(RecordFunctionTracer=Tracer))
    monkeypatch.setitem(sys.modules, "frontier.profiling.common.trace.device_activity", SimpleNamespace(
        parse_device_activity=lambda *a: {"memory_copy_count": 0,
            "per_iteration": {i: {f"vidur_{op}": 0.1} for i in range(5)},
            "per_iteration_kernel_counts": {i: {f"vidur_{op}": 2} for i in range(5)}}))
    monkeypatch.setattr(native, "make_common_metadata", lambda *a: SimpleNamespace(slot_mapping=object()))
    result = native.measure_worker(worker, [1] * tokens, [0] * tokens, is_prefill, "record_function", str(tmp_path))
    assert result["execution_form"] == ("cuda_graph" if captured else "eager")
    assert result["worker_rank"] == 7
    assert all(type(value) in (float, int) for value in result["time_stats"][op].values())
    assert calls.count("capture") == calls.count("capture_metadata") == int(captured)
    assert calls.count("replay") == (5 if captured else 0)


def test_mp_executor_with_one_rank_is_still_a_process_pool_worker(runtime, monkeypatch, tmp_path):
    runtime.worker.parallel_config.distributed_executor_backend = "mp"
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path))
    main.main()
    payload = json.loads(next(tmp_path.rglob("*_provenance.json")).read_text())
    envelope = extract_provenance_envelope(payload)
    assert envelope.launch_topology.launcher == "process_pool"
    assert envelope.participant_receipts[0].worker_kind == "process_pool_worker"

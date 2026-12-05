"""Production kernel-gap collection and strict multi-run publication on CPU."""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.execution_time_predictor.kernel_gap import read_kernel_gap_ms
from frontier.profiling.common import runtime_identity
from frontier.profiling.common.worker_attestation import sidecar_path_for, write_verified_provenance_sidecar
from frontier.profiling.other_overhead.kernel_gap import main as collector
from frontier.provenance import (
    AdmissionPolicy, LaunchTopology, StagedGenerationPublisher,
    admit_path, extract_provenance_envelope,
)
from tests.comparison.calibration import merge_profiling_csvs as merger

MODEL = "llama3.1-8b"
RUNTIME = {"vllm": "0.28.0", "torch": "2.9.0", "torch_cuda": "12.8",
           "torch_hip": None, "triton": "3.5.0", "flashinfer-python": "0.6.0"}


def record_run(run, source):
    relative = str(source.relative_to(run))
    (run / "COMPLETE").write_text("status=0\n")
    (run / "manifest.json").write_text(json.dumps({"invocations": [{"csvs": [{
        "path": relative, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }]}]}))
    return relative


def merge(output, runs, sources, model=MODEL, base=None):
    args = ["--publish", "--output-dir", str(output)]
    if model is not None:
        args += ["--model", model]
    if base is not None:
        args += ["--base-dir", str(base)]
    for run in runs:
        args += ["--run-dir", str(run)]
    args += ["--table", "kernel_gap.csv", *[f"@{i}::{source}" for i, source in enumerate(sources)]]
    return merger.main(args)


@pytest.fixture
def collect(monkeypatch, tmp_path):
    """Keep collector main, worker attestation, trace reduction and publication real."""
    state = {"rank": 0, "tp": 1, "runtime": dict(RUNTIME), "executor": "uni"}
    torch = SimpleNamespace(__version__="2.9.0", version=SimpleNamespace(cuda="12.8", hip=None),
        cuda=SimpleNamespace(empty_cache=lambda: None, get_device_name=lambda: "NVIDIA H200"),
        distributed=SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
            get_rank=lambda: state["rank"], get_world_size=lambda: state["tp"]))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(runtime_identity, "collect_runtime_versions", lambda: dict(state["runtime"]))
    monkeypatch.setattr(runtime_identity, "collect_device_identity", lambda: ("NVIDIA H200", "9.0"))
    monkeypatch.setattr(runtime_identity, "collect_device_uuid", lambda *a: f"GPU-test-{state['rank']}")
    monkeypatch.setattr(collector, "collect_driver_version", lambda: "570.124.06")
    monkeypatch.setattr(collector, "check_vllm_version", lambda *a: None)
    from frontier.profiling import vllm_adapters
    monkeypatch.setattr(vllm_adapters, "bind_vllm_op_adapter", lambda *a: None)
    monkeypatch.setattr(collector, "decoder_layer_chain", lambda *a, **kw: lambda tokens: lambda: None)
    monkeypatch.setattr(collector, "eager_chains", lambda *a: [[
        {"ts": 0.0, "dur": 1.0}, {"ts": 3.0, "dur": 1.0}]])
    original_temporary = collector.tempfile.TemporaryDirectory
    monkeypatch.setattr(collector.tempfile, "TemporaryDirectory", lambda: original_temporary(dir=tmp_path))
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)

    class LLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            assert kwargs.get("worker_extension_cls") == state["worker_extension_cls"] or (
                state["runtime"]["vllm"] == "0.28.0")
            self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=1)))
        def collective_rpc(self, callback, args):
            if state["runtime"]["vllm"] == "0.28.0":
                # v0.28 MsgpackEncoder rejects functions with secure serialization.
                if callable(callback):
                    raise TypeError(f"Object of type {type(callback)} is not serializable")
                callback, args = json.loads(json.dumps([callback, args]))
            results = []
            for rank in range(state["tp"]):
                state["rank"] = rank
                worker = SimpleNamespace(rank=rank, local_rank=rank,
                    parallel_config=SimpleNamespace(distributed_executor_backend=state["executor"]))
                if isinstance(callback, str):
                    module, name = self.kwargs["worker_extension_cls"].rsplit(".", 1)
                    extension = getattr(importlib.import_module(module), name)
                    worker = type("Worker", (extension,), {})()
                    worker.rank = worker.local_rank = rank
                    worker.parallel_config = SimpleNamespace(
                        distributed_executor_backend=state["executor"])
                    results.append(getattr(worker, callback)(*args))
                else:
                    results.append(callback(worker, *args))
            return results
        def generate(self, *a, **kw):
            pass
        def start_profile(self):
            pass
        def stop_profile(self):
            import os
            directory = self.kwargs.get("profiler_config", {}).get("torch_profiler_dir")
            directory = Path(directory or os.environ["VLLM_TORCH_PROFILER_DIR"])
            directory.mkdir(parents=True, exist_ok=True)
            events = [
                {"cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": 0, "dur": 10, "args": {"correlation": 1}},
                {"cat": "kernel", "name": "a", "ts": 11, "dur": 1, "args": {"correlation": 1}},
                {"cat": "kernel", "name": "b", "ts": 13, "dur": 1, "args": {"correlation": 1}},
            ]
            for rank in range(state["tp"]):
                with gzip.open(directory / f"rank{rank}.pt.trace.json.gz", "wt") as handle:
                    json.dump({"traceEvents": events}, handle)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))

    def run(directory, tp, *, model=MODEL, version="v0.28.0", executor=None, bad_hash=False, torch_version=None, worker_extension_cls=None):
        versions = dict(RUNTIME)
        if version == "v0.10.2":
            versions.update(vllm="0.10.2", torch="2.7.0", torch_cuda="12.4", triton="3.2.0")
            versions["flashinfer-python"] = "0.3.1"
        if torch_version:
            versions["torch"] = torch_version
        state.update(rank=0, tp=tp, runtime=versions, executor=executor or ("uni" if tp == 1 else "mp"),
                     worker_extension_cls=worker_extension_cls)
        torch.__version__, torch.version.cuda = versions["torch"], versions["torch_cuda"]
        directory.mkdir(parents=True, exist_ok=True)
        engine_args = directory / "engine.json"
        options = {"tensor_parallel_size": tp, "load_format": "dummy", "skip_tokenizer_init": True}
        if worker_extension_cls is not None:
            options["worker_extension_cls"] = worker_extension_cls
        engine_args.write_text(json.dumps(options))
        with monkeypatch.context() as patch:
            if bad_hash:
                patch.setattr(collector, "file_sha256", lambda *a: "a" * 64)
            patch.setattr(sys, "argv", ["kernel_gap", "--vllm_version", version, "--device", "h200",
                "--model", model, "--num_tensor_parallel_workers", str(tp), "--num_tokens", "16",
                "--vllm_engine_args", str(engine_args), "--output_dir", str(directory / "out")])
            collector.main()
        source = directory / "out/other_overhead/h200" / model / "kernel_gap.csv"
        return record_run(directory, source)
    return run


def test_production_tp_union_has_model_parents_strict_admission_and_reader(collect, tmp_path):
    runs = [tmp_path / "tp1", tmp_path / "tp2"]
    sources = [collect(run, tp) for run, tp in zip(runs, (1, 2))]
    output = tmp_path / "merged"
    assert merge(output, runs, sources) == 0
    policy = AdmissionPolicy.strict(expected_vllm_version="v0.28.0")
    admitted = admit_path(output / "kernel_gap.csv", policy=policy)
    envelope = extract_provenance_envelope(json.loads(admitted.sidecar_path.read_text()))
    assert envelope.measurement_family == "CUDA_GRAPH_AND_EAGER"
    assert envelope.model_name == MODEL
    assert envelope.model_config_sha256 == runtime_identity.file_sha256(runtime_identity.model_config_json_path(MODEL))
    parents = [admit_path(run / source, policy=policy) for run, source in zip(runs, sources)]
    assert {p.path for p in envelope.replay_parents} == {
        str(path) for parent in parents for path in (parent.resolved_path, parent.sidecar_path)}
    for parent, tp in zip(parents, (1, 2)):
        payload = json.loads(parent.sidecar_path.read_text())
        source_env = extract_provenance_envelope(payload)
        assert source_env.launch_topology.launcher == ("single_process" if tp == 1 else "process_pool")
        assert {r.worker_kind for r in source_env.participant_receipts} == ({"driver"} if tp == 1 else {"process_pool_worker"})
        assert payload["native_executor_backend"] == ("uni" if tp == 1 else "mp")
        assert payload["eager_driver_receipt"]["declared_instrumentation"]["kind"] == "cuda_event_hooks"
        assert read_kernel_gap_ms(str(output / "kernel_gap.csv"), tp, admission_policy=policy) == pytest.approx(
            {"eager": 0.002, "cuda_graph": 0.001})
    receipt = json.loads((admitted.resolved_path.parent / "merge_receipt.json").read_text())
    assert [r["output_rows"] for r in receipt["tables"]["kernel_gap.csv"]["sources"]] == [[0, 2], [2, 4]]


@pytest.mark.parametrize("error, options", [
    ("vllm_version_label", {"version": "v0.10.2"}),
    ("runtime_versions conflict", {"torch_version": "2.9.1"}),
    ("model_name", {"model": "qwen3-a3b-30b-moe"}),
    ("model_config_sha256", {"bad_hash": True}),
])
def test_bad_source_leaves_current_generation_unchanged(collect, tmp_path, error, options):
    first, second, bad, output = [tmp_path / name for name in ("first", "second", "bad", "merged")]
    a, b = collect(first, 1), collect(second, 2)
    merge(output, [first, second], [a, b])
    pointer = (output / "current.kernel_gap").read_bytes()
    manifests = sorted(output.rglob("manifest.json"))
    c = collect(bad, 4, **options)  # Non-overlapping TP cannot hide a wrong model.
    with pytest.raises(ValueError, match=error):
        merge(output, [first, bad], [a, c])
    assert (output / "current.kernel_gap").read_bytes() == pointer
    assert sorted(output.rglob("manifest.json")) == manifests


@pytest.mark.parametrize("model", [None, "qwen3-a3b-30b-moe"])
def test_merge_requires_intended_model_not_just_parent_agreement(collect, tmp_path, model):
    run = tmp_path / "run"
    source = collect(run, 1)
    with pytest.raises(ValueError, match="--model|intended model"):
        merge(tmp_path / "out", [run], [source], model=model)
    assert not (tmp_path / "out").exists()


def test_consumer_key_rejects_duplicates_despite_chain_and_sample_metadata(collect, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    source_a, source_b = collect(a, 2), collect(b, 2)
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="repeats the identity"):
        merge(output, [a, b], [source_a, source_b])
    assert not output.exists()
    assert merger.identity({"execution_mode": "eager", "num_tensor_parallel_workers": "2", "chain": "x", "num_gaps": "10"}, kernel_gap=True) == merger.identity(
        {"execution_mode": "eager", "num_tensor_parallel_workers": "2", "chain": "y", "num_gaps": "20"}, kernel_gap=True)


@pytest.mark.parametrize("version", ["v0.10.2", "v0.28.0"])
def test_collector_replaces_current_rows_without_carryforward(collect, tmp_path, version):
    run = tmp_path / "run"
    source = collect(run, 1, version=version)
    old = admit_path(run / source, policy=AdmissionPolicy.strict())
    original_bytes = old.resolved_path.read_bytes()
    collect(run, 2, version=version)
    current = admit_path(run / source, policy=AdmissionPolicy.strict())
    assert set(pd.read_csv(current.resolved_path).num_tensor_parallel_workers) == {2}
    assert old.resolved_path.read_bytes() == original_bytes


@pytest.mark.parametrize("executor, kind, launcher", [("mp", "process_pool_worker", "process_pool"), ("ray", "ray_actor", "ray")])
def test_actual_executor_not_tp_count_determines_identity(collect, tmp_path, executor, kind, launcher):
    source = collect(tmp_path / "run", 1, executor=executor)
    admitted = admit_path(tmp_path / "run" / source, policy=AdmissionPolicy.strict())
    envelope = extract_provenance_envelope(json.loads(admitted.sidecar_path.read_text()))
    assert envelope.participant_receipts[0].worker_kind == kind
    assert envelope.launch_topology.launcher == launcher


def test_eager_only_source_admits_cuda_event_hooks(collect, tmp_path):
    run = tmp_path / "eager"
    # Obtain a real production eager receipt, then publish an eager-only source.
    source = collect(tmp_path / "measured", 1)
    payload = json.loads(sidecar_path_for(tmp_path / "measured" / source).read_text())
    publisher = StagedGenerationPublisher(run / "out", "kernel_gap")
    staged = publisher.stage_text("kernel_gap.csv", "execution_mode,num_tensor_parallel_workers,kernel_gap_us\neager,1,2.0\n",
        logical_name="kernel_gap.csv", measurement_family="CUDA_GRAPH_AND_EAGER", flat_path=run / "out/kernel_gap.csv")
    envelope, sidecar = write_verified_provenance_sidecar(
        primary_artifact_path=staged, vllm_version_label="v0.28.0", platform="cuda",
        op_family="kernel_gap", producer_family="kernel_gap", execution_mode="native",
        measurement_family="CUDA_GRAPH_AND_EAGER", launch_topology=LaunchTopology("single_process", 1),
        participant_receipts=(payload["eager_driver_receipt"],), device_sku="h200",
        model_name=MODEL, model_config_sha256=payload["model_config_sha256"])
    publisher.register_mirror(sidecar.name, sidecar_path_for(run / "out/kernel_gap.csv"))
    publisher.commit(provenance=envelope, expected_cases=("eager:tp1",))
    source = record_run(run, run / "out/kernel_gap.csv")
    assert merge(tmp_path / "merged", [run], [source]) == 0
    admitted = admit_path(tmp_path / "merged/kernel_gap.csv", policy=AdmissionPolicy.strict())
    envelope = extract_provenance_envelope(json.loads(admitted.sidecar_path.read_text()))
    assert envelope.declared_instrumentation.kind == "cuda_event_hooks"


@pytest.mark.parametrize("version", ["v0.10.2", "v0.28.0"])
def test_collection_crosses_native_rpc_serializer_boundary(collect, tmp_path, version):
    source = collect(tmp_path / "run", 2, version=version)
    policy = AdmissionPolicy.strict(expected_vllm_version=version)
    admitted = admit_path(tmp_path / "run" / source, policy=policy)
    envelope = extract_provenance_envelope(json.loads(admitted.sidecar_path.read_text()))
    assert {receipt.global_rank for receipt in envelope.participant_receipts} == {0, 1}
    assert envelope.launch_topology.launcher == "process_pool"
    assert read_kernel_gap_ms(str(tmp_path / "run" / source), 2, admission_policy=policy) == pytest.approx(
        {"eager": 0.002, "cuda_graph": 0.001})


@pytest.mark.parametrize("extension", [
    "", "frontier.profiling.other_overhead.kernel_gap.main.KernelGapWorkerExtension",
])
def test_collection_accepts_empty_or_kernel_gap_worker_extension(collect, tmp_path, extension):
    source = collect(tmp_path / "run", 2, worker_extension_cls=extension)
    admitted = admit_path(tmp_path / "run" / source, policy=AdmissionPolicy.strict())
    envelope = extract_provenance_envelope(json.loads(admitted.sidecar_path.read_text()))
    assert len(envelope.participant_receipts) == 2


def test_legacy_collection_preserves_caller_worker_extension(collect, tmp_path):
    source = collect(tmp_path / "run", 2, version="v0.10.2",
                     worker_extension_cls="deployment.CustomExtension")
    admit_path(tmp_path / "run" / source, policy=AdmissionPolicy.strict())

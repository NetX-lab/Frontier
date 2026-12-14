"""Unit tests for Ticket 11 per-worker attestation, standalone stamps, and quarantine."""

from __future__ import annotations

import argparse
import builtins
import importlib.metadata as importlib_metadata
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from frontier.config.vllm_versions import VLLM_VERSIONS, profiling_data_dir
from frontier.profiling.common import runtime_identity, version_args, worker_attestation
from frontier.provenance.contract import (
    DeclaredInstrumentation,
    LaunchTopology,
    ParticipantReceipt,
    ProvenanceContractError,
)
from frontier.provenance.envelope import extract_provenance_envelope


_PINNED_STACKS = {
    "v0.10.2": {
        "torch": "2.7.0",
        "cuda": "12.6",
        "triton": "3.0.0",
        "flashinfer": "0.3.0",
        "deep_gemm": None,
    },
    "v0.28.0": {
        "torch": "2.9.0",
        "cuda": "12.8",
        "triton": "3.5.1",
        "flashinfer": "0.6.4",
        "deep_gemm": "2.1.0",
    },
    "step-5-preview": {
        "torch": "2.9.0",
        "cuda": "12.8",
        "triton": "3.5.1",
        "flashinfer": "0.6.4",
        "deep_gemm": "2.1.0",
    },
}


def _valid_versions(label: str, *, platform: str = "cuda") -> dict[str, str | None]:
    spec = VLLM_VERSIONS[label]
    stack = _PINNED_STACKS[label]
    return {
        "vllm": spec.installed_version,
        "torch": stack["torch"],
        "torch_cuda": stack["cuda"] if platform == "cuda" else None,
        "torch_hip": "6.3.42131" if platform == "rocm" else None,
        "triton": stack["triton"],
        "flashinfer-python": stack["flashinfer"] if platform == "cuda" else None,
        "flashinfer": stack["flashinfer"] if platform == "cuda" else None,
        "deep_gemm": stack["deep_gemm"] if platform == "cuda" else None,
        "amd-aiter": "0.1.0" if platform == "rocm" else None,
        "aiter": "0.1.0" if platform == "rocm" else None,
    }


def _fake_torch(label: str, *, platform: str = "cuda", rank: int = 0, world_size: int = 1):
    stack = _PINNED_STACKS[label]

    class _Cuda:
        CUDAGraph = object

        @staticmethod
        def is_available():
            return platform in ("cuda", "rocm")

        @staticmethod
        def current_device():
            return rank

        @staticmethod
        def set_device(_idx):
            return None

        @staticmethod
        def empty_cache():
            return None

        @staticmethod
        def get_device_name(idx=0):
            return "AMD Instinct MI355X" if platform == "rocm" else "NVIDIA H200"

        @staticmethod
        def get_device_capability(idx=0):
            return (9, 4) if platform == "rocm" else (9, 0)

        @staticmethod
        def get_device_properties(idx=0):
            return SimpleNamespace(uuid=f"GPU-test-{rank}", gcnArchName="gfx950" if platform == "rocm" else "")

    class _Dist:
        @staticmethod
        def is_available():
            return world_size > 1

        @staticmethod
        def is_initialized():
            return world_size > 1

        @staticmethod
        def get_world_size():
            return world_size

        @staticmethod
        def get_rank():
            return rank

    return SimpleNamespace(
        __version__=stack["torch"],
        Tensor=object,
        dtype=object,
        float16="float16",
        float32="float32",
        bfloat16="bfloat16",
        version=SimpleNamespace(
            cuda=stack["cuda"] if platform == "cuda" else None,
            hip="6.3.42131" if platform == "rocm" else None,
        ),
        cuda=_Cuda(),
        distributed=_Dist(),
    )


def _patch_metadata(monkeypatch, versions_by_dist: dict[str, str | None]) -> None:
    def fake_version(name: str) -> str:
        if name in versions_by_dist and versions_by_dist[name] is not None:
            return str(versions_by_dist[name])
        raise importlib_metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib_metadata, "version", fake_version)


def _make_receipt(
    label: str,
    *,
    global_rank: int = 0,
    local_rank: int | None = None,
    node_rank: int = 0,
    node_id: str = "node-0",
    instance_id: str = "inst-0",
    worker_kind: str = "ray_actor",
    op_family: str = "collectives",
    mode: str = "native",
    executed_provider: str = "nccl",
    instrumentation: DeclaredInstrumentation | None = None,
    standalone_stamp: str | None = None,
    platform: str = "cuda",
    runtime_versions: dict[str, str | None] | None = None,
    device_uuid: str | None = None,
) -> ParticipantReceipt:
    loc = global_rank if local_rank is None else local_rank
    instr = instrumentation or DeclaredInstrumentation(kind="collective_observer", hooks=("CudaTimer",))
    return worker_attestation.attest_worker_runtime(
        vllm_version_label=label,
        op_family=op_family,
        mode=mode,
        executed_provider=executed_provider,
        declared_instrumentation=instr,
        standalone_stamp=standalone_stamp,
        worker_kind=worker_kind,
        global_rank=global_rank,
        local_rank=loc,
        node_rank=node_rank,
        node_id=node_id,
        instance_id=instance_id,
        platform=platform,
        torch_module=_fake_torch(label, platform=platform, rank=loc),
        runtime_versions=runtime_versions or _valid_versions(label, platform=platform),
        device_name="AMD Instinct MI355X" if platform == "rocm" else "NVIDIA H200",
        device_capability="9.4" if platform == "rocm" else "9.0",
        device_uuid=device_uuid or f"GPU-{node_id}-{global_rank}",
    )


def _block_torch_and_vllm(monkeypatch):
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in ("torch", "vllm"):
            raise ModuleNotFoundError(f"blocked import of {name!r} for CPU test")
        return real_import(name, globals, locals, fromlist, level)

    for key in list(sys.modules):
        if key == "torch" or key.startswith("torch.") or key == "vllm" or key.startswith("vllm."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded)


# ---------------------------------------------------------------------------
# 1. Runtime distribution probing & CLI flag wiring
# ---------------------------------------------------------------------------


def test_collect_runtime_versions_pypi_dists_and_aliases(monkeypatch):
    _patch_metadata(
        monkeypatch,
        {
            "vllm": "0.17.1+step.v028",
            "torch": "2.9.0",
            "triton": "3.5.1",
            "flashinfer-python": "0.6.4",
            "amd-aiter": "0.2.3",
            "deep-gemm": "2.1.0",
        },
    )
    fake_torch = _fake_torch("v0.28.0", platform="cuda")
    fake_torch.__file__ = "/fake/site-packages/torch/__init__.py"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    for mod_name, fallback in (
        ("vllm", "wrong-fallback"),
        ("triton", "3.5.1"),
        ("flashinfer", "0.6.4"),
        ("aiter", "0.2.3"),
        ("deep_gemm", "2.1.0"),
    ):
        mod = ModuleType(mod_name)
        mod.__file__ = f"/fake/site-packages/{mod_name}/__init__.py"
        mod.__version__ = fallback
        monkeypatch.setitem(sys.modules, mod_name, mod)

    versions = runtime_identity.collect_runtime_versions()
    assert versions["vllm"] == "0.17.1+step.v028"
    assert versions["flashinfer-python"] == "0.6.4"
    assert versions["flashinfer"] == "0.6.4"
    assert versions["amd-aiter"] == "0.2.3"
    assert versions["aiter"] == "0.2.3"
    assert versions["deep_gemm"] == "2.1.0"
    assert versions["torch"] == "2.9.0"
    assert versions["torch_cuda"] == _PINNED_STACKS["v0.28.0"]["cuda"]
    assert versions["torch_hip"] is None


def test_collect_runtime_versions_cpu_safe_when_torch_absent(monkeypatch):
    _block_torch_and_vllm(monkeypatch)
    _patch_metadata(monkeypatch, {"triton": "3.2.0"})
    versions = runtime_identity.collect_runtime_versions()
    assert versions["torch"] is None
    assert versions["torch_cuda"] is None
    assert versions["torch_hip"] is None


def test_allow_unverified_runtime_flag_default_false_and_subparsers():
    parser = argparse.ArgumentParser()
    version_args.add_vllm_version_argument(parser, required=True)
    sub = parser.add_subparsers(dest="cmd")
    child = sub.add_parser("run")
    version_args.add_vllm_version_argument(child, required=True, default=argparse.SUPPRESS)

    ns_default = parser.parse_args(["--vllm_version", "v0.28.0", "run"])
    assert ns_default.allow_unverified_runtime is False

    ns_before = parser.parse_args(["--allow_unverified_runtime", "--vllm_version", "v0.28.0", "run"])
    assert ns_before.allow_unverified_runtime is True

    ns_dash = parser.parse_args(["--allow-unverified-runtime", "--vllm_version", "v0.28.0", "run"])
    assert ns_dash.allow_unverified_runtime is True

    ns_after = parser.parse_args(["--vllm_version", "v0.28.0", "run", "--allow_unverified_runtime"])
    assert ns_after.allow_unverified_runtime is True


# ---------------------------------------------------------------------------
# 2. Fail-closed checks: rank mismatch, duplicates, missing receipts, deps
# ---------------------------------------------------------------------------


def test_nonzero_rank_mismatch_and_missing_receipts_fail_closed(tmp_path):
    r0 = _make_receipt("v0.28.0", global_rank=0, executed_provider="vllm_group_coordinator")
    bad_versions = _valid_versions("v0.28.0")
    bad_versions["flashinfer-python"] = "0.0.1"
    bad_versions["flashinfer"] = "0.0.1"
    with pytest.raises(ProvenanceContractError, match="flashinfer"):
        _make_receipt(
            "v0.28.0",
            global_rank=1,
            executed_provider="vllm_group_coordinator",
            runtime_versions=bad_versions,
        )

    r1_wrong_vllm = ParticipantReceipt.from_dict({
        **r0.to_dict(),
        "global_rank": 1,
        "local_rank": 1,
        "device_uuid": "GPU-node-0-1",
        "installed_vllm_version": "0.10.2+mismatch",
    })
    topo = LaunchTopology(launcher="ray", world_size=2, nnodes=1, nproc_per_node=2)
    with pytest.raises(ProvenanceContractError, match="installed_vllm_version|mismatch"):
        worker_attestation.validate_collected_receipts_or_quarantine(
            allow_unverified_runtime=False,
            target_path=tmp_path / "out.csv",
            default_stem="out",
            vllm_version_label="v0.28.0",
            platform="cuda",
            producer_family="collectives",
            op_family="collectives",
            execution_mode="native",
            launch_topology=topo,
            participant_receipts=(r0, r1_wrong_vllm),
        )

    # results[0]-only / missing nonzero rank receipt fails closed.
    with pytest.raises(ValueError, match="Expected 2.*received 1|Missing"):
        worker_attestation.collect_rpc_worker_receipts([{"worker_receipt": r0.to_dict()}], expected_world_size=2)
    with pytest.raises(ValueError, match="missing.*worker_receipt"):
        worker_attestation.collect_rpc_worker_receipts(
            [{"worker_receipt": r0.to_dict()}, {"ok": True}],
            expected_world_size=2,
        )

    # Duplicate (node_id, instance_id, local_rank) fails closed.
    dup = ParticipantReceipt.from_dict({
        **r0.to_dict(),
        "global_rank": 1,
        "device_uuid": "GPU-other-1",
    })
    with pytest.raises(ProvenanceContractError, match="Duplicate instance-local"):
        worker_attestation.validate_collected_receipts_or_quarantine(
            allow_unverified_runtime=False,
            target_path=tmp_path / "out.csv",
            default_stem="out",
            vllm_version_label="v0.28.0",
            platform="cuda",
            producer_family="collectives",
            op_family="collectives",
            execution_mode="native",
            launch_topology=topo,
            participant_receipts=(r0, dup),
        )


def test_collective_runner_captures_physical_identity_before_rank_mutation(monkeypatch):
    from frontier.profiling.collectives.vllm_collective_benchmark import CollectiveRunner
    from frontier.profiling.collectives.vllm_forward_collectives import ServingParallelism

    versions = _valid_versions("v0.28.0", platform="cuda")
    _patch_metadata(monkeypatch, {
        "vllm": versions["vllm"],
        "torch": versions["torch"],
        "triton": versions["triton"],
        "flashinfer-python": versions["flashinfer-python"],
        "deep_gemm": versions["deep_gemm"],
    })
    fake_torch = _fake_torch("v0.28.0", platform="cuda", rank=2, world_size=4)
    fake_torch.device = lambda *a: ("cuda", a[-1])
    fake_torch.zeros = lambda *a, **kw: SimpleNamespace(device="cuda:2")
    fake_torch.distributed.new_group = lambda ranks, backend="gloo": SimpleNamespace(ranks=ranks)
    fake_torch.distributed.all_gather_object = lambda out, val, group=None: out.__setitem__(0, val) or out.__setitem__(1, val)
    fake_torch.distributed.all_reduce = lambda *a, **kw: None
    fake_torch.distributed.barrier = lambda **kw: None
    fake_torch.cuda.synchronize = lambda: None
    fake_torch.cuda.Event = lambda **kw: SimpleNamespace(
        record=lambda *a: None, elapsed_time=lambda *a: 1.0, synchronize=lambda: None
    )
    fake_torch.cuda._sleep = lambda *a: None

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    vllm_mod = ModuleType("vllm")
    vllm_mod.__version__ = versions["vllm"]
    vllm_config_mod = ModuleType("vllm.config")
    vllm_config_mod.ParallelConfig = lambda **kw: SimpleNamespace(**kw)
    vllm_config_mod.VllmConfig = lambda **kw: SimpleNamespace(**kw)
    vllm_config_mod.set_current_vllm_config = lambda cfg: SimpleNamespace(__enter__=lambda: None, __exit__=lambda *a: None)
    vllm_dist_mod = ModuleType("vllm.distributed")
    vllm_dist_mod.parallel_state = SimpleNamespace(
        get_tp_group=lambda: SimpleNamespace(ranks=[2, 3], world_size=2, device_group="tp"),
        get_ep_group=lambda: SimpleNamespace(ranks=[2, 3], world_size=2, device_group="ep"),
        get_dp_group=lambda: SimpleNamespace(ranks=[2], world_size=1, device_group="dp"),
    )
    vllm_gpu_mod = ModuleType("vllm.v1.worker.gpu_worker")
    vllm_gpu_mod.init_worker_distributed_environment = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.config", vllm_config_mod)
    monkeypatch.setitem(sys.modules, "vllm.distributed", vllm_dist_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1", ModuleType("vllm.v1"))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker", ModuleType("vllm.v1.worker"))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", vllm_gpu_mod)
    for mod_name in ("triton", "flashinfer", "deep_gemm"):
        mod = ModuleType(mod_name)
        mod.__version__ = versions["flashinfer-python"] if mod_name == "flashinfer" else versions[mod_name]
        monkeypatch.setitem(sys.modules, mod_name, mod)

    # Physical rank=2 in a 2-instance x TP2 world (instance=1, instance_rank=0).
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    parallel = ServingParallelism(
        tensor_parallel_size=2,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        enable_expert_parallel=False,
        all2all_backend="allgather_reducescatter",
        activation_dtype="bfloat16",
        async_scheduling=False,
    )
    runner = CollectiveRunner(parallel, {"warmup_calls": 1, "repeats": 1, "calls_per_repeat": 1}, instances=2)

    assert runner.rank == 2
    assert runner.local_rank == 2
    assert runner.instance == 1
    assert runner.instance_rank == 0
    assert os.environ["RANK"] == "2"

    receipt_dict = runner.attest_runtime(vllm_version="v0.28.0")
    receipt = ParticipantReceipt.from_dict(receipt_dict)
    assert receipt.global_rank == 2
    assert receipt.local_rank == 2
    assert receipt.instance_id == "instance_1"
    assert receipt.device_uuid == "GPU-test-2"


@pytest.mark.parametrize("runner_kind", ["dsa", "dsv4", "dsv4_graph", "cache_blocks", "kernel_gap", "collectives_ray"])
def test_live_drivers_fail_closed_when_nonzero_rank_missing_receipt(tmp_path, monkeypatch, runner_kind):
    r0 = _make_receipt(
        "v0.28.0",
        global_rank=0,
        op_family="dsa_attention" if runner_kind == "dsa" else (
            "dsv4_attention" if runner_kind in ("dsv4", "dsv4_graph") else (
                "engine_step_ops" if runner_kind == "cache_blocks" else (
                    "kernel_gap" if runner_kind == "kernel_gap" else "collectives"
                )
            )
        ),
        mode="graph_replay" if runner_kind in ("dsv4_graph", "kernel_gap") else "native",
        executed_provider=(
            "vllm_dsa_native" if runner_kind == "dsa" else
            "vllm_dsv4_eager" if runner_kind == "dsv4" else
            "vllm_dsv4_graph_replay" if runner_kind == "dsv4_graph" else
            "vllm_dsv4_kv_cache_blocks" if runner_kind == "cache_blocks" else
            "vllm_kernel_gap_cuda_graph" if runner_kind == "kernel_gap" else
            "nccl"
        ),
        instrumentation=DeclaredInstrumentation(
            kind="graph_replay_hooks" if runner_kind in ("dsv4_graph", "kernel_gap") else (
                "module_hooks" if runner_kind in ("dsa", "dsv4") else (
                    "cuda_event_hooks" if runner_kind == "cache_blocks" else "collective_observer"
                )
            ),
            hooks=("h",),
        ),
    ).to_dict()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("v0.28.0", platform="cuda"))

    if runner_kind in ("dsa", "dsv4", "dsv4_graph"):
        from frontier.profiling.attention.dsa import vllm_runner as dsa_runner

        fake_llm = SimpleNamespace(
            collective_rpc=lambda fn, args=(): [{"worker_receipt": r0}, {}]
        )
        with pytest.raises(ValueError, match="missing.*worker_receipt"):
            dsa_runner.run_rpc_worker_attestation(
                llm=fake_llm,
                vllm_version_label="v0.28.0",
                allow_unverified_runtime=False,
                raw_path=tmp_path / "raw.jsonl",
                op_family="dsa_attention" if runner_kind == "dsa" else "dsv4_attention",
                producer_family="dsa_attention" if runner_kind == "dsa" else "dsv4_attention",
                mode="graph_replay" if runner_kind == "dsv4_graph" else "native",
                executed_provider="vllm_dsa_native" if runner_kind == "dsa" else (
                    "vllm_dsv4_graph_replay" if runner_kind == "dsv4_graph" else "vllm_dsv4_eager"
                ),
                instrumentation_kind="graph_replay_hooks" if runner_kind == "dsv4_graph" else "module_hooks",
                hooks=("h",),
                target_tp_size=2,
            )
    elif runner_kind == "cache_blocks":
        from frontier.profiling.other_overhead.engine_step_ops import dsv4_kv_cache_blocks as cache_mod
        from frontier.profiling.attention.dsv4_attn import runner as dsv4_runner

        cfg_path = tmp_path / "cfg.json"
        cfg_path.write_text('{"vocab_size": 100}')
        grid_path = tmp_path / "grid.json"
        grid_path.write_text('{"num_hidden_layers": 1, "routed_expert_count": 4, "step_hold_us": 0, "warmup": 1, "repeats": 1, "rows": []}')
        plan_args = tmp_path / "plan.json"
        plan_args.write_text("[]")
        monkeypatch.setattr(cache_mod, "load_grid", lambda *_: SimpleNamespace(rows=lambda: [], layout={}, payload={"num_hidden_layers": 1, "routed_expert_count": 4, "step_hold_us": 0}))
        monkeypatch.setattr(cache_mod, "direct_engine_plan", lambda *a, **kw: SimpleNamespace(engines=[SimpleNamespace(engine_index=0)], shape=SimpleNamespace(target_tensor_parallel_size=2)))
        monkeypatch.setattr(cache_mod, "check_vllm_version", lambda *_: None)
        fake_llm = SimpleNamespace(collective_rpc=lambda fn, args=(): [{"worker_receipt": r0}, {"bad": True}])
        monkeypatch.setattr(dsv4_runner, "build_dsv4_engine", lambda *a, **kw: fake_llm)
        with pytest.raises(ValueError, match="missing.*worker_receipt"):
            cache_mod.main([
                "--vllm_version", "v0.28.0",
                "--grid", str(grid_path),
                "--model_config_path", str(cfg_path),
                "--plan_args", str(plan_args),
                "--model_dir", str(tmp_path),
                "--output_dir", str(tmp_path / "cache_out"),
                "--seed", "0",
                "--gpu_memory_utilization", "0.8",
            ])
        assert not (tmp_path / "cache_out" / "layout.json").exists()
    elif runner_kind == "kernel_gap":
        from frontier.profiling.other_overhead.kernel_gap import main as kg_main

        assert hasattr(kg_main, "_attest_kernel_gap_vllm_worker")
        # Direct verification that missing rank 1 receipt triggers collect_rpc_worker_receipts error in vllm_decode_graph_gaps.
        vllm_mod = ModuleType("vllm")
        vllm_mod.LLM = lambda **kw: SimpleNamespace(
            collective_rpc=lambda fn, args=(): [{"worker_receipt": r0}, {}]
        )
        vllm_mod.SamplingParams = lambda **kw: SimpleNamespace(**kw)
        vllm_inputs = ModuleType("vllm.inputs")
        vllm_inputs.TokensPrompt = lambda **kw: SimpleNamespace(**kw)
        monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
        monkeypatch.setitem(sys.modules, "vllm.inputs", vllm_inputs)
        work = tmp_path / "work"
        work.mkdir()
        ctx = {
            "vllm_version": "v0.28.0",
            "allow_unverified_runtime": False,
            "output_path": tmp_path / "kg.csv",
            "suppressed_paths": (tmp_path / "kg.csv",),
            "tp_size": 2,
        }
        with pytest.raises(ValueError, match="missing.*worker_receipt"):
            kg_main.vllm_decode_graph_gaps("qwen2_dense_test", {"tensor_parallel_size": 2}, None, 16, work,
                                           vllm_version="v0.28.0", attestation_ctx=ctx)
    elif runner_kind == "collectives_ray":
        topo = LaunchTopology(launcher="ray", world_size=2, nnodes=1, nproc_per_node=2)
        with pytest.raises(ProvenanceContractError, match="Missing participant receipts|Expected participant ranks"):
            worker_attestation.validate_worker_payloads_or_quarantine(
                [r0],
                allow_unverified_runtime=False,
                target_path=tmp_path / "all_reduce.csv",
                default_stem="all_reduce",
                vllm_version_label="v0.28.0",
                platform="cuda",
                producer_family="collectives",
                op_family="collectives",
                execution_mode="native",
                launch_topology=topo,
            )


def test_dependency_disallowed_provider_and_instrumentation_violations():
    no_flashinfer = {**_valid_versions("v0.28.0"), "flashinfer-python": None, "flashinfer": None}
    with pytest.raises(ProvenanceContractError, match="flashinfer"):
        _make_receipt(
            "v0.28.0",
            op_family="dsa_attention",
            mode="native",
            executed_provider="vllm_dsa_native",
            instrumentation=DeclaredInstrumentation(kind="module_hooks", hooks=("install_dsa_hooks",)),
            runtime_versions=no_flashinfer,
        )

    no_aiter = {**_valid_versions("v0.10.2", platform="rocm"), "amd-aiter": None, "aiter": None}
    with pytest.raises(ProvenanceContractError, match="aiter"):
        _make_receipt(
            "v0.10.2",
            platform="rocm",
            op_family="gdn_attention",
            mode="native",
            executed_provider="vllm_rocm_aiter_triton_dispatch",
            instrumentation=DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("DeviceTimer",)),
            runtime_versions=no_aiter,
        )

    with pytest.raises(ProvenanceContractError, match="executed_provider|allowed"):
        _make_receipt(
            "v0.28.0",
            op_family="dsa_attention",
            mode="native",
            executed_provider="rogue_provider",
            instrumentation=DeclaredInstrumentation(kind="module_hooks", hooks=("install_dsa_hooks",)),
        )

    with pytest.raises(ProvenanceContractError, match="instrumentation"):
        _make_receipt(
            "step-5-preview",
            op_family="step5_attention",
            mode="native",
            executed_provider="vllm_step5_attention",
            instrumentation=DeclaredInstrumentation(kind="none"),
        )


# ---------------------------------------------------------------------------
# 3. Preservation: Step logical TP emulation, ROCm amd-aiter, outside timed spans
# ---------------------------------------------------------------------------


def test_step_logical_tp_emulation_preserved(tmp_path):
    receipt = _make_receipt(
        "step-5-preview",
        global_rank=0,
        local_rank=0,
        worker_kind="driver",
        op_family="step5_attention",
        mode="native",
        executed_provider="vllm_step5_attention",
        instrumentation=DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("step5_layer_scope",)),
        device_uuid="GPU-step5-0",
    )
    topo = LaunchTopology(
        launcher="single_process",
        world_size=1,
        nnodes=1,
        nproc_per_node=1,
        tp_size=8,
        logical_tp_emulation=True,
    )
    csv_path = tmp_path / "step5.csv"
    csv_path.write_text("x\n1\n")
    envelope, sidecar = worker_attestation.write_verified_provenance_sidecar(
        primary_artifact_path=csv_path,
        artifact_paths=(csv_path,),
        vllm_version_label="step-5-preview",
        platform="cuda",
        op_family="step5_attention",
        producer_family="step5_attention",
        execution_mode="native",
        measurement_family="CUDA_EVENT",
        launch_topology=topo,
        participant_receipts=(receipt,),
        device_sku="h800",
        model_name="Step-5-Preview",
        verification_status="development_only",
        allow_shared_device_uuid=True,
    )
    assert sidecar.is_file()
    assert envelope.verification_status == "development_only"
    assert envelope.launch_topology.logical_tp_emulation is True
    assert envelope.launch_topology.tp_size == 8


def test_rocm_amd_aiter_gdn_multi_rank_attestation_and_sidecar(tmp_path, monkeypatch):
    from frontier.profiling.attention.gdn import main as gdn_main

    versions = _valid_versions("v0.10.2", platform="rocm")
    _patch_metadata(monkeypatch, {
        "vllm": versions["vllm"],
        "torch": versions["torch"],
        "triton": versions["triton"],
        "amd-aiter": versions["amd-aiter"],
    })
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("v0.10.2", platform="rocm", rank=0, world_size=2))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=versions["vllm"]))
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__=versions["triton"]))
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(__version__=versions["amd-aiter"]))

    r0 = _make_receipt(
        "v0.10.2",
        platform="rocm",
        global_rank=0,
        local_rank=0,
        worker_kind="torchrun_rank",
        op_family="gdn_attention",
        mode="native",
        executed_provider="vllm_rocm_aiter_triton_dispatch",
        instrumentation=DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("DeviceTimer",)),
        runtime_versions=versions,
        device_uuid="GPU-rocm-0",
    ).to_dict()
    r1 = _make_receipt(
        "v0.10.2",
        platform="rocm",
        global_rank=1,
        local_rank=1,
        worker_kind="torchrun_rank",
        op_family="gdn_attention",
        mode="native",
        executed_provider="vllm_rocm_aiter_triton_dispatch",
        instrumentation=DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("DeviceTimer",)),
        runtime_versions=versions,
        device_uuid="GPU-rocm-1",
    ).to_dict()

    call_log = []

    class FakeGDNWrapper:
        rank = 0
        use_aiter_dispatch = True

        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def attest_runtime(self, *, vllm_version, allow_unverified_runtime=False):
            call_log.append("attest")
            return [(r0, None), (r1, None)]

        def profile(self, profile_input, **_kw):
            call_log.append("profile")
            return {
                "time_stats": {"gdn_layer_e2e": {"median": 0.1}},
                "measurement_type": "DEVICE_EVENT",
                "phase": profile_input.phase,
            }

    gdn_wrapper_mod = ModuleType("frontier.profiling.attention.gdn.vllm_wrapper")
    gdn_wrapper_mod.VllmQwen35GDNWrapper = FakeGDNWrapper
    monkeypatch.setitem(sys.modules, "frontier.profiling.attention.gdn.vllm_wrapper", gdn_wrapper_mod)
    monkeypatch.setattr(gdn_main, "validate_attention_profiling_dataframe", lambda df, *_a, **_kw: None)
    monkeypatch.setattr(
        gdn_main.ModelConfig,
        "from_model_name",
        staticmethod(lambda _name: SimpleNamespace(
            dtype="bfloat16",
            get_gdn_config=lambda: SimpleNamespace(get_state_layout=lambda **_kw: None),
            get_num_gdn_layers=lambda: 1,
            get_quant_signature=lambda: "none",
        )),
    )
    out_dir = tmp_path / "gdn_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gdn",
            "--vllm_version", "v0.10.2",
            "--model", "gdn_test",
            "--model-path", str(tmp_path),
            "--device", "mi355x",
            "--output-dir", str(out_dir),
            "--tensor-parallel-size", "2",
            "--prefill-seq-lens", "16",
            "--prefill-batch-sizes", "1",
            "--decode-batch-sizes", "1",
        ],
    )
    gdn_main.main()
    assert call_log[0] == "attest"
    assert call_log.count("attest") == 1
    assert "profile" in call_log
    csv_files = list(out_dir.glob("compute/mi355x/gdn_test/*.csv"))
    assert len(csv_files) == 1
    sidecar = worker_attestation.sidecar_path_for(csv_files[0])
    assert sidecar.is_file()
    env = extract_provenance_envelope(json.loads(sidecar.read_text()))
    assert env.runtime_versions["amd-aiter"] == "0.1.0"
    assert env.runtime_versions["aiter"] == "0.1.0"
    assert len(env.participant_receipts) == 2


# ---------------------------------------------------------------------------
# 4. --source_revision placeholder rejection & standalone v0.28.0+ / v0.28 attn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_rev",
    ["<source-revision>", "<git-sha>", "", "   ", "TBD", "tbd", "unknown", "UNKNOWN", "placeholder", "n/a", "NONE"],
)
def test_source_revision_placeholders_rejected(bad_rev):
    with pytest.raises(argparse.ArgumentTypeError):
        worker_attestation.parse_source_revision_arg(bad_rev)
    with pytest.raises(ValueError):
        runtime_identity.validate_source_revision_token(bad_rev)
    with pytest.raises(ValueError):
        runtime_identity.RuntimeIdentity(
            runtime_versions={"vllm": "0.17.1"},
            source_revision=bad_rev,
            model_config_revision="rev1",
            model_config_sha256="a" * 64,
            device_name="NVIDIA H200",
            device_capability="9.0",
            schema_version="test.v1",
            quant_signature="none",
            parallel_groups={"tp": 1},
            graph_mode="eager",
        )


def test_required_compute_inputs_has_no_source_revision_placeholders():
    from frontier.execution_time_predictor.required_compute_inputs import COMPUTE_PROFILERS

    for spec in COMPUTE_PROFILERS.values():
        cmd = " ".join(str(x) for x in spec.commands)
        assert "<source-revision>" not in cmd


def test_standalone_full_dummy_and_v0102_attention_v1_sidecar_parity(tmp_path, monkeypatch):
    from frontier.profiling.attention.dsa import full_dummy

    versions = _valid_versions("v0.28.0", platform="cuda")
    _patch_metadata(monkeypatch, {
        "vllm": versions["vllm"],
        "torch": versions["torch"],
        "triton": versions["triton"],
        "flashinfer-python": versions["flashinfer-python"],
        "deep_gemm": versions["deep_gemm"],
    })
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("v0.28.0", platform="cuda"))
    for mod_name in ("vllm", "vllm.config", "triton", "flashinfer", "deep_gemm"):
        mod = ModuleType(mod_name)
        if mod_name == "vllm":
            mod.__version__ = versions["vllm"]
            mod.LLM = lambda **kw: SimpleNamespace(
                collective_rpc=lambda fn, args=(): [
                    {
                        "inventory": {"attention_backend": "NATIVE"},
                        "records": [],
                        "kv_cache_dtype": "auto",
                        "resolved_capture_sizes": [1],
                        "runtime_versions": versions,
                        "device": ("NVIDIA H200", "9.0"),
                        "worker_receipt": _make_receipt(
                            "v0.28.0",
                            worker_kind="driver",
                            op_family="dsa_attention",
                            mode="standalone",
                            executed_provider="vllm_dsa_full_dummy",
                            instrumentation=DeclaredInstrumentation(kind="module_hooks", hooks=("install_dsa_hooks",)),
                            standalone_stamp="standalone_dsa_full_dummy",
                            runtime_versions=versions,
                        ).to_dict(),
                    }
                ]
            )
        elif mod_name == "vllm.config":
            mod.CompilationMode = SimpleNamespace(NONE="none")
            mod.CUDAGraphMode = SimpleNamespace(FULL_DECODE_ONLY="full_decode_only")
        elif mod_name == "flashinfer":
            mod.__version__ = versions["flashinfer-python"]
        else:
            mod.__version__ = versions.get(mod_name, "1.0")
        monkeypatch.setitem(sys.modules, mod_name, mod)

    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"vocab_size": 1000, "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4}))
    monkeypatch.setattr(full_dummy, "build_plan", lambda _args: SimpleNamespace(
        hf_overrides={}, shape=SimpleNamespace(dtype="bfloat16", target_tensor_parallel_size=1),
        to_json=lambda: {"shape": {"layers": []}},
    ))
    monkeypatch.setattr(
        "frontier.profiling.common.model_config.ModelConfig.from_model_name",
        staticmethod(lambda _n: SimpleNamespace(get_quant_signature=lambda: "none")),
    )
    out_json = tmp_path / "full_dummy.json"
    full_dummy.main([
        "--vllm_version", "v0.28.0",
        "run",
        "--model_name", "deepseek-ai/DeepSeek-V3.2-Exp",
        "--model_config_path", str(cfg),
        "--target_tensor_parallel_size", "1",
        "--block_size", "16",
        "--max_context_len", "4096",
        "--max_kv_tokens_per_lane", "4096",
        "--max_num_seqs", "2",
        "--chunk_budgets", "1024",
        "--capture_sizes", "1",
        "--model_dir", str(tmp_path),
        "--gpu_memory_utilization", "0.8",
        "--seed", "0",
        "--source_revision", "a1b2c3d4",
        "--model_config_revision", "cfg1",
        "--expected_attention_backend", "NATIVE",
        "--output", str(out_json),
    ])
    assert out_json.is_file()
    sidecar = worker_attestation.sidecar_path_for(out_json)
    assert sidecar.is_file()
    sidecar_json = json.loads(sidecar.read_text())
    assert sidecar_json["capture_sizes"] == [1]
    assert sidecar_json["gpu_execution_observed"] is True
    env = extract_provenance_envelope(sidecar_json)
    assert env.standalone_stamp == "standalone_dsa_full_dummy"
    assert env.kernel_provenance == "standalone_dsa_full_dummy"

    # Also verify v0.10.2 standalone attention v1+v2 sidecar parity via attention/main.py.
    from frontier.profiling.attention import main as attn_main

    attn_csv = tmp_path / "attention_v0102.csv"
    attn_csv.write_text("prefill_chunk_size,time_stats.attn.median\n16,0.123\n")
    v0102_versions = _valid_versions("v0.10.2", platform="cuda")
    v0102_receipt = _make_receipt(
        "v0.10.2",
        worker_kind="driver",
        op_family="attention",
        mode="standalone",
        executed_provider="standalone_flashinfer",
        instrumentation=DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("cuda_event",)),
        standalone_stamp="standalone_flashinfer",
        runtime_versions=v0102_versions,
    )
    attn_args = SimpleNamespace(
        vllm_version="v0.10.2",
        attention_backend="FLASHINFER",
        device="h200",
        profile_method="cuda_event",
    )
    attn_state = {
        "last_platform": "cuda",
        "last_topology": LaunchTopology(launcher="single_process", world_size=1, nnodes=1, nproc_per_node=1, tp_size=1),
        "last_receipts": (v0102_receipt,),
    }
    attn_main._write_attention_sidecar(
        primary_artifact_path=attn_csv,
        artifact_paths=(attn_csv,),
        attestation_state=attn_state,
        args=attn_args,
        model_name="qwen2_dense_test",
        model_architecture_profile="generic",
        quant_signature="none",
        precision_str="bfloat16",
        measurement_type="CUDA_EVENT",
    )
    attn_sidecar = worker_attestation.sidecar_path_for(attn_csv)
    assert attn_sidecar.is_file()
    attn_sidecar_json = json.loads(attn_sidecar.read_text())
    assert attn_sidecar_json["table"] == "attention_v0102.csv"
    assert attn_sidecar_json["rows"] == 1
    assert attn_sidecar_json["standalone_stamp"] == "standalone_flashinfer"
    assert attn_sidecar_json["kernel_provenance"] == "standalone_flashinfer"
    assert attn_sidecar_json["executed_provider"] == "standalone_flashinfer"
    attn_env = extract_provenance_envelope(attn_sidecar_json)
    assert attn_env.vllm_version_label == "v0.10.2"
    assert attn_env.standalone_stamp == "standalone_flashinfer"
    assert attn_env.kernel_provenance == "standalone_flashinfer"


def test_v028_cuda_dense_gqa_attention_fails_closed(tmp_path, monkeypatch):
    from frontier.profiling.attention import main as attn_main

    versions = _valid_versions("v0.28.0", platform="cuda")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=versions["vllm"]))
    monkeypatch.setattr(attn_main, "require_profiling_dependencies", lambda *_: None)
    monkeypatch.setattr(attn_main, "_get_available_gpus", lambda *_: pytest.fail("GPU setup must not start"))
    out_dir = tmp_path / "attn_v028"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "attention",
            "--vllm_version", "v0.28.0",
            "--output_dir", str(out_dir),
            "--disable_ray",
            "--models", "qwen2_dense_test",
        ],
    )
    with pytest.raises(RuntimeError, match="Ticket 19|fail-closed"):
        attn_main.main()
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 5. Pure-CPU planner paths, --allow_unverified_runtime quarantine & consumer rejection
# ---------------------------------------------------------------------------


def test_planner_paths_pure_cpu_with_blocked_torch_vllm(tmp_path, monkeypatch):
    from tests.unit.structural_pd_harness import (
        DSA_FIXTURE_NAME,
        DSA_FIXTURE_PATH,
        bind_dsa_model_fixture,
    )

    _block_torch_and_vllm(monkeypatch)
    bind_dsa_model_fixture(monkeypatch)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"vocab_size": 1000, "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8, "index_n_heads": 2, "index_head_dim": 8, "index_topk": 4, "model_type": "deepseek_v32"}))

    from frontier.profiling.attention.dsa import full_dummy
    full_dummy.main([
        "--vllm_version", "v0.28.0",
        "plan",
        "--model_name", DSA_FIXTURE_NAME,
        "--model_config_path", str(DSA_FIXTURE_PATH),
        "--target_tensor_parallel_size", "1",
        "--block_size", "16",
        "--max_context_len", "4096",
        "--max_kv_tokens_per_lane", "4096",
        "--max_num_seqs", "2",
        "--chunk_budgets", "1024",
        "--capture_sizes", "1",
        "--source_revision", "a1b2c3d4",
        "--model_config_revision", "cfg1",
        "--expected_attention_backend", "NATIVE",
        "--output", str(tmp_path / "fd_plan.json"),
    ])
    assert (tmp_path / "fd_plan.json").is_file()

    from frontier.profiling.other_overhead.engine_step_ops import dsv4_kv_cache_blocks as cache_mod
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps({"num_hidden_layers": 1, "routed_expert_count": 4, "step_hold_us": 0, "warmup": 1, "repeats": 1, "rows": []}))
    monkeypatch.setattr(cache_mod, "load_grid", lambda *_: SimpleNamespace(rows=lambda: [], layout={}))
    assert cache_mod.main([
        "--vllm_version", "v0.28.0",
        "--grid", str(grid),
        "--model_config_path", str(cfg),
        "--dry_run",
    ]) == 0

    from frontier.profiling.linear_op import main as linear_main
    monkeypatch.setattr(sys, "argv", ["linear_op", "--vllm_version", "v0.28.0", "--models", "qwen2_dense_test", "--dry_run"])
    linear_main.main()

    from frontier.profiling.moe import main as moe_main
    monkeypatch.setattr(sys, "argv", ["moe", "--vllm_version", "v0.28.0", "--device", "h200", "--models", "qwen2_moe_example", "--dry_run"])
    moe_main.main()

    from frontier.profiling.collectives import main as coll_main
    monkeypatch.setattr(sys, "argv", ["collectives", "--vllm_version", "v0.28.0", "--output_dir", str(tmp_path / "coll_dry"), "--dry_run"])
    coll_main.main()

    from frontier.profiling.attention.step5_attn import main as step5_main
    step5_main.main([
        "--vllm_version", "step-5-preview",
        "--model", "stepfun-ai/Step-5-Preview",
        "--model-path", str(tmp_path),
        "--max-model-len", "512",
        "--prefill-tokens", "16",
        "--prefixes", "0",
        "--prefill-batches", "1",
        "--decode-batches", "1",
        "--decode-contexts", "16",
        "--cudagraph-capture-sizes", "1",
        "--output-dir", str(tmp_path / "s5_dry"),
        "--dry-run",
    ])

    from frontier.profiling.collectives import nixl_kv_read_benchmark as nixl_mod
    nixl_cfg = tmp_path / "nixl_plan_cfg.json"
    nixl_cfg.write_text(json.dumps({
        "output_dir": str(tmp_path / "nixl_list"),
        "tensor_parallel_size": 1,
        "nixl_num_threads": 1,
        "process_group_timeout_seconds": 30,
        "warmup": 1,
        "repeats": 1,
        "notification_wait_seconds": 1,
        "passes": 1,
        "shuffle_seed": 0,
        "kv_cache": {
            "regions": [{"count": 1, "block_bytes": 1024}],
            "block_size": 16,
            "num_gpu_blocks": 64,
            "resident_bytes_per_block": 1024,
        },
        "grid": [{"prompt_tokens": [64], "active_pairs": [1], "requests_in_flight": [1]}],
    }))
    nixl_mod.main(["--vllm_version", "step-5-preview", "--config", str(nixl_cfg), "--list-cases"])

    import frontier.profiling.moe.route_sweep as _route_sweep  # noqa: F401
    import frontier.profiling.collectives.all_to_allv as _all_to_allv  # noqa: F401


def test_allow_unverified_runtime_fails_closed_inside_official_profiling_dir(tmp_path, monkeypatch):
    official_root = Path(profiling_data_dir("v0.28.0")).resolve()
    assert worker_attestation.is_official_profiling_output_path(official_root / "compute" / "h200")
    with pytest.raises(ProvenanceContractError, match="data/profiling/vllm"):
        worker_attestation.ensure_unverified_runtime_output_allowed(
            [official_root / "compute" / "h200" / "attention.csv"],
            allow_unverified_runtime=True,
        )

    from frontier.profiling.attention import main as attn_main
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "attention",
            "--vllm_version", "v0.28.0",
            "--disable_ray",
            "--allow_unverified_runtime",
        ],
    )
    with pytest.raises(ProvenanceContractError, match="data/profiling/vllm"):
        attn_main.main()


def test_allow_unverified_runtime_quarantines_and_suppresses_production_files(tmp_path, monkeypatch):
    # 1. attention preflight quarantine
    from frontier.profiling.attention import main as attn_main

    attn_out = tmp_path / "attn_q"
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="wrong-vllm"))
    monkeypatch.setattr(attn_main, "require_profiling_dependencies", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "attention",
            "--vllm_version", "v0.28.0",
            "--output_dir", str(attn_out),
            "--disable_ray",
            "--models", "qwen2_dense_test",
            "--allow_unverified_runtime",
        ],
    )
    attn_main.main()
    attn_files = [p.name for p in attn_out.rglob("*") if p.is_file()]
    assert len(attn_files) == 1
    assert attn_files[0].endswith(".unverified_debug.json")
    assert not list(attn_out.rglob("*.csv"))
    assert not list(attn_out.rglob("*.yaml"))
    assert not list(attn_out.rglob("*_provenance.json"))

    # 2. dsa full_dummy quarantine suppresses full_dummy.json
    from frontier.profiling.attention.dsa import full_dummy

    cfg = tmp_path / "cfg_fd.json"
    cfg.write_text('{"vocab_size": 100}')
    monkeypatch.setattr(full_dummy, "build_plan", lambda _a: SimpleNamespace(to_json=lambda: {}))
    fd_out = tmp_path / "fd_q" / "full_dummy.json"
    full_dummy.main([
        "--vllm_version", "v0.28.0",
        "--allow_unverified_runtime",
        "run",
        "--model_name", "deepseek-ai/DeepSeek-V3.2-Exp",
        "--model_config_path", str(cfg),
        "--target_tensor_parallel_size", "1",
        "--block_size", "16",
        "--max_context_len", "4096",
        "--max_kv_tokens_per_lane", "4096",
        "--max_num_seqs", "2",
        "--chunk_budgets", "1024",
        "--capture_sizes", "1",
        "--model_dir", str(tmp_path),
        "--gpu_memory_utilization", "0.8",
        "--seed", "0",
        "--source_revision", "a1b2c3d4",
        "--model_config_revision", "cfg1",
        "--expected_attention_backend", "NATIVE",
        "--output", str(fd_out),
    ])
    assert not fd_out.exists()
    fd_files = list((tmp_path / "fd_q").iterdir())
    assert len(fd_files) == 1 and fd_files[0].name.endswith(".unverified_debug.json")

    # 3. step5_attn quarantine suppresses summary.json & CSVs
    from frontier.profiling.attention.step5_attn import main as step5_main

    s5_out = tmp_path / "s5_q"
    step5_main.main([
        "--vllm_version", "step-5-preview",
        "--allow_unverified_runtime",
        "--model", "stepfun-ai/Step-5-Preview",
        "--model-path", str(tmp_path),
        "--max-model-len", "512",
        "--prefill-tokens", "16",
        "--prefixes", "0",
        "--prefill-batches", "1",
        "--decode-batches", "1",
        "--decode-contexts", "16",
        "--cudagraph-capture-sizes", "1",
        "--output-dir", str(s5_out),
    ])
    assert not (s5_out / "summary.json").exists()
    assert not list(s5_out.rglob("*.csv"))
    s5_files = [p for p in s5_out.rglob("*") if p.is_file()]
    assert len(s5_files) == 1 and s5_files[0].name.endswith(".unverified_debug.json")

    # 4. dsv4_kv_cache_blocks quarantine suppresses layout.json & block_operators.csv
    from frontier.profiling.other_overhead.engine_step_ops import dsv4_kv_cache_blocks as cache_mod

    cache_out = tmp_path / "cache_q"
    grid_path = tmp_path / "grid_q.json"
    grid_path.write_text('{"num_hidden_layers": 1, "routed_expert_count": 4, "step_hold_us": 0, "warmup": 1, "repeats": 1, "rows": []}')
    plan_args = tmp_path / "plan_q.json"
    plan_args.write_text("[]")
    monkeypatch.setattr(cache_mod, "load_grid", lambda *_: SimpleNamespace(rows=lambda: [], layout={}, payload={"num_hidden_layers": 1, "routed_expert_count": 4, "step_hold_us": 0}))
    assert cache_mod.main([
        "--vllm_version", "v0.28.0",
        "--allow_unverified_runtime",
        "--grid", str(grid_path),
        "--model_config_path", str(cfg),
        "--plan_args", str(plan_args),
        "--model_dir", str(tmp_path),
        "--output_dir", str(cache_out),
        "--seed", "0",
        "--gpu_memory_utilization", "0.8",
    ]) == 0
    assert not (cache_out / "layout.json").exists()
    assert not (cache_out / "block_operators.csv").exists()
    cache_files = [p for p in cache_out.iterdir() if p.is_file()]
    assert len(cache_files) == 1 and cache_files[0].name.endswith(".unverified_debug.json")

    # 5. linear_op, moe, collectives, nixl, cpu_overhead, kernel_gap, dsv4_attn quarantine suppression
    from frontier.profiling.linear_op import main as linear_main
    lin_out = tmp_path / "lin_q"
    monkeypatch.setattr(
        sys, "argv",
        ["linear_op", "--vllm_version", "v0.28.0", "--disable_ray", "--models", "qwen2_dense_test", "--output_dir", str(lin_out), "--allow_unverified_runtime"],
    )
    linear_main.main()
    lin_files = [p for p in lin_out.rglob("*") if p.is_file()]
    assert len(lin_files) == 1 and lin_files[0].name.endswith(".unverified_debug.json")

    from frontier.profiling.moe import main as moe_main
    moe_out = tmp_path / "moe_q"
    monkeypatch.setattr(
        sys, "argv",
        ["moe", "--vllm_version", "v0.28.0", "--disable_ray", "--device", "h200", "--models", "qwen2_moe_example", "--output_dir", str(moe_out), "--allow_unverified_runtime"],
    )
    moe_main.main()
    moe_files = [p for p in moe_out.rglob("*") if p.is_file()]
    assert len(moe_files) == 1 and moe_files[0].name.endswith(".unverified_debug.json")

    from frontier.profiling.collectives import main as coll_main
    coll_out = tmp_path / "coll_q"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        sys, "argv",
        ["collectives", "--vllm_version", "v0.28.0", "--disable_ray", "--num_gpus", "1", "--output_dir", str(coll_out), "--allow_unverified_runtime"],
    )
    coll_main.main()
    assert not (coll_out / "plan.json").exists()
    coll_files = [p for p in coll_out.rglob("*") if p.is_file()]
    assert len(coll_files) == 1 and coll_files[0].name.endswith(".unverified_debug.json")

    from frontier.profiling.collectives import nixl_kv_read_benchmark as nixl_mod
    nixl_out = tmp_path / "nixl_q"
    nixl_cfg = tmp_path / "nixl_q_cfg.json"
    nixl_cfg.write_text(json.dumps({
        "output_dir": str(nixl_out),
        "tensor_parallel_size": 1,
        "nixl_num_threads": 1,
        "process_group_timeout_seconds": 30,
        "warmup": 1,
        "repeats": 1,
        "notification_wait_seconds": 1,
        "passes": 1,
        "shuffle_seed": 0,
        "kv_cache": {
            "regions": [{"count": 1, "block_bytes": 1024}],
            "block_size": 16,
            "num_gpu_blocks": 64,
            "resident_bytes_per_block": 1024,
        },
        "grid": [{"prompt_tokens": [64], "active_pairs": [1], "requests_in_flight": [1]}],
    }))
    nixl_mod.main(["--vllm_version", "step-5-preview", "--allow_unverified_runtime", "--config", str(nixl_cfg)])
    assert not (nixl_out / "nixl_plan.json").exists()
    nixl_files = [p for p in nixl_out.rglob("*") if p.is_file()]
    assert len(nixl_files) == 1 and nixl_files[0].name.endswith(".unverified_debug.json")

    from frontier.profiling.cpu_overhead import main as cpu_main
    cpu_out = tmp_path / "cpu_q"
    bad_sarathi = _make_receipt(
        "v0.28.0",
        platform="cpu",
        op_family="cpu_overhead",
        mode="native",
        executed_provider="sarathi",
        instrumentation=DeclaredInstrumentation(kind="none"),
    ).to_dict()
    bad_sarathi["installed_vllm_version"] = "0.10.2+mismatch"
    fake_ray = SimpleNamespace(
        is_initialized=lambda: True,
        init=lambda **kw: None,
        shutdown=lambda: None,
        cluster_resources=lambda: {"GPU": 1},
        get=lambda val: val,
    )
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setattr(
        cpu_main,
        "create_cpu_overhead_backend",
        lambda *_a, **_kw: SimpleNamespace(
            name="sarathi",
            start=lambda: None,
            stop=lambda: None,
            get_local_gpu_capacity=lambda: 1,
            create_runner=lambda *a, **kw: SimpleNamespace(attest_runtime=SimpleNamespace(remote=lambda **kw: bad_sarathi)),
            attest_runner=lambda r, *, vllm_version: bad_sarathi,
            run_runner=lambda r: pytest.fail("Sarathi profiling must not execute after failed attestation"),
        ),
    )
    monkeypatch.setattr(
        sys, "argv",
        ["cpu_overhead", "--vllm_version", "v0.28.0", "--backend", "sarathi", "--models", "qwen2_dense_test", "--num_tensor_parallel_workers", "1", "--output_dir", str(cpu_out), "--allow_unverified_runtime"],
    )
    cpu_main.main()
    cpu_files = [p for p in cpu_out.rglob("*") if p.is_file()]
    assert len(cpu_files) == 1 and cpu_files[0].name.endswith(".unverified_debug.json")

    from frontier.profiling.other_overhead.kernel_gap import main as kg_main
    kg_out = tmp_path / "kg_q"
    engine_args_file = tmp_path / "kg_engine_args.json"
    engine_args_file.write_text("{}")
    monkeypatch.setattr(
        sys, "argv",
        ["kernel_gap", "--vllm_version", "v0.28.0", "--device", "h200", "--model", "qwen2_dense_test", "--vllm_engine_args", str(engine_args_file), "--output_dir", str(kg_out), "--allow_unverified_runtime"],
    )
    kg_main.main()
    kg_files = [p for p in kg_out.rglob("*") if p.is_file()]
    assert len(kg_files) == 1 and kg_files[0].name.endswith(".unverified_debug.json")

    from frontier.profiling.attention.dsv4_attn import main as dsv4_main
    dsv4_cfg = Path("data/config/models/deepseek-ai__DeepSeek-V4-Flash.json")
    dsv4_raw = tmp_path / "dsv4_raw"
    model_dir = tmp_path / "dsv4_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_bytes(dsv4_cfg.read_bytes())
    dsv4_main.main([
        "--vllm_version", "v0.28.0",
        "--allow_unverified_runtime",
        "run",
        "--model_name", "deepseek-ai/DeepSeek-V4-Flash",
        "--model_config_path", str(dsv4_cfg),
        "--target_tensor_parallel_size", "1",
        "--block_size", "16",
        "--max_context_len", "4096",
        "--max_kv_tokens_per_lane", "4096",
        "--max_num_seqs", "2",
        "--chunk_budgets", "1024",
        "--kv_cache_dtype", "auto",
        "--engine_index", "0",
        "--expected_attention_backend", "NATIVE",
        "--model_dir", str(model_dir),
        "--gpu_memory_utilization", "0.8",
        "--seed", "0",
        "--raw_dir", str(dsv4_raw),
        "--trace_dir", str(tmp_path / "dsv4_trace"),
    ])
    assert not (dsv4_raw / "dsv4_raw_e0.jsonl").exists()
    assert not (dsv4_raw / "dsv4_capture_e0.json").exists()
    dsv4_files = [p for p in dsv4_raw.rglob("*") if p.is_file()]
    assert len(dsv4_files) == 1 and dsv4_files[0].name.endswith(".unverified_debug.json")

    # 6. vllm_collective_benchmark quarantine suppresses plan.json, summary.csv, sequence_checks.json
    from frontier.profiling.collectives import vllm_collective_benchmark as coll_bench
    bench_out = tmp_path / "bench_q"
    bench_cfg = tmp_path / "bench_q_cfg.json"
    model_cfg = Path("data/config/models/stepfun-ai__Step-5-Preview.json")
    bench_cfg.write_text(json.dumps({
        "output_dir": str(bench_out),
        "model_config": str(model_cfg),
        "gpus_per_node": 1,
        "warmup_calls": 1,
        "repeats": 1,
        "calls_per_repeat": 1,
        "passes": 1,
        "shuffle_seed": 0,
        "engine": {
            "tensor_parallel_size": 1,
            "data_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "enable_expert_parallel": False,
            "dtype": "bfloat16",
            "async_scheduling": False,
        },
        "grid": {"scenarios": []},
    }))
    monkeypatch.setattr(coll_bench, "plan_from_config", lambda *a, **kw: [])
    monkeypatch.setattr(sys, "argv", ["vllm_collective_benchmark", "--vllm_version", "v0.28.0", "--allow_unverified_runtime", "--config", str(bench_cfg)])
    coll_bench.main()
    assert not (bench_out / "plan.json").exists()
    assert not (bench_out / "summary.csv").exists()
    assert not (bench_out / "sequence_checks.json").exists()
    bench_files = [p for p in bench_out.rglob("*") if p.is_file()]
    assert len(bench_files) == 1 and bench_files[0].name.endswith(".unverified_debug.json")


def test_vllm_collective_benchmark_sequence_sidecar_producer_family(tmp_path, monkeypatch):
    from frontier.profiling.collectives import vllm_collective_benchmark as coll_bench
    from frontier.profiling.collectives import step5_decode_sequence_runner as seq_runner_mod

    out_dir = tmp_path / "seq_out"
    model_cfg = Path("data/config/models/stepfun-ai__Step-5-Preview.json")
    tmpl = tmp_path / "seq_tmpl.json"
    tmpl.write_text("{}")
    cfg_path = tmp_path / "seq_cfg.json"
    cfg_path.write_text(json.dumps({
        "output_dir": str(out_dir),
        "model_config": str(model_cfg),
        "gpus_per_node": 1,
        "warmup_calls": 1,
        "repeats": 1,
        "calls_per_repeat": 1,
        "passes": 1,
        "shuffle_seed": 0,
        "engine": {
            "tensor_parallel_size": 1,
            "data_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "enable_expert_parallel": False,
            "dtype": "bfloat16",
            "async_scheduling": False,
        },
        "grid": {"scenarios": []},
        "decode_sequence": {"template": str(tmpl)},
    }))
    versions = _valid_versions("step-5-preview", platform="cuda")
    receipt = _make_receipt(
        "step-5-preview",
        worker_kind="torchrun_rank",
        op_family="collectives",
        mode="native",
        executed_provider="vllm_group_coordinator",
        instrumentation=DeclaredInstrumentation(kind="collective_observer", hooks=("CollectiveRunner",)),
        runtime_versions=versions,
    ).to_dict()

    class _FakeRunner:
        rank = 0
        instance_cpu = None
        torch = SimpleNamespace(distributed=SimpleNamespace(barrier=lambda **kw: None))

        def __init__(self, parallel, settings, **kw):
            pass

        def attest_runtime(self, *, vllm_version, **kw):
            return receipt

        def gather_world(self, value):
            return [value]

        def communicators(self):
            return {}

    class _FakeSeqRunner:
        def __init__(self, runner, sequences, output):
            self.output = output

        def preflight(self):
            return None

        def run(self):
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "sequence_summary.csv").write_text("sequence_name,time_ms\ns0,0.5\n")
            (self.output / "sequence_checks.json").write_text(json.dumps({"ok": True}))

    monkeypatch.setattr(coll_bench, "check_vllm_version", lambda *_: None)
    monkeypatch.setattr(coll_bench, "plan_from_config", lambda *a, **kw: [])
    monkeypatch.setattr(coll_bench, "CollectiveRunner", _FakeRunner)
    monkeypatch.setattr(coll_bench, "write_summaries", lambda *a, **kw: (out_dir / "summary.csv").write_text("x\n1\n"))
    monkeypatch.setattr(
        "frontier.profiling.collectives.step5_decode_sequence.sequence_cases",
        lambda *a, **kw: [SimpleNamespace(describe=lambda: {"name": "s0"})],
    )
    monkeypatch.setattr(seq_runner_mod, "SequenceRunner", _FakeSeqRunner)
    monkeypatch.setattr(sys, "argv", ["vllm_collective_benchmark", "--vllm_version", "step-5-preview", "--config", str(cfg_path)])
    coll_bench.main()

    seq_sidecar = out_dir / "sequence_summary_provenance.json"
    assert seq_sidecar.is_file()
    env = extract_provenance_envelope(json.loads(seq_sidecar.read_text()))
    assert env.op_family == "collectives"
    assert env.producer_family == "step5_decode_sequence"


def test_measured_cc_backend_and_training_cli_reject_unverified_debug_json(tmp_path, monkeypatch):
    quarantine = worker_attestation.write_unverified_debug_quarantine(
        target_path=tmp_path / "summary.csv",
        default_stem="summary",
        vllm_version_label="v0.28.0",
        producer_family="collectives",
        op_family="collectives",
        execution_mode="native",
        executed_provider="nccl",
        errors=("runtime verification failed",),
    )
    assert quarantine.name.endswith(".unverified_debug.json")
    payload = json.loads(quarantine.read_text())
    assert payload["verification_status"] == "unverified_debug"

    # 1. MeasuredCCBackend rejects both direct unverified_debug JSON and quarantine directory.
    from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend
    from frontier.cc_backend.cc_backend_config import MeasuredCCBackendConfig
    from frontier.types import ClusterType

    from frontier.provenance.admission import AdmissionError

    with pytest.raises((FileNotFoundError, ValueError, Exception)):
        MeasuredCCBackend(
            MeasuredCCBackendConfig(summary_csv_path=str(quarantine)),
            ClusterType.DECODE,
            "h200",
            "h200_dgx",
            8,
        )
    with pytest.raises((FileNotFoundError, AdmissionError)):
        MeasuredCCBackend(
            MeasuredCCBackendConfig(summary_csv_path=str(tmp_path / "summary.csv")),
            ClusterType.DECODE,
            "h200",
            "h200_dgx",
            8,
        )

    # 2. Training CLI entrypoints cannot ingest *.unverified_debug.json.
    from frontier.training import cli as training_cli

    with pytest.raises((ValueError, KeyError, pd.errors.ParserError, Exception)):
        training_cli.train_moe(
            SimpleNamespace(
                dataset_path=str(quarantine),
                output_dir=str(tmp_path / "out_moe"),
                k_fold_cv_splits=2,
                num_training_job_threads=1,
                num_estimators=5,
                max_depth=3,
                min_samples_split=2,
                predictor_type="random_forest",
                num_selected_experts=2,
                num_experts=8,
                num_tensor_parallel_workers=1,
                expert_parallel_size=1,
                force_retrain=True,
                model_name="qwen",
                model_architecture_profile=None,
                quant_signature=None,
                device="h200",
                measurement_type="CUDA_EVENT",
            )
        )
    with pytest.raises((ValueError, KeyError, pd.errors.ParserError, Exception)):
        training_cli.train_linear_op(
            SimpleNamespace(
                dataset_path=str(quarantine),
                output_dir=str(tmp_path / "out_linear"),
                k_fold_cv_splits=2,
                num_training_job_threads=1,
                num_estimators=5,
                max_depth=3,
                min_samples_split=2,
                predictor_type="random_forest",
                force_retrain=True,
                model_name="qwen",
                model_architecture_profile=None,
                quant_signature=None,
                device="h200",
                measurement_type="CUDA_EVENT",
            )
        )
    with pytest.raises((ValueError, KeyError, pd.errors.ParserError, Exception)):
        training_cli.train_attention(
            SimpleNamespace(
                layer_dataset_path=str(quarantine),
                compute_dataset_path=None,
                output_dir=str(tmp_path / "out_attn"),
                k_fold_cv_splits=2,
                num_training_job_threads=1,
                num_estimators=5,
                max_depth=3,
                min_samples_split=2,
                predictor_type="random_forest",
                force_retrain=True,
                attention_backend="FLASHINFER",
                model_name="qwen",
                model_architecture_profile=None,
                quant_signature=None,
                device="h200",
                measurement_type="CUDA_EVENT",
            )
        )
    assert training_cli.train_gdn(
        SimpleNamespace(
            dataset_path=str(quarantine),
            output_dir=str(tmp_path / "out_gdn"),
            model_name="gdn",
            model_architecture_profile="gdn",
            quant_signature="none",
            device="mi355x",
            tensor_parallel_size=1,
            measurement_type="DEVICE_EVENT",
            runtime_stack_signature="sig",
            predictor_type="random_forest",
            k_fold_cv_splits=2,
            num_training_job_threads=1,
            num_estimators=5,
            max_depth=3,
            min_samples_split=2,
        )
    ) != 0


def test_benchmark_runner_head_ip_and_collectives_preflight_before_gpu_ray(tmp_path, monkeypatch):
    import importlib

    versions = _valid_versions("v0.28.0", platform="cuda")
    _patch_metadata(monkeypatch, {
        "vllm": versions["vllm"],
        "torch": versions["torch"],
        "triton": versions["triton"],
        "flashinfer-python": versions["flashinfer-python"],
        "deep_gemm": versions["deep_gemm"],
    })
    init_pg_calls = []
    fake_torch = _fake_torch("v0.28.0", platform="cuda", rank=3, world_size=8)
    fake_torch.distributed.init_process_group = lambda **kw: init_pg_calls.append(kw)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    for mod_name in ("vllm", "triton", "flashinfer", "deep_gemm"):
        mod = ModuleType(mod_name)
        mod.__version__ = versions["flashinfer-python"] if mod_name == "flashinfer" else versions[mod_name]
        monkeypatch.setitem(sys.modules, mod_name, mod)
    fake_ray = SimpleNamespace(
        remote=lambda **kw: (lambda cls: cls),
        is_initialized=lambda: True,
        util=SimpleNamespace(get_node_ip_address=lambda: "10.0.0.9"),
    )
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    collectives_mods = (
        "frontier.profiling.collectives.benchmark_runner",
        "frontier.profiling.collectives.collectives_wrapper",
        "frontier.profiling.collectives.collectives_impl",
        "frontier.profiling.collectives.collectives_input",
    )
    saved_collectives_mods = {name: sys.modules.get(name) for name in collectives_mods}
    saved_env = dict(os.environ)
    try:
        for name in collectives_mods:
            sys.modules.pop(name, None)
        import frontier.profiling.collectives.benchmark_runner as br_mod
        br_mod = importlib.reload(br_mod)
        runner = br_mod.BenchmarkRunner(gpu_id=3, max_gpus_per_node=8, head_ip="10.0.0.1")
        assert runner._head_ip == "10.0.0.1"
        assert runner.get_worker_receipt() is None

        receipt_dict = runner.attest_runtime(vllm_version="v0.28.0")
        receipt = ParticipantReceipt.from_dict(receipt_dict)
        assert receipt.global_rank == 3
        assert receipt.local_rank == 3
        assert receipt.node_id == "10.0.0.9"
        assert runner.get_worker_receipt() == receipt_dict

        runner._init_communication(comm_id=29500, rank=3, num_workers=8, devices_per_node=8)
        assert len(init_pg_calls) == 1
        assert init_pg_calls[0]["init_method"] == "tcp://10.0.0.1:29500"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        for name, orig in saved_collectives_mods.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig

    # collectives/main.py preflight must execute BEFORE get_available_gpu_ids or ray.init().
    from frontier.profiling.collectives import main as coll_main

    coll_out = tmp_path / "coll_preflight"
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="wrong-vllm"))
    monkeypatch.setattr(coll_main, "get_available_gpu_ids", lambda *_: pytest.fail("GPU discovery must not precede preflight"))
    monkeypatch.setattr(coll_main, "RAY_AVAILABLE", True)
    monkeypatch.setattr(coll_main, "ray", SimpleNamespace(init=lambda *a, **kw: pytest.fail("ray.init must not precede preflight")), raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["collectives", "--vllm_version", "v0.28.0", "--disable_ray", "--output_dir", str(coll_out)],
    )
    with pytest.raises(RuntimeError, match="mismatch"):
        coll_main.main()
    assert not coll_out.exists()

    monkeypatch.setattr(
        sys,
        "argv",
        ["collectives", "--vllm_version", "v0.28.0", "--output_dir", str(coll_out), "--allow_unverified_runtime"],
    )
    coll_main.main()
    coll_files = [p for p in coll_out.rglob("*") if p.is_file()]
    assert len(coll_files) == 1 and coll_files[0].name.endswith(".unverified_debug.json")


def test_ray_attention_wrappers_distinct_local_rank_and_node_id(tmp_path, monkeypatch):
    from frontier.profiling.attention import main as attn_main

    versions = _valid_versions("v0.10.2", platform="cuda")
    _patch_metadata(monkeypatch, {
        "vllm": versions["vllm"],
        "torch": versions["torch"],
        "triton": versions["triton"],
        "flashinfer-python": versions["flashinfer-python"],
    })
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    for mod_name in ("vllm", "triton", "flashinfer"):
        mod = ModuleType(mod_name)
        mod.__version__ = versions["flashinfer-python"] if mod_name == "flashinfer" else versions[mod_name]
        monkeypatch.setitem(sys.modules, mod_name, mod)
    fake_torch = _fake_torch("v0.10.2", platform="cuda", rank=0, world_size=1)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_ray = SimpleNamespace(
        is_initialized=lambda: True,
        util=SimpleNamespace(get_node_ip_address=lambda: "10.1.2.3"),
        get=lambda vals: vals,
    )
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setattr(attn_main, "ray", fake_ray, raising=False)
    monkeypatch.setattr(attn_main, "torch", fake_torch, raising=False)

    def make_wrapper(rank_idx: int):
        def remote(**kw):
            loc = kw.get("local_rank")
            t_mod = _fake_torch("v0.10.2", platform="cuda", rank=rank_idx, world_size=1)
            return worker_attestation.attest_worker_runtime(
                vllm_version_label=kw["vllm_version"],
                op_family="attention",
                mode="standalone",
                executed_provider="standalone_flashinfer",
                declared_instrumentation=DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("cuda_event",)),
                standalone_stamp="standalone_flashinfer",
                worker_kind=kw["worker_kind"],
                global_rank=kw["global_rank"],
                local_rank=loc,
                torch_module=t_mod,
                runtime_versions=versions,
                device_name="NVIDIA H200",
                device_capability="9.0",
                device_uuid=f"GPU-ray-{rank_idx}",
            ).to_dict()

        return SimpleNamespace(attest_runtime=SimpleNamespace(remote=remote))

    state = {
        "vllm_version": "v0.10.2",
        "attention_backend": "FLASHINFER",
        "allow_unverified_runtime": False,
        "target_path": tmp_path / "attn.csv",
        "suppressed_paths": (tmp_path / "attn.csv",),
    }
    attn_main._attest_ray_attention_wrappers(
        [make_wrapper(0), make_wrapper(1)],
        args=SimpleNamespace(vllm_version="v0.10.2"),
        tp_size=1,
        attestation_state=state,
    )
    r0, r1 = state["last_receipts"]
    assert (r0.global_rank, r0.local_rank, r0.node_id) == (0, 0, "10.1.2.3")
    assert (r1.global_rank, r1.local_rank, r1.node_id) == (1, 1, "10.1.2.3")

    # Explicit duplicate local_rank=0 across two actors must still fail closed.
    dup_wrapper = lambda rank_idx: SimpleNamespace(
        attest_runtime=SimpleNamespace(
            remote=lambda **kw: make_wrapper(rank_idx).attest_runtime.remote(**{**kw, "local_rank": 0})
        )
    )
    with pytest.raises(ProvenanceContractError, match="Duplicate instance-local rank receipt"):
        attn_main._attest_ray_attention_wrappers(
            [dup_wrapper(0), dup_wrapper(1)],
            args=SimpleNamespace(vllm_version="v0.10.2"),
            tp_size=1,
            attestation_state=dict(state),
        )


def test_multi_rank_rpc_workers_propagate_and_fail_closed_local_rank(monkeypatch):
    from frontier.profiling.attention.dsa import full_dummy
    from frontier.profiling.attention.dsa import vllm_runner as dsa_runner
    from frontier.profiling.other_overhead.engine_step_ops import dsv4_kv_cache_blocks as cache_mod
    from frontier.profiling.other_overhead.kernel_gap import main as kg_main

    versions = _valid_versions("v0.28.0", platform="cuda")
    _patch_metadata(monkeypatch, {
        "vllm": versions["vllm"],
        "torch": versions["torch"],
        "triton": versions["triton"],
        "flashinfer-python": versions["flashinfer-python"],
        "deep_gemm": versions["deep_gemm"],
    })
    for mod_name in ("vllm", "triton", "flashinfer", "deep_gemm"):
        mod = ModuleType(mod_name)
        mod.__version__ = versions["flashinfer-python"] if mod_name == "flashinfer" else versions[mod_name]
        monkeypatch.setitem(sys.modules, mod_name, mod)
    vllm_comp_mod = ModuleType("vllm.compilation")
    vllm_cg_mod = ModuleType("vllm.compilation.cuda_graph")
    vllm_cg_mod.CUDAGraphWrapper = type("CUDAGraphWrapper", (), {})
    vllm_cfg_mod = ModuleType("vllm.config")
    vllm_cfg_mod.CUDAGraphMode = SimpleNamespace(NONE="none")
    monkeypatch.setitem(sys.modules, "vllm.compilation", vllm_comp_mod)
    monkeypatch.setitem(sys.modules, "vllm.compilation.cuda_graph", vllm_cg_mod)
    monkeypatch.setitem(sys.modules, "vllm.config", vllm_cfg_mod)

    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    # 1. Explicit worker.local_rank propagation vs unset LOCAL_RANK fallback across world_size=2.
    for has_worker_local in (True, False):
        receipts_by_caller = {}
        for caller in ("cache_blocks", "kernel_gap", "dsa_rpc", "full_dummy"):
            per_rank = []
            for r in (0, 1):
                fake_torch = _fake_torch("v0.28.0", platform="cuda", rank=r, world_size=2)
                monkeypatch.setitem(sys.modules, "torch", fake_torch)
                worker = SimpleNamespace(rank=r, **({"local_rank": r} if has_worker_local else {}))
                if caller == "cache_blocks":
                    payload = cache_mod.attest_worker(worker, "v0.28.0")["worker_receipt"]
                elif caller == "kernel_gap":
                    worker.parallel_config = SimpleNamespace(distributed_executor_backend="ray")
                    payload = kg_main._attest_kernel_gap_vllm_worker(worker, "v0.28.0")["worker_receipt"]
                elif caller == "dsa_rpc":
                    payload = dsa_runner.attest_rpc_worker(
                        worker,
                        vllm_version_label="v0.28.0",
                        op_family="dsa_attention",
                        mode="native",
                        executed_provider="vllm_dsa_native",
                        instrumentation_kind="module_hooks",
                        hooks=("install_dsa_hooks",),
                    )["worker_receipt"]
                else:
                    from contextlib import nullcontext

                    fake_torch.cuda.synchronize = lambda: None
                    fake_torch.inference_mode = nullcontext
                    vllm_cfg_mod.CUDAGraphMode = SimpleNamespace(NONE="none", FULL="full")
                    desc = type("_Desc", (), {"num_tokens": 1})()
                    cg_obj = object()
                    fake_model = vllm_cg_mod.CUDAGraphWrapper()
                    fake_model.clear_graphs = lambda: None
                    fake_model.concrete_cudagraph_entries = {desc: SimpleNamespace(cudagraph=cg_obj)}
                    fake_state = SimpleNamespace(events={1: {}}, hook_calls=0)
                    monkeypatch.setattr(full_dummy, "_FullDummyState", lambda _t: fake_state)
                    monkeypatch.setattr(dsa_runner, "install_dsa_hooks", lambda *a: {"attention_backend": "NATIVE"})
                    monkeypatch.setattr(full_dummy, "dummy_witness", lambda *a: {"ok": True})
                    monkeypatch.setattr(full_dummy, "collect_runtime_versions", lambda: versions)
                    monkeypatch.setattr(full_dummy, "collect_device_identity", lambda: ("NVIDIA H200", "9.0"))
                    worker.model_runner = SimpleNamespace(
                        model=fake_model,
                        uniform_decode_query_len=1,
                        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="auto")),
                        capture_model=lambda: None,
                        cudagraph_dispatcher=SimpleNamespace(dispatch=lambda w, uniform_decode=True: ("full", desc)),
                        _determine_batch_execution_and_padding=lambda **kw: ("full", desc, False, None, None),
                        _build_attention_metadata=lambda *a, **kw: ({},),
                        _dummy_run=lambda *a, **kw: worker.model_runner._build_attention_metadata(),
                    )
                    plan = SimpleNamespace(shape=SimpleNamespace(layers=[]))
                    payload = full_dummy.measure_worker(
                        worker, plan, (1,), 0, 1, "NATIVE", vllm_version="v0.28.0"
                    )["worker_receipt"]
                per_rank.append(ParticipantReceipt.from_dict(payload))
            assert [(x.global_rank, x.local_rank) for x in per_rank] == [(0, 0), (1, 1)]
            receipts_by_caller[caller] = per_rank

    # 2. Explicit duplicate worker.local_rank=0 or duplicate LOCAL_RANK="0" in env must still fail closed.
    topo2 = LaunchTopology(launcher="ray", world_size=2, nnodes=1, nproc_per_node=2)
    dup_worker_receipts = []
    for r in (0, 1):
        fake_torch = _fake_torch("v0.28.0", platform="cuda", rank=r, world_size=2)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        dup_worker_receipts.append(
            ParticipantReceipt.from_dict(
                cache_mod.attest_worker(SimpleNamespace(rank=r, local_rank=0), "v0.28.0")["worker_receipt"]
            )
        )
    with pytest.raises(ProvenanceContractError, match="Duplicate instance-local rank receipt"):
        worker_attestation.validate_participant_receipts(
            dup_worker_receipts,
            topo2,
            expected_vllm_version_label="v0.28.0",
            expected_platform="cuda",
            expected_op_family="engine_step_ops",
            expected_mode="native",
        )

    monkeypatch.setenv("LOCAL_RANK", "0")
    dup_env_receipts = []
    for r in (0, 1):
        fake_torch = _fake_torch("v0.28.0", platform="cuda", rank=r, world_size=2)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        dup_env_receipts.append(
            ParticipantReceipt.from_dict(
                kg_main._attest_kernel_gap_vllm_worker(
                    SimpleNamespace(rank=r, parallel_config=SimpleNamespace(distributed_executor_backend="ray")),
                    "v0.28.0")["worker_receipt"]
            )
        )
    with pytest.raises(ProvenanceContractError, match="Duplicate instance-local rank receipt"):
        worker_attestation.validate_participant_receipts(
            dup_env_receipts,
            topo2,
            expected_vllm_version_label="v0.28.0",
            expected_platform="cuda",
            expected_op_family="kernel_gap",
            expected_mode="graph_replay",
        )

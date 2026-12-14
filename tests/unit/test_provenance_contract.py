"""Tests for runtime-owned pure-stdlib provenance core contracts."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from frontier.config.vllm_versions import VLLM_VERSIONS
from frontier.measurement_contracts.runtime_identity import (
    canonical_json as mc_canonical_json,
)
from frontier.provenance import (
    CONTAINER_PROBE_ASSIGNMENTS,
    DeclaredInstrumentation,
    ExpectedFileRecord,
    ExtrapolationMetadata,
    GenerationImmutabilityError,
    GenerationManifest,
    GenerationManifestError,
    LaunchTopology,
    PRODUCER_FAMILIES,
    PROVENANCE_V1_SCHEMA,
    PROVENANCE_V2_SCHEMA,
    ParticipantReceipt,
    ProvenanceContractError,
    ProvenanceEnvelopeError,
    ProvenanceEnvelopeV2,
    ReplayParentRef,
    VLLM_INSTALLED_VERSIONS,
    atomic_write_text,
    canonical_json,
    detect_provenance_schema_version,
    embed_v2_in_v1_sidecar,
    extract_provenance_envelope,
    file_sha256,
    get_container_probe_assignments,
    least_trusted_status,
    resolve_logical_file_in_root,
    swap_current_pointer,
    validate_generation_manifest,
    validate_participant_receipts,
    validate_provenance_envelope,
    validate_runtime_contract,
    validate_vllm_version,
    write_generation_manifest,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
PROVENANCE_ROOT = REPO_ROOT / "frontier" / "provenance"

BLOCKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "torch",
    "packaging",
    "fasteners",
    "frontier.config",
    "frontier.profiling",
)

_SUBPROCESS_CHECK = """
import importlib, pathlib, sys
blocked = tuple(sys.argv[1].split(","))
for name in list(sys.modules):
    if any(name == b or name.startswith(b + ".") for b in blocked):
        del sys.modules[name]
for b in blocked:
    sys.modules[b] = None
class Block:
    def find_spec(self, name, path=None, target=None):
        if any(name == b or name.startswith(b + ".") for b in blocked):
            raise ModuleNotFoundError(f"Blocked non-stdlib import: {name!r}")
sys.meta_path.insert(0, Block())

root = pathlib.Path(sys.argv[2])
modules = sorted(
    ".".join(path.relative_to(root).with_suffix("").parts)
    for path in (root / "frontier" / "provenance").rglob("*.py")
)
assert modules, "Expected frontier/provenance/**/*.py modules"
for mod_name in modules:
    if mod_name.endswith(".__init__"):
        mod_name = mod_name[: -len(".__init__")]
    importlib.import_module(mod_name)

import frontier.provenance as prov
assert prov.validate_vllm_version("step-5-preview", "0.1.dev22912+g8224bb82f") == "0.1.dev22912+g8224bb82f"
assert prov.canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
"""


def _run_pure_stdlib_probe(repo_root: Path) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_root),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [
            sys.executable,
            "-c",
            _SUBPROCESS_CHECK,
            ",".join(BLOCKED_PACKAGES),
            str(repo_root),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _valid_runtime_versions(label: str, *, platform: str = "cuda") -> dict[str, str | None]:
    if platform == "cpu":
        return {}
    if label == "v0.10.2" and platform == "rocm":
        return {
            "vllm": "0.10.2",
            "torch": "2.8.0+rocm6.3",
            "triton": "3.2.0",
            "amd-aiter": "0.1.0",
        }
    if label == "v0.10.2":
        return {
            "vllm": "0.10.2",
            "torch": "2.8.0+cu128",
            "triton": "3.3.0",
            "flashinfer-python": "0.3.1",
        }
    if label == "v0.28.0":
        return {
            "vllm": "0.28.0",
            "torch": "2.13.0+cu130",
            "triton": "3.7.1",
            "flashinfer-python": "0.6.16.post3",
            "deep_gemm": None,
        }
    return {
        "vllm": "0.1.dev22912+g8224bb82f",
        "torch": "2.10.0+cu128",
        "triton": "3.6.0",
        "flashinfer-python": "0.6.1",
    }


def _make_receipt(
    *,
    global_rank: int = 0,
    local_rank: int = 0,
    node_rank: int = 0,
    node_id: str = "node-0",
    pid: int | None = None,
    worker_kind: str = "torchrun_rank",
    vllm_version_label: str = "v0.28.0",
    installed_vllm_version: str | None = None,
    platform: str = "cuda",
    runtime_versions: dict[str, str | None] | None = None,
    executed_provider: str = "vllm_modular_flashinfer_cutlass",
    declared_instrumentation: DeclaredInstrumentation | None = None,
    device_uuid: str | None = None,
    instance_id: str | None = None,
    standalone_stamp: str | None = None,
) -> ParticipantReceipt:
    return ParticipantReceipt(
        global_rank=global_rank,
        local_rank=local_rank,
        node_rank=node_rank,
        node_id=node_id,
        pid=pid or (1000 + global_rank),
        worker_kind=worker_kind,
        device_name="NVIDIA H800" if platform == "cuda" else ("AMD Instinct MI355X" if platform == "rocm" else "cpu"),
        device_capability="sm90" if platform == "cuda" else None,
        device_uuid=device_uuid if device_uuid is not None else (f"GPU-{node_id}-{local_rank}" if platform != "cpu" else None),
        instance_id=instance_id,
        standalone_stamp=standalone_stamp,
        vllm_version_label=vllm_version_label,
        installed_vllm_version=installed_vllm_version or VLLM_INSTALLED_VERSIONS[vllm_version_label],
        runtime_versions=(
            dict(runtime_versions)
            if runtime_versions is not None
            else _valid_runtime_versions(vllm_version_label, platform=platform)
        ),
        executed_provider=executed_provider,
        declared_instrumentation=declared_instrumentation or DeclaredInstrumentation(kind="none"),
    )


def _make_envelope(
    *,
    vllm_version_label: str = "v0.28.0",
    platform: str = "cuda",
    op_family: str = "moe",
    producer_family: str = "moe",
    execution_mode: str = "native",
    executed_provider: str = "vllm_modular_flashinfer_cutlass",
    measurement_family: str = "CUDA_EVENT",
    verification_status: str = "verified",
    declared_instrumentation: DeclaredInstrumentation | None = None,
    topology: LaunchTopology | None = None,
    receipts: tuple[ParticipantReceipt, ...] | None = None,
    artifacts: tuple = (),
    replay_parents: tuple[ReplayParentRef, ...] = (),
    is_offline_reduced: bool = False,
    expected_nodes: tuple[str, ...] = (),
    observed_nodes: tuple[str, ...] = (),
    expected_cells: tuple[str, ...] = (),
    observed_cells: tuple[str, ...] = (),
    extrapolation: ExtrapolationMetadata | None = None,
    standalone_stamp: str | None = None,
    kernel_provenance: str | None = None,
) -> ProvenanceEnvelopeV2:
    topo = topology or LaunchTopology(
        launcher="single_process" if platform != "cpu" else "cpu_offline",
        world_size=1,
        tp_size=1,
    )
    instr = declared_instrumentation or DeclaredInstrumentation(kind="none")
    rvs = _valid_runtime_versions(vllm_version_label, platform=platform)
    rec = receipts or (
        _make_receipt(
            worker_kind="driver" if platform != "cpu" else "cpu_offline",
            vllm_version_label=vllm_version_label,
            platform=platform,
            runtime_versions=rvs,
            executed_provider=executed_provider,
            declared_instrumentation=instr,
            standalone_stamp=standalone_stamp,
        ),
    )
    return ProvenanceEnvelopeV2(
        vllm_version_label=vllm_version_label,
        installed_vllm_version=VLLM_INSTALLED_VERSIONS[vllm_version_label],
        platform=platform,
        op_family=op_family,
        producer_family=producer_family,
        execution_mode=execution_mode,
        executed_provider=executed_provider,
        measurement_family=measurement_family,
        verification_status=verification_status,
        runtime_versions=rvs,
        declared_instrumentation=instr,
        launch_topology=topo,
        participant_receipts=rec,
        device_sku="h800" if platform == "cuda" else ("mi355x" if platform == "rocm" else "h200_dgx"),
        device_names=("NVIDIA H800",) if platform == "cuda" else ("cpu",),
        device_capability="sm90" if platform == "cuda" else None,
        model_name="Qwen3-30B-A3B-tiny",
        model_architecture_profile="generic",
        standalone_stamp=standalone_stamp,
        kernel_provenance=kernel_provenance,
        artifacts=artifacts,
        replay_parents=replay_parents,
        is_offline_reduced=is_offline_reduced,
        expected_nodes=expected_nodes,
        observed_nodes=observed_nodes,
        expected_cells=expected_cells,
        observed_cells=observed_cells,
        extrapolation=extrapolation or ExtrapolationMetadata(),
    )


def test_provenance_package_is_pure_stdlib_in_subprocess(tmp_path: Path) -> None:
    discovered = sorted(PROVENANCE_ROOT.rglob("*.py"))
    assert len(discovered) >= 5

    passed = _run_pure_stdlib_probe(REPO_ROOT)
    assert passed.returncode == 0, passed.stderr

    # Planted negative fixture: introducing a pandas import anywhere under
    # frontier/provenance/** must fail the dynamic subprocess check.
    synthetic_root = tmp_path / "repo"
    shutil.copytree(PROVENANCE_ROOT, synthetic_root / "frontier" / "provenance")
    (synthetic_root / "frontier" / "provenance" / "planted_violation.py").write_text(
        "import pandas\n",
        encoding="utf-8",
    )
    failed = _run_pure_stdlib_probe(synthetic_root)
    assert failed.returncode != 0
    assert "pandas" in failed.stderr


def test_installed_version_and_canonical_json_parity() -> None:
    expected = {label: entry.installed_version for label, entry in VLLM_VERSIONS.items()}
    assert dict(VLLM_INSTALLED_VERSIONS) == expected

    for label, installed in expected.items():
        assert validate_vllm_version(label, installed) == installed

    with pytest.raises(ProvenanceContractError, match="vLLM version mismatch"):
        validate_vllm_version("step-5-preview", "0.1.dev22912")
    with pytest.raises(ProvenanceContractError, match="vLLM version mismatch"):
        validate_vllm_version("step-5-preview", "0.1.dev22912+g000000000")
    with pytest.raises(ProvenanceContractError, match="vLLM version mismatch"):
        validate_vllm_version("v0.10.2", "0.10.2+cu128")
    with pytest.raises(ProvenanceContractError, match="Unknown vLLM version label"):
        validate_vllm_version("v9.9.9", "9.9.9")

    sample = {
        "b": [1, True, None, {"z": 2.5, "a": "ok"}],
        "a": "hello",
    }
    assert canonical_json(sample) == mc_canonical_json(sample)
    with pytest.raises(ValueError):
        canonical_json({"bad": float("nan")})


def test_dependency_bounds_and_executed_provider_matrix() -> None:
    # Valid native / standalone combinations across versions & platforms.
    validate_runtime_contract(
        vllm_version_label="v0.10.2",
        platform="cuda",
        op_family="attention",
        mode="standalone",
        runtime_versions=_valid_runtime_versions("v0.10.2"),
        executed_provider="standalone_flashinfer",
        standalone_stamp="standalone_flashinfer",
    )
    validate_runtime_contract(
        vllm_version_label="v0.10.2",
        platform="rocm",
        op_family="gdn_attention",
        mode="native",
        runtime_versions=_valid_runtime_versions("v0.10.2", platform="rocm"),
        executed_provider="vllm_rocm_aiter_triton_dispatch",
    )
    validate_runtime_contract(
        vllm_version_label="v0.28.0",
        platform="cuda",
        op_family="dsv4_attention",
        mode="graph_replay",
        runtime_versions=_valid_runtime_versions("v0.28.0"),
        executed_provider="vllm_dsv4_graph_replay",
        declared_instrumentation=DeclaredInstrumentation(
            kind="graph_replay_hooks",
            hooks=("install_graph_replay_hooks",),
            env_flags=(("VLLM_FRONTIER_BREAKABLE_CUDAGRAPH", "1"),),
        ),
    )

    # Wrong library bounds or wrong CUDA/ROCm flavor fail closed.
    bad_torch_v010 = {**_valid_runtime_versions("v0.10.2"), "torch": "2.9.0+cu128"}
    with pytest.raises(ProvenanceContractError, match="torch"):
        validate_runtime_contract(
            vllm_version_label="v0.10.2",
            platform="cuda",
            op_family="linear_op",
            mode="native",
            runtime_versions=bad_torch_v010,
            executed_provider="vllm_cutlass_fp8",
        )
    bad_flavor = {**_valid_runtime_versions("v0.10.2"), "torch": "2.8.0+rocm6.3"}
    with pytest.raises(ProvenanceContractError, match="torch"):
        validate_runtime_contract(
            vllm_version_label="v0.10.2",
            platform="cuda",
            op_family="linear_op",
            mode="native",
            runtime_versions=bad_flavor,
            executed_provider="vllm_cutlass_fp8",
        )
    bad_flashinfer = {**_valid_runtime_versions("v0.28.0"), "flashinfer-python": "0.3.1"}
    with pytest.raises(ProvenanceContractError, match="flashinfer-python"):
        validate_runtime_contract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="moe",
            mode="native",
            runtime_versions=bad_flashinfer,
            executed_provider="vllm_modular_flashinfer_cutlass",
        )

    # Surrogate / no-op / unverified standalone rejections for native timing.
    for bad_provider in ("FRONTIER_FP8_GEMM_SURROGATE", "frontier_loop", "NO_OP", "memory_estimation_surrogate"):
        with pytest.raises(ProvenanceContractError):
            validate_runtime_contract(
                vllm_version_label="v0.28.0",
                platform="cuda",
                op_family="moe" if bad_provider == "frontier_loop" else "linear_op",
                mode="native",
                runtime_versions=_valid_runtime_versions("v0.28.0"),
                executed_provider=bad_provider,
                require_timing_admissible=True,
            )

    # memory_estimation_surrogate is valid ONLY for non-timing memory_estimation.
    mem_instr = DeclaredInstrumentation(
        kind="memory_probe",
        hooks=("tensor_parallel_layers.fp8_gemm_execution_mode",),
    )
    mem_contract = validate_runtime_contract(
        vllm_version_label="v0.28.0",
        platform="cuda",
        op_family="linear_op",
        mode="memory_estimation",
        runtime_versions=_valid_runtime_versions("v0.28.0"),
        executed_provider="memory_estimation_surrogate",
        declared_instrumentation=mem_instr,
        require_timing_admissible=False,
    )
    assert mem_contract.admissible_for_timing is False
    with pytest.raises(ProvenanceContractError, match="non-admissible"):
        validate_runtime_contract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="linear_op",
            mode="memory_estimation",
            runtime_versions=_valid_runtime_versions("v0.28.0"),
            executed_provider="memory_estimation_surrogate",
            declared_instrumentation=mem_instr,
            require_timing_admissible=True,
        )

    # FRONTIER_FP8_GEMM_SURROGATE is banned even with require_timing_admissible=False.
    with pytest.raises(ProvenanceContractError, match="banned"):
        validate_runtime_contract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="linear_op",
            mode="memory_estimation",
            runtime_versions=_valid_runtime_versions("v0.28.0"),
            executed_provider="FRONTIER_FP8_GEMM_SURROGATE",
            declared_instrumentation=mem_instr,
            require_timing_admissible=False,
        )

    # v0.28.0 CUDA dense/GQA attention fails closed in standalone and native before Ticket 19.
    for mode in ("standalone", "native"):
        with pytest.raises(ProvenanceContractError, match="Ticket 19"):
            validate_runtime_contract(
                vllm_version_label="v0.28.0",
                platform="cuda",
                op_family="attention",
                mode=mode,
                runtime_versions=_valid_runtime_versions("v0.28.0"),
                executed_provider="standalone_flashinfer" if mode == "standalone" else "vllm_native",
                standalone_stamp="standalone_flashinfer" if mode == "standalone" else None,
                require_timing_admissible=True,
            )


def test_container_probe_owner_assignments() -> None:
    expected_ids = {
        "v0.10.2:triton",
        "step-5-preview:base@sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20",
        "step-5-preview:position_cyclic@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee",
    }
    assert expected_ids <= set(CONTAINER_PROBE_ASSIGNMENTS)

    step5_probes = get_container_probe_assignments("step-5-preview")
    assert {p.container_digest for p in step5_probes} == {
        "sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20",
        "sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee",
    }
    v010_probes = get_container_probe_assignments("v0.10.2")
    assert any("triton" in p.package_names and p.owner for p in v010_probes)


def test_participant_receipts_launch_topology_and_standalone_stamps() -> None:
    topo = LaunchTopology(
        launcher="torchrun",
        world_size=4,
        nnodes=2,
        nproc_per_node=2,
        tp_size=2,
        dp_size=2,
    )
    receipts = tuple(
        _make_receipt(
            global_rank=rank,
            local_rank=rank % 2,
            node_rank=rank // 2,
            node_id=f"node-{rank // 2}",
            vllm_version_label="step-5-preview",
            executed_provider="vllm_group_coordinator",
        )
        for rank in range(4)
    )
    validate_participant_receipts(
        receipts,
        topo,
        expected_vllm_version_label="step-5-preview",
        expected_platform="cuda",
        expected_op_family="collectives",
        expected_mode="native",
    )

    # Missing nonzero rank (driver results[0] only) must fail.
    with pytest.raises(ProvenanceContractError, match="Missing participant receipts"):
        validate_participant_receipts(
            receipts[:1],
            topo,
            expected_vllm_version_label="step-5-preview",
            expected_platform="cuda",
            expected_op_family="collectives",
            expected_mode="native",
        )

    # Nonzero rank runtime mismatch must fail naming rank 2.
    bad_rank2 = _make_receipt(
        global_rank=2,
        local_rank=0,
        node_rank=1,
        node_id="node-1",
        vllm_version_label="step-5-preview",
        installed_vllm_version="0.1.dev22912",
        executed_provider="vllm_group_coordinator",
    )
    with pytest.raises(ProvenanceContractError, match="Rank 2 attestation failed"):
        validate_participant_receipts(
            (receipts[0], receipts[1], bad_rank2, receipts[3]),
            topo,
            expected_vllm_version_label="step-5-preview",
            expected_platform="cuda",
            expected_op_family="collectives",
            expected_mode="native",
        )

    # Duplicate instance-local rank substitution must fail.
    dup_local = _make_receipt(
        global_rank=1,
        local_rank=0,
        node_rank=0,
        node_id="node-0",
        device_uuid="GPU-node-0-1",
        vllm_version_label="step-5-preview",
        executed_provider="vllm_group_coordinator",
    )
    with pytest.raises(ProvenanceContractError, match="RANK substitution"):
        validate_participant_receipts(
            (receipts[0], dup_local, receipts[2], receipts[3]),
            topo,
            expected_vllm_version_label="step-5-preview",
            expected_platform="cuda",
            expected_op_family="collectives",
            expected_mode="native",
        )

    # Step single-process logical TP emulation requires explicit logical_tp_emulation=True.
    with pytest.raises(ProvenanceContractError, match="logical_tp_emulation"):
        LaunchTopology(launcher="single_process", world_size=1, tp_size=8, logical_tp_emulation=False)
    emulated = LaunchTopology(launcher="single_process", world_size=1, tp_size=8, logical_tp_emulation=True)
    assert emulated.resolved_expected_ranks == (0,)

    # Standalone v0.28.0+ DSA full_dummy requires explicit standalone_* stamp.
    hooks = DeclaredInstrumentation(kind="module_hooks", hooks=("install_dsa_hooks",))
    validate_runtime_contract(
        vllm_version_label="v0.28.0",
        platform="cuda",
        op_family="dsa_attention",
        mode="standalone",
        runtime_versions=_valid_runtime_versions("v0.28.0"),
        executed_provider="vllm_dsa_full_dummy",
        declared_instrumentation=hooks,
        standalone_stamp="standalone_dsa_full_dummy",
    )
    with pytest.raises(ProvenanceContractError, match="standalone_\\*"):
        validate_runtime_contract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="dsa_attention",
            mode="standalone",
            runtime_versions=_valid_runtime_versions("v0.28.0"),
            executed_provider="vllm_dsa_full_dummy",
            declared_instrumentation=hooks,
            standalone_stamp=None,
        )


def test_v1_safe_v2_envelope_replay_parents_and_extrapolation() -> None:
    parent_a = ReplayParentRef(
        role="cpu_probe_log",
        path="prefill/cpu_probe.jsonl",
        sha256="a" * 64,
        vllm_version_label="v0.10.2",
        installed_vllm_version="0.10.2",
        verification_status="verified",
        node_id="node-0",
    )
    parent_b = ReplayParentRef(
        role="cpu_probe_log",
        path="decode/cpu_probe.jsonl",
        sha256="b" * 64,
        vllm_version_label="v0.10.2",
        installed_vllm_version="0.10.2",
        verification_status="verified",
        node_id="node-1",
    )
    cpu_instr = DeclaredInstrumentation(
        kind="cpu_probe",
        probe_schema="cpu_probe.v2",
        engine_fingerprint="1234567890abcdef",
    )
    env = _make_envelope(
        vllm_version_label="v0.10.2",
        platform="cpu",
        op_family="cpu_overhead",
        producer_family="cpu_overhead",
        execution_mode="offline_replay",
        executed_provider="vllm_cpu_probe",
        measurement_family="CUDA_EVENT",
        verification_status="verified",
        declared_instrumentation=cpu_instr,
        replay_parents=(parent_a, parent_b),
        is_offline_reduced=True,
        expected_nodes=("node-0", "node-1"),
        observed_nodes=("node-0", "node-1"),
        expected_cells=("b1_p0_d1",),
        observed_cells=("b1_p0_d1",),
    )
    validate_provenance_envelope(env)

    # V1-safe embedding preserves all legacy sidecar keys, while v1-only stays v1.
    v1_legacy = {
        "table": "cpu_overheads.csv",
        "rows": 408,
        "sha256": "c" * 64,
        "sources": [{"job": "exp-1"}],
    }
    assert detect_provenance_schema_version(v1_legacy) == PROVENANCE_V1_SCHEMA
    assert extract_provenance_envelope(v1_legacy) is None

    combined = embed_v2_in_v1_sidecar(v1_legacy, env)
    assert combined["table"] == "cpu_overheads.csv"
    assert combined["sha256"] == "c" * 64
    assert combined["sources"] == [{"job": "exp-1"}]
    assert detect_provenance_schema_version(combined) == PROVENANCE_V2_SCHEMA
    assert extract_provenance_envelope(combined) == env

    # Mixed-build replay parent fails closed.
    mixed_parent = ReplayParentRef(
        role="cpu_probe_log",
        path="decode/cpu_probe.jsonl",
        sha256="d" * 64,
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        verification_status="verified",
        node_id="node-1",
    )
    mixed_env = _make_envelope(
        vllm_version_label="v0.10.2",
        platform="cpu",
        op_family="cpu_overhead",
        producer_family="cpu_overhead",
        execution_mode="offline_replay",
        executed_provider="vllm_cpu_probe",
        declared_instrumentation=cpu_instr,
        replay_parents=(parent_a, mixed_parent),
        is_offline_reduced=True,
    )
    with pytest.raises(ProvenanceEnvelopeError, match="Mixed-build replay parent"):
        validate_provenance_envelope(mixed_env)

    # Missing node fails closed.
    missing_node_env = _make_envelope(
        vllm_version_label="v0.10.2",
        platform="cpu",
        op_family="cpu_overhead",
        producer_family="cpu_overhead",
        execution_mode="offline_replay",
        executed_provider="vllm_cpu_probe",
        declared_instrumentation=cpu_instr,
        replay_parents=(parent_a,),
        is_offline_reduced=True,
        expected_nodes=("node-0", "node-1"),
        observed_nodes=("node-0",),
    )
    with pytest.raises(ProvenanceEnvelopeError, match="Node completeness mismatch"):
        validate_provenance_envelope(missing_node_env)

    # Least-trusted parent status prevents child claiming 'verified'.
    unverified_parent = ReplayParentRef(
        role="cpu_probe_log",
        path="decode/cpu_probe.jsonl",
        sha256="e" * 64,
        vllm_version_label="v0.10.2",
        installed_vllm_version="0.10.2",
        verification_status="partial",
        node_id="node-1",
    )
    assert least_trusted_status(["verified", "extrapolated", "partial"]) == "partial"
    inflated_child = _make_envelope(
        vllm_version_label="v0.10.2",
        platform="cpu",
        op_family="cpu_overhead",
        producer_family="cpu_overhead",
        execution_mode="offline_replay",
        executed_provider="vllm_cpu_probe",
        verification_status="verified",
        declared_instrumentation=cpu_instr,
        replay_parents=(parent_a, unverified_parent),
        is_offline_reduced=True,
    )
    with pytest.raises(ProvenanceEnvelopeError, match="least-trusted replay parent"):
        validate_provenance_envelope(inflated_child)

    # Extrapolation flags forbid claiming pure 'verified', allow 'extrapolated' when permitted.
    with pytest.raises(ProvenanceEnvelopeError, match="extrapolated_row_count"):
        ExtrapolationMetadata(has_extrapolated_rows=True, extrapolated_row_count=0, extrapolation_method="tp_scale")

    extrap_meta = ExtrapolationMetadata(
        has_extrapolated_rows=True,
        extrapolated_row_count=4,
        extrapolation_method="analytical_tp_scaling",
        extrapolated_keys=("tp=16",),
    )
    extrap_claimed_verified = _make_envelope(
        vllm_version_label="v0.10.2",
        platform="cpu",
        op_family="cpu_overhead",
        producer_family="cpu_overhead",
        execution_mode="offline_replay",
        executed_provider="vllm_cpu_replay",
        verification_status="verified",
        declared_instrumentation=cpu_instr,
        replay_parents=(parent_a,),
        is_offline_reduced=True,
        extrapolation=extrap_meta,
    )
    with pytest.raises(ProvenanceEnvelopeError, match="has_extrapolated_rows=True"):
        validate_provenance_envelope(extrap_claimed_verified, allow_extrapolated=True)

    extrap_tagged = _make_envelope(
        vllm_version_label="v0.10.2",
        platform="cpu",
        op_family="cpu_overhead",
        producer_family="cpu_overhead",
        execution_mode="offline_replay",
        executed_provider="vllm_cpu_replay",
        verification_status="extrapolated",
        declared_instrumentation=cpu_instr,
        replay_parents=(parent_a,),
        is_offline_reduced=True,
        extrapolation=extrap_meta,
    )
    with pytest.raises(ProvenanceEnvelopeError):
        validate_provenance_envelope(extrap_tagged, allow_extrapolated=False)
    validate_provenance_envelope(extrap_tagged, allow_extrapolated=True)


def _stage_artifact(gen_root: Path, filename: str, content: str, measurement_family: str) -> ExpectedFileRecord:
    target = gen_root / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, content)
    return ExpectedFileRecord(
        logical_name=filename,
        staged_relpath=filename,
        measurement_family=measurement_family,
        sha256=file_sha256(target),
        byte_size=target.stat().st_size,
        row_count=1,
        present=True,
    )


def test_staged_generation_manifests_completion_and_sibling_isolation(tmp_path: Path) -> None:
    assert "step5_attention" in PRODUCER_FAMILIES
    assert PRODUCER_FAMILIES["step5_attention"].admitted_by_default is False

    shared_root = tmp_path / "compute" / "h800" / "Qwen3-30B-A3B-tiny"
    shared_root.mkdir(parents=True)
    # Flat Route 2 siblings coexisting in the same directory.
    (shared_root / "attention.csv").write_text("flat-attention\n", encoding="utf-8")
    (shared_root / "moe.csv").write_text("flat-moe\n", encoding="utf-8")

    # 1. Publish linear_op generation 1.
    lin_gen1 = shared_root / "generations" / "linear_op" / "gen-001"
    lin_file = _stage_artifact(lin_gen1, "linear_op.csv", "linear-v1\n", "CUDA_EVENT")
    lin_env = _make_envelope(
        vllm_version_label="v0.28.0",
        op_family="linear_op",
        producer_family="linear_op",
        executed_provider="vllm_cutlass_fp8",
    )
    lin_manifest = GenerationManifest(
        producer_family="linear_op",
        generation_id="gen-001",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files={"linear_op.csv": lin_file},
        expected_cases=("t=16",),
        observed_cases=("t=16",),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0,),
        contributing_ranks=(0,),
        provenance=lin_env,
    )
    write_generation_manifest(shared_root, lin_manifest)
    swap_current_pointer(shared_root, lin_manifest)

    # Immutability: rewriting existing generation_id fails closed.
    with pytest.raises(GenerationImmutabilityError):
        write_generation_manifest(shared_root, lin_manifest)

    # Flat attention.csv and moe.csv are NOT shadowed by current.linear_op.
    resolved_lin = resolve_logical_file_in_root(shared_root, "linear_op.csv")
    assert resolved_lin is not None and resolved_lin.file_path == lin_gen1 / "linear_op.csv"
    assert resolve_logical_file_in_root(shared_root, "attention.csv") is None
    assert resolve_logical_file_in_root(shared_root, "moe.csv") is None

    # 2. Publish moe generation in the same directory; linear_op remains untouched.
    moe_gen1 = shared_root / "generations" / "moe" / "gen-moe-1"
    moe_file = _stage_artifact(moe_gen1, "moe.csv", "moe-v1\n", "CUDA_EVENT")
    moe_env = _make_envelope(
        vllm_version_label="v0.28.0",
        op_family="moe",
        producer_family="moe",
        executed_provider="vllm_modular_flashinfer_cutlass",
    )
    moe_manifest = GenerationManifest(
        producer_family="moe",
        generation_id="gen-moe-1",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files={"moe.csv": moe_file},
        expected_cases=("t=16,ep=1",),
        observed_cases=("t=16,ep=1",),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0,),
        contributing_ranks=(0,),
        provenance=moe_env,
    )
    write_generation_manifest(shared_root, moe_manifest)
    swap_current_pointer(shared_root, moe_manifest)

    assert resolve_logical_file_in_root(shared_root, "linear_op.csv").file_path == lin_gen1 / "linear_op.csv"
    assert resolve_logical_file_in_root(shared_root, "moe.csv").file_path == moe_gen1 / "moe.csv"
    assert resolve_logical_file_in_root(shared_root, "attention.csv") is None

    # 3. Pointer swap in middle of run leaves previously pinned gen-001 path immutable.
    lin_gen2 = shared_root / "generations" / "linear_op" / "gen-002"
    lin_file2 = _stage_artifact(lin_gen2, "linear_op.csv", "linear-v2\n", "CUDA_EVENT")
    lin_manifest2 = GenerationManifest(
        producer_family="linear_op",
        generation_id="gen-002",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files={"linear_op.csv": lin_file2},
        expected_cases=("t=16",),
        observed_cases=("t=16",),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0,),
        contributing_ranks=(0,),
        provenance=lin_env,
    )
    write_generation_manifest(shared_root, lin_manifest2)
    swap_current_pointer(shared_root, lin_manifest2)
    assert resolved_lin.file_path.read_text(encoding="utf-8") == "linear-v1\n"
    assert resolve_logical_file_in_root(shared_root, "linear_op.csv").file_path == lin_gen2 / "linear_op.csv"

    # 4. Completion and corruption checks fail closed.
    tampered_gen = shared_root / "generations" / "moe" / "gen-moe-tampered"
    tampered_file = _stage_artifact(tampered_gen, "moe.csv", "clean\n", "CUDA_EVENT")
    # Same byte size, different contents -> triggers SHA-256 verification error.
    (tampered_gen / "moe.csv").write_text("dirty\n", encoding="utf-8")
    bad_manifest = GenerationManifest(
        producer_family="moe",
        generation_id="gen-moe-tampered",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files={"moe.csv": tampered_file},
        expected_cases=("c1",),
        observed_cases=("c1",),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0,),
        contributing_ranks=(0,),
        provenance=moe_env,
    )
    with pytest.raises(GenerationManifestError, match="sha256"):
        validate_generation_manifest(bad_manifest, generation_root=tampered_gen)
    (tampered_gen / "moe.csv").write_text("tampered-longer\n", encoding="utf-8")
    with pytest.raises(GenerationManifestError, match="byte size"):
        validate_generation_manifest(bad_manifest, generation_root=tampered_gen)

    # Multi-file bundle (collectives: summary + forward_totals + all_reduce) and missing rank check.
    coll_root = tmp_path / "network" / "h200_dgx"
    coll_gen = coll_root / "generations" / "collectives" / "coll-g1"
    coll_files = {
        name: _stage_artifact(coll_gen, name, f"{name}\n", "CUDA_EVENT")
        for name in ("summary.csv", "forward_totals.csv", "all_reduce.csv")
    }
    coll_topo = LaunchTopology(launcher="torchrun", world_size=2, nnodes=1, nproc_per_node=2, tp_size=2)
    coll_receipts = tuple(
        _make_receipt(
            global_rank=rank,
            local_rank=rank,
            vllm_version_label="v0.28.0",
            executed_provider="vllm_group_coordinator",
        )
        for rank in (0, 1)
    )
    coll_env = _make_envelope(
        vllm_version_label="v0.28.0",
        op_family="collectives",
        producer_family="collectives",
        executed_provider="vllm_group_coordinator",
        topology=coll_topo,
        receipts=coll_receipts,
    )
    coll_manifest = GenerationManifest(
        producer_family="collectives",
        generation_id="coll-g1",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files=coll_files,
        expected_cases=("c1", "c2"),
        observed_cases=("c1", "c2"),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0, 1),
        contributing_ranks=(0, 1),
        provenance=coll_env,
    )
    write_generation_manifest(coll_root, coll_manifest)
    swap_current_pointer(coll_root, coll_manifest)
    assert resolve_logical_file_in_root(coll_root, "all_reduce.csv").file_path == coll_gen / "all_reduce.csv"

    missing_rank_manifest = GenerationManifest(
        producer_family="collectives",
        generation_id="coll-g2",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files=coll_files,
        expected_cases=("c1", "c2"),
        observed_cases=("c1", "c2"),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0, 1),
        contributing_ranks=(0,),
        provenance=coll_env,
    )
    with pytest.raises(GenerationManifestError, match="Contributing rank mismatch"):
        validate_generation_manifest(missing_rank_manifest)

    missing_case_manifest = GenerationManifest(
        producer_family="collectives",
        generation_id="coll-g3",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files=coll_files,
        expected_cases=("c1", "c2"),
        observed_cases=("c1",),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0, 1),
        contributing_ranks=(0, 1),
        provenance=coll_env,
    )
    with pytest.raises(GenerationManifestError, match="Case completeness mismatch"):
        validate_generation_manifest(missing_case_manifest)

    missing_family_manifest = GenerationManifest(
        producer_family="collectives",
        generation_id="coll-g4",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files=coll_files,
        expected_cases=("c1", "c2"),
        observed_cases=("c1", "c2"),
        expected_measurement_families=("CUDA_EVENT", "KERNEL_ONLY"),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0, 1),
        contributing_ranks=(0, 1),
        provenance=coll_env,
    )
    with pytest.raises(GenerationManifestError, match="Measurement family mismatch"):
        validate_generation_manifest(missing_family_manifest)

    symlink_gen = shared_root / "generations" / "moe" / "gen-moe-symlink"
    symlink_gen.mkdir(parents=True, exist_ok=True)
    outside_target = tmp_path / "outside.csv"
    outside_target.write_text("escape\n", encoding="utf-8")
    (symlink_gen / "moe.csv").symlink_to(outside_target)
    symlink_record = ExpectedFileRecord(
        logical_name="moe.csv",
        staged_relpath="moe.csv",
        measurement_family="CUDA_EVENT",
        sha256=file_sha256(outside_target),
        byte_size=outside_target.stat().st_size,
        present=True,
    )
    symlink_manifest = GenerationManifest(
        producer_family="moe",
        generation_id="gen-moe-symlink",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="complete",
        admitted=True,
        expected_files={"moe.csv": symlink_record},
        expected_cases=("c1",),
        observed_cases=("c1",),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0,),
        contributing_ranks=(0,),
        provenance=moe_env,
    )
    with pytest.raises(GenerationManifestError, match="Symlink component forbidden"):
        validate_generation_manifest(symlink_manifest, generation_root=symlink_gen)

    partial_manifest = GenerationManifest(
        producer_family="moe",
        generation_id="gen-moe-partial",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        coverage_status="partial",
        admitted=False,
        expected_files={"moe.csv": moe_file},
        expected_cases=("c1", "c2"),
        observed_cases=("c1",),
        expected_measurement_families=("CUDA_EVENT",),
        observed_measurement_families=("CUDA_EVENT",),
        expected_ranks=(0,),
        contributing_ranks=(0,),
        provenance=moe_env,
    )
    with pytest.raises(GenerationManifestError, match="admitted=False"):
        validate_generation_manifest(partial_manifest, require_complete=True, require_admitted=True)
    with pytest.raises(GenerationManifestError, match="incomplete"):
        validate_generation_manifest(partial_manifest, require_complete=True, require_admitted=False)

    # 5. step5_attention stays development-only (admitted=False).
    step5_root = tmp_path / "step5"
    s5_gen = step5_root / "generations" / "step5_attention" / "s5-g1"
    s5_f1 = _stage_artifact(s5_gen, "step5_attention_cuda_event.csv", "s5-1\n", "CUDA_EVENT")
    s5_f2 = _stage_artifact(s5_gen, "step5_attention_record_function.csv", "s5-2\n", "KERNEL_ONLY")
    s5_hooks = DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("step5_layer_scope",))
    s5_env = _make_envelope(
        vllm_version_label="step-5-preview",
        op_family="step5_attention",
        producer_family="step5_attention",
        executed_provider="vllm_step5_attention",
        measurement_family="CUDA_EVENT",
        verification_status="development_only",
        declared_instrumentation=s5_hooks,
    )
    with pytest.raises(GenerationManifestError, match="development-only"):
        validate_generation_manifest(
            GenerationManifest(
                producer_family="step5_attention",
                generation_id="s5-g1",
                vllm_version_label="step-5-preview",
                installed_vllm_version="0.1.dev22912+g8224bb82f",
                coverage_status="complete",
                admitted=True,
                expected_files={
                    "step5_attention_cuda_event.csv": s5_f1,
                    "step5_attention_record_function.csv": s5_f2,
                },
                expected_cases=("cell0",),
                observed_cases=("cell0",),
                expected_measurement_families=("CUDA_EVENT", "KERNEL_ONLY"),
                observed_measurement_families=("CUDA_EVENT", "KERNEL_ONLY"),
                expected_ranks=(0,),
                contributing_ranks=(0,),
                provenance=s5_env,
            ),
            generation_root=s5_gen,
            require_admitted=False,
        )
    s5_manifest = GenerationManifest(
        producer_family="step5_attention",
        generation_id="s5-g1",
        vllm_version_label="step-5-preview",
        installed_vllm_version="0.1.dev22912+g8224bb82f",
        coverage_status="complete",
        admitted=False,
        expected_files={
            "step5_attention_cuda_event.csv": s5_f1,
            "step5_attention_record_function.csv": s5_f2,
        },
        expected_cases=("cell0",),
        observed_cases=("cell0",),
        expected_measurement_families=("CUDA_EVENT", "KERNEL_ONLY"),
        observed_measurement_families=("CUDA_EVENT", "KERNEL_ONLY"),
        expected_ranks=(0,),
        contributing_ranks=(0,),
        provenance=s5_env,
    )
    write_generation_manifest(step5_root, s5_manifest, require_admitted=False)
    swap_current_pointer(step5_root, s5_manifest)
    with pytest.raises(GenerationManifestError, match="admitted=False"):
        resolve_logical_file_in_root(step5_root, "step5_attention_cuda_event.csv", require_admitted=True)
    dev_resolved = resolve_logical_file_in_root(step5_root, "step5_attention_cuda_event.csv", require_admitted=False)
    assert dev_resolved is not None and dev_resolved.manifest.admitted is False

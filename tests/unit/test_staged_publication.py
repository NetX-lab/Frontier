"""Tests for atomic staged generation publication across Frontier profiling producers."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import pytest

from frontier.provenance import (
    ALLOWLIST_SCHEMA_VERSION,
    HISTORICAL_ALLOWLIST_FILENAME,
    PRODUCER_FAMILIES,
    ArtifactDigest,
    DeclaredInstrumentation,
    ExtrapolationMetadata,
    GenerationManifestError,
    LaunchTopology,
    ParticipantReceipt,
    ProvenanceEnvelopeV2,
    ReplayParentRef,
    StagedGenerationPublisher,
    atomic_copy_file,
    build_historical_allowlist,
    compute_file_sha256,
    compute_runtime_fingerprint,
    count_csv_data_rows,
    current_pointer_path,
    default_generation_id,
    file_sha256,
    resolve_current_generation,
    resolve_logical_file_in_root,
    validate_generation_manifest,
    verify_historical_inventory,
    write_historical_allowlist,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
PROVENANCE_DIR = REPO_ROOT / "frontier" / "provenance"
ALLOWLIST_PATH = REPO_ROOT / "data" / "profiling" / "vllm" / HISTORICAL_ALLOWLIST_FILENAME

BLOCKED_NON_STDLIB_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "torch",
    "packaging",
    "fasteners",
    "yaml",
    "frontier.config",
    "frontier.profiling",
    "frontier.entities",
    "frontier.training",
)

EXPECTED_PRODUCER_WIRING: dict[str, tuple[str, ...]] = {
    "linear_op": ("frontier/profiling/linear_op/main.py",),
    "moe": ("frontier/profiling/moe/main.py",),
    "attention": ("frontier/profiling/attention/main.py",),
    "dsa_attention": (
        "frontier/profiling/attention/dsa/full_dummy.py",
        "frontier/profiling/attention/dsa/vllm_runner.py",
        "frontier/profiling/attention/dsa/main.py",
    ),
    "dsv4_attention": (
        "frontier/profiling/attention/dsv4_attn/main.py",
        "frontier/profiling/attention/dsv4_attn/graph_replay_runner.py",
    ),
    "step5_attention": ("frontier/profiling/attention/step5_attn/main.py",),
    "gdn_attention": ("frontier/profiling/attention/gdn/main.py",),
    "collectives": (
        "frontier/profiling/collectives/main.py",
        "frontier/profiling/collectives/vllm_collective_benchmark.py",
    ),
    "step5_decode_sequence": (
        "frontier/profiling/collectives/vllm_collective_benchmark.py",
        "frontier/profiling/collectives/step5_decode_sequence_runner.py",
    ),
    "nixl_kv_read": (
        "frontier/profiling/collectives/nixl_kv_read_benchmark.py",
        "tests/integration/step5_pd/nixl_read_profile.py",
    ),
    "kernel_gap": (
        "frontier/profiling/other_overhead/kernel_gap/main.py",
        "frontier/profiling/other_overhead/kernel_gap/dsv4_replay_gaps.py",
    ),
    "engine_step_ops": (
        "frontier/profiling/other_overhead/engine_step_ops/dsv4_kv_cache_blocks.py",
        "frontier/profiling/other_overhead/engine_step_ops/dsv4_tables.py",
    ),
    "cpu_overhead": (
        "frontier/profiling/cpu_overhead/main.py",
        "frontier/profiling/cpu_overhead/vllm_cpu_probe.py",
    ),
    "pp_stage_boundary": ("frontier/profiling/other_overhead/pp_stage_boundary/materialize.py",),
}


_FAMILY_CONTRACT_DEFAULTS: dict[str, dict[str, Any]] = {
    "linear_op": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_v0_10_fp8_linear",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0",
            "torch_cuda": "12.4",
            "triton": "3.2.0",
            "flashinfer-python": "0.3.1",
        },
    },
    "moe": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_fused",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0",
            "torch_cuda": "12.4",
            "triton": "3.2.0",
            "flashinfer-python": "0.3.1",
        },
    },
    "attention": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "cuda",
        "execution_mode": "standalone",
        "executed_provider": "standalone_flashinfer",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": "standalone_flashinfer",
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0",
            "torch_cuda": "12.4",
            "triton": "3.2.0",
            "flashinfer-python": "0.3.1",
        },
    },
    "dsa_attention": {
        "vllm_version_label": "v0.28.0",
        "installed_vllm_version": "0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_dsa_native",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.28.0",
            "torch": "2.9.0",
            "torch_cuda": "12.8",
            "triton": "3.5.0",
            "flashinfer-python": "0.6.0",
        },
    },
    "dsv4_attention": {
        "vllm_version_label": "v0.28.0",
        "installed_vllm_version": "0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_dsv4_eager",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.28.0",
            "torch": "2.9.0",
            "torch_cuda": "12.8",
            "triton": "3.5.0",
            "flashinfer-python": "0.6.0",
        },
    },
    "step5_attention": {
        "vllm_version_label": "step-5-preview",
        "installed_vllm_version": "0.1.dev22912+g8224bb82f",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_step5_attention",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.1.dev22912+g8224bb82f",
            "torch": "2.8.0",
            "torch_cuda": "12.8",
            "triton": "3.4.0",
            "flashinfer-python": "0.4.0",
        },
    },
    "gdn_attention": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "rocm",
        "execution_mode": "native",
        "executed_provider": "vllm_rocm_aiter_triton_dispatch",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0+rocm6.3",
            "torch_hip": "6.3",
            "triton": "3.2.0",
            "amd-aiter": "0.1.0",
        },
    },
    "collectives": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "nccl",
        "instrumentation_kind": "collective_observer",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0",
            "torch_cuda": "12.4",
            "triton": "3.2.0",
            "flashinfer-python": "0.3.1",
        },
    },
    "step5_decode_sequence": {
        "vllm_version_label": "step-5-preview",
        "installed_vllm_version": "0.1.dev22912+g8224bb82f",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "nccl",
        "instrumentation_kind": "collective_observer",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.1.dev22912+g8224bb82f",
            "torch": "2.8.0",
            "torch_cuda": "12.8",
            "triton": "3.4.0",
            "flashinfer-python": "0.4.0",
        },
    },
    "nixl_kv_read": {
        "vllm_version_label": "v0.28.0",
        "installed_vllm_version": "0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_nixl_kv_read",
        "instrumentation_kind": "none",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.28.0",
            "torch": "2.9.0",
            "torch_cuda": "12.8",
            "triton": "3.5.0",
            "flashinfer-python": "0.6.0",
        },
    },
    "kernel_gap": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_kernel_gap_eager",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0",
            "torch_cuda": "12.4",
            "triton": "3.2.0",
            "flashinfer-python": "0.3.1",
        },
    },
    "engine_step_ops": {
        "vllm_version_label": "v0.28.0",
        "installed_vllm_version": "0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_dsv4_kv_cache_blocks",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.28.0",
            "torch": "2.9.0",
            "torch_cuda": "12.8",
            "triton": "3.5.0",
            "flashinfer-python": "0.6.0",
        },
    },
    "cpu_overhead": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "cpu",
        "execution_mode": "offline_replay",
        "executed_provider": "vllm_cpu_probe",
        "instrumentation_kind": "cpu_probe",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0",
            "triton": "3.2.0",
            "flashinfer-python": "0.3.1",
        },
    },
    "pp_stage_boundary": {
        "vllm_version_label": "v0.10.2",
        "installed_vllm_version": "0.10.2",
        "platform": "cpu",
        "execution_mode": "offline_replay",
        "executed_provider": "pp_stage_boundary_materialize",
        "instrumentation_kind": "cpu_probe",
        "standalone_stamp": None,
        "runtime_versions": {
            "vllm": "0.10.2",
            "torch": "2.7.0",
        },
    },
}


def _make_receipt(
    *,
    producer_family: str,
    global_rank: int = 0,
    worker_kind: str = "driver",
) -> ParticipantReceipt:
    cfg = _FAMILY_CONTRACT_DEFAULTS[producer_family]
    instr_kind = cfg["instrumentation_kind"]
    hooks = () if instr_kind == "none" else ("scope",)
    return ParticipantReceipt(
        global_rank=global_rank,
        local_rank=global_rank,
        node_rank=0,
        node_id="node-0",
        pid=1000 + global_rank,
        worker_kind=worker_kind,
        device_name="CPU" if cfg["platform"] == "cpu" else "NVIDIA H800",
        device_capability="cpu" if cfg["platform"] == "cpu" else "sm90",
        device_uuid=f"GPU-{global_rank:04d}",
        vllm_version_label=cfg["vllm_version_label"],
        installed_vllm_version=cfg["installed_vllm_version"],
        runtime_versions=dict(cfg["runtime_versions"]),
        executed_provider=cfg["executed_provider"],
        declared_instrumentation=DeclaredInstrumentation(
            kind=instr_kind,
            hooks=hooks,
            engine_fingerprint=("fp-cpu-probe" if instr_kind == "cpu_probe" else None),
        ),
        standalone_stamp=cfg["standalone_stamp"],
    )


def _make_envelope_for_files(
    *,
    producer_family: str,
    files: dict[str, Path],
    measurement_family: str = "CUDA_EVENT",
    verification_status: str = "verified",
    extrapolation: ExtrapolationMetadata | None = None,
    ranks: tuple[int, ...] = (0,),
) -> ProvenanceEnvelopeV2:
    spec = PRODUCER_FAMILIES[producer_family]
    cfg = _FAMILY_CONTRACT_DEFAULTS[producer_family]
    instr_kind = cfg["instrumentation_kind"]
    hooks = () if instr_kind == "none" else ("scope",)
    worker_kind = "cpu_offline" if cfg["execution_mode"] == "offline_replay" else "driver"
    topology = LaunchTopology(
        launcher="single_process" if len(ranks) == 1 else "torchrun",
        world_size=len(ranks),
        nnodes=1,
        nproc_per_node=len(ranks),
        tp_size=len(ranks),
    )
    receipts = tuple(
        _make_receipt(
            producer_family=producer_family,
            global_rank=rank,
            worker_kind=worker_kind,
        )
        for rank in ranks
    )
    digests = tuple(
        ArtifactDigest(
            relative_path=relpath,
            sha256=compute_file_sha256(file_path),
            byte_size=file_path.stat().st_size,
            measurement_family=measurement_family,
            row_count=count_csv_data_rows(file_path),
        )
        for relpath, file_path in sorted(files.items())
    )
    is_offline = cfg["execution_mode"] == "offline_replay"
    first_file = next(path for _, path in sorted(files.items()))
    replay_parents = (
        (
            ReplayParentRef(
                role="raw_log",
                path="raw.jsonl",
                sha256=compute_file_sha256(first_file),
                vllm_version_label=cfg["vllm_version_label"],
                installed_vllm_version=cfg["installed_vllm_version"],
            ),
        )
        if is_offline
        else ()
    )
    return ProvenanceEnvelopeV2(
        vllm_version_label=cfg["vllm_version_label"],
        installed_vllm_version=cfg["installed_vllm_version"],
        platform=cfg["platform"],
        op_family=spec.op_family,
        producer_family=producer_family,
        execution_mode=cfg["execution_mode"],
        executed_provider=cfg["executed_provider"],
        measurement_family=measurement_family,
        verification_status=verification_status,
        runtime_versions=dict(cfg["runtime_versions"]),
        declared_instrumentation=DeclaredInstrumentation(
            kind=instr_kind,
            hooks=hooks,
            engine_fingerprint=("fp-cpu-probe" if instr_kind == "cpu_probe" else None),
        ),
        launch_topology=topology,
        participant_receipts=receipts,
        device_sku="cpu" if cfg["platform"] == "cpu" else "h800",
        device_names=("CPU",) if cfg["platform"] == "cpu" else ("NVIDIA H800",),
        device_capability="cpu" if cfg["platform"] == "cpu" else "sm90",
        standalone_stamp=cfg["standalone_stamp"],
        kernel_provenance=cfg["standalone_stamp"],
        artifacts=digests,
        replay_parents=replay_parents,
        is_offline_reduced=is_offline,
        extrapolation=extrapolation or ExtrapolationMetadata(),
        extra_metadata={},
    )


def _is_route1_relpath(relpath: str) -> bool:
    parts = relpath.split("/")
    return "generations" in parts or parts[-1].startswith("current.")


def test_provenance_package_pure_stdlib_ast_and_subprocess(tmp_path: Path) -> None:
    """Every module under frontier/provenance/** must remain 100% pure Python stdlib."""
    py_files = sorted(PROVENANCE_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under frontier/provenance/"
    allowed = set(sys.stdlib_module_names) | {"__future__"}

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root not in allowed and alias.name != "frontier" and not alias.name.startswith("frontier.provenance"):
                        violations.append(f"{path.relative_to(REPO_ROOT)} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                mod = node.module or ""
                root = mod.split(".", 1)[0]
                if root not in allowed and mod != "frontier.provenance" and not mod.startswith("frontier.provenance."):
                    violations.append(f"{path.relative_to(REPO_ROOT)} imports from {mod}")
    assert not violations, f"Non-stdlib provenance imports found: {violations}"

    probe_script = "\n".join(
        [
            "import importlib, pathlib, sys",
            "blocked = tuple(sys.argv[1].split(','))",
            "for name in list(sys.modules):",
            "    if any(name == b or name.startswith(b + '.') for b in blocked):",
            "        del sys.modules[name]",
            "for b in blocked:",
            "    sys.modules[b] = None",
            "class Block:",
            "    def find_spec(self, name, path=None, target=None):",
            "        if any(name == b or name.startswith(b + '.') for b in blocked):",
            "            raise ModuleNotFoundError(name)",
            "sys.meta_path.insert(0, Block())",
            "prov = importlib.import_module('frontier.provenance')",
            "pub = importlib.import_module('frontier.provenance.publisher')",
            "assert prov.StagedGenerationPublisher is pub.StagedGenerationPublisher",
            "root = pathlib.Path(sys.argv[2])",
            "src = root / 'src.txt'",
            "src.write_text('hello', encoding='utf-8')",
            "pub.atomic_copy_file(src, root / 'dst.txt')",
            "assert (root / 'dst.txt').read_text(encoding='utf-8') == 'hello'",
        ]
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            probe_script,
            ",".join(BLOCKED_NON_STDLIB_PACKAGES),
            str(tmp_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure-stdlib probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_all_14_families_and_18_producer_modules_wire_staged_publication() -> None:
    """Verify all 14 PRODUCER_FAMILIES have wired staged-publication producer modules."""
    assert set(EXPECTED_PRODUCER_WIRING) == set(PRODUCER_FAMILIES)
    for family, relpaths in EXPECTED_PRODUCER_WIRING.items():
        saw_staged_publisher = False
        for relpath in relpaths:
            file_path = REPO_ROOT / relpath
            assert file_path.is_file(), f"Missing expected producer module for {family}: {relpath}"
            source = file_path.read_text(encoding="utf-8")
            uses_staged = "StagedGenerationPublisher" in source
            uses_atomic = "atomic_write_text" in source
            assert uses_staged or uses_atomic, (
                f"{relpath} ({family}) does not use StagedGenerationPublisher or atomic_write_text"
            )
            if uses_staged:
                saw_staged_publisher = True
        assert saw_staged_publisher, f"Producer family {family} has no StagedGenerationPublisher caller"


@pytest.mark.parametrize("producer_family", sorted(PRODUCER_FAMILIES))
def test_all_14_producer_families_staged_publication_round_trip(
    tmp_path: Path,
    producer_family: str,
) -> None:
    """StagedGenerationPublisher round-trips every family with SHA-256 verification and flat mirrors."""
    root = tmp_path / producer_family
    gen_id = default_generation_id(producer_family)
    publisher = StagedGenerationPublisher(root, producer_family, generation_id=gen_id)

    csv_name = f"{producer_family}.csv"
    staged_csv = publisher.stage_text(
        csv_name,
        "batch_size,time_ms\n1,0.5\n",
        logical_name=csv_name,
        measurement_family="CUDA_EVENT",
        flat_path=root / csv_name,
    )
    sidecar_name = f"{producer_family}_provenance.json"
    verification_status = "development_only" if producer_family == "step5_attention" else "verified"
    envelope = _make_envelope_for_files(
        producer_family=producer_family,
        files={csv_name: staged_csv},
        verification_status=verification_status,
    )
    publisher.stage_json(sidecar_name, envelope.to_dict(), flat_path=root / sidecar_name)

    manifest, pointer_path = publisher.commit(
        provenance=envelope,
        expected_cases=(f"{producer_family}:case0",),
    )

    expected_admitted = PRODUCER_FAMILIES[producer_family].admitted_by_default
    assert manifest.admitted is expected_admitted
    assert pointer_path == current_pointer_path(root, producer_family)
    assert (root / csv_name).read_bytes() == staged_csv.read_bytes()
    assert compute_file_sha256(root / sidecar_name) == compute_file_sha256(publisher.gen_dir / sidecar_name)

    resolved = resolve_current_generation(root, producer_family, require_admitted=False)
    assert resolved is not None
    res_manifest, res_manifest_path, _ = resolved
    assert res_manifest.generation_id == gen_id
    assert res_manifest.expected_files[csv_name].row_count == 1
    assert res_manifest_path.parent == publisher.gen_dir

    if expected_admitted:
        admitted_res = resolve_current_generation(root, producer_family, require_admitted=True)
        assert admitted_res is not None
    else:
        with pytest.raises(GenerationManifestError, match="admitted=False"):
            resolve_current_generation(root, producer_family, require_admitted=True)


def test_linear_op_cli_end_to_end_staged_publication_without_touching_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-table CLI round-trip emits staged generation, pointer, and flat mirrors safely."""
    from frontier.profiling.linear_op import main as linear_main

    allowlist_before = file_sha256(ALLOWLIST_PATH)
    out_root = tmp_path / "profiling_out"

    monkeypatch.setattr(linear_main, "run_preflight_version_and_dependency_checks", lambda **kw: None)
    monkeypatch.setattr(linear_main, "bind_vllm_op_adapter", lambda v: None)
    monkeypatch.setattr(linear_main, "_get_available_gpus", lambda n: [0])
    monkeypatch.setattr(
        "frontier.profiling.common.confirmation.confirm_profiling_execution",
        lambda **kw: True,
    )

    def _fake_profile_model(args, model, num_tokens_to_profile, pbar, *, attestation_state=None):
        attestation_state["last_platform"] = "cuda"
        attestation_state["last_topology"] = LaunchTopology(
            launcher="single_process",
            world_size=1,
            nnodes=1,
            nproc_per_node=1,
            tp_size=1,
        )
        attestation_state["last_receipts"] = (_make_receipt(producer_family="linear_op"),)
        return pd.DataFrame([{"num_tokens": 16, "tensor_parallel": 1, "mlp_up_proj": 0.125}])

    monkeypatch.setattr(linear_main, "profile_model", _fake_profile_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "linear_op",
            "--vllm_version",
            "v0.10.2",
            "--models",
            "qwen2_dense_test",
            "--device",
            "h800",
            "--num_gpus",
            "1",
            "--disable_ray",
            "--num_tensor_parallel_workers",
            "1",
            "--num_tokens_list",
            "16",
            "--profile_method",
            "cuda_event",
            "--output_dir",
            str(out_root),
            "--yes",
        ],
    )
    linear_main.main()

    assert file_sha256(ALLOWLIST_PATH) == allowlist_before
    model_root = out_root / "compute" / "h800" / "qwen2_dense_test"
    flat_csv = model_root / "linear_op.csv"
    flat_sidecar = model_root / "linear_op_provenance.json"
    flat_config = out_root / "compute" / "h800" / "linear_op_config.yaml"
    assert flat_csv.is_file()
    assert flat_sidecar.is_file()
    assert flat_config.is_file()

    resolved_csv = resolve_logical_file_in_root(
        model_root,
        "linear_op.csv",
        producer_family="linear_op",
        require_admitted=True,
    )
    assert resolved_csv is not None
    assert resolved_csv.file_entry.row_count == 1
    assert resolved_csv.file_path.read_bytes() == flat_csv.read_bytes()
    assert "linear_op_config.yaml" in resolved_csv.manifest.expected_files
    assert compute_file_sha256(
        resolved_csv.file_path.parent / "linear_op_config.yaml"
    ) == compute_file_sha256(flat_config)


def test_fault_injection_step5_attention_abort_after_cell_1_preserves_prior_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash after cell 1 of step5_attention leaves prior generation and flat CSVs untouched."""
    from frontier.measurement_contracts.step5_attention import OPERATOR_NAMES
    from frontier.profiling.attention.step5_attn import main as step5_main
    from frontier.profiling.attention.step5_attn import vllm_wrapper as step5_wrapper_mod
    from frontier.profiling.attention.step5_attn.rows import Step5ProfileResult, build_row
    from frontier.profiling.common.model_config import ModelConfig

    cells_file = tmp_path / "cells.json"
    cells_file.write_text(
        json.dumps(
            [
                {
                    "global_layer_id": 0,
                    "query_lens": [16],
                    "context_lens": [0],
                    "phase": "prefill",
                    "graph_mode": "none",
                },
                {
                    "global_layer_id": 0,
                    "query_lens": [32],
                    "context_lens": [0],
                    "phase": "prefill",
                    "graph_mode": "none",
                },
            ]
        ),
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    out_dir = tmp_path / "step5_out"
    model_cfg = ModelConfig.from_model_name("stepfun-ai/Step-5-Preview")
    stat = {"min": 0.1, "max": 0.2, "mean": 0.15, "median": 0.15, "std": 0.01, "count": 4}
    base_time_stats = {name: dict(stat) for name in (*OPERATOR_NAMES, "step5_layer_e2e")}

    state = {"fail_on_cell": None}

    class _FakeStep5Wrapper:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.call_idx = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def attest_runtime(self, *, vllm_version: str):
            return _make_receipt(producer_family="step5_attention").to_dict()

        def profile(self, cell, **kwargs):
            idx = self.call_idx
            self.call_idx += 1
            if state["fail_on_cell"] == idx:
                raise RuntimeError(f"Injected failure at cell {idx}")
            evidence = {
                "attention_backend": "STEP5_FAKE",
                "time_cv": 0.01,
                "trace_path": str(out_dir / "traces" / f"cell_{idx}.json"),
                "stability_pass": True,
            }
            ev_row = build_row(
                model_cfg,
                cell,
                tp=8,
                block_size=16,
                max_model_len=8192,
                runtime_signature="fake-sig",
                device="h800",
                time_stats=dict(base_time_stats),
                evidence=evidence,
                measurement_type="CUDA_EVENT",
            )
            ga_row = build_row(
                model_cfg,
                cell,
                tp=8,
                block_size=16,
                max_model_len=8192,
                runtime_signature="fake-sig",
                device="h800",
                time_stats=dict(base_time_stats),
                evidence=evidence,
                measurement_type="KERNEL_ONLY",
            )
            return Step5ProfileResult(event_row=ev_row, gpu_active_row=ga_row)

    monkeypatch.setattr(step5_main, "run_preflight_version_and_dependency_checks", lambda **kw: None)
    monkeypatch.setattr(step5_main, "ensure_unverified_runtime_output_allowed", lambda *a, **kw: None)
    monkeypatch.setattr(step5_main, "detect_platform", lambda _t: "cuda")
    monkeypatch.setattr(step5_wrapper_mod, "VllmStep5AttentionWrapper", _FakeStep5Wrapper)

    argv = [
        "--vllm_version",
        "step-5-preview",
        "--model",
        "stepfun-ai/Step-5-Preview",
        "--model-path",
        str(model_dir),
        "--device",
        "h800",
        "--tensor-parallel-size",
        "8",
        "--max-model-len",
        "8192",
        "--input-file",
        str(cells_file),
        "--output-dir",
        str(out_dir),
    ]
    step5_main.main(argv)

    model_root = out_dir / "compute" / "h800" / "stepfun-ai" / "Step-5-Preview"
    flat_csv = model_root / "step5_attention.csv"
    flat_ga_csv = model_root / "step5_attention_kernel_only.csv"
    flat_sidecar = model_root / "step5_attention_provenance.json"
    pointer = current_pointer_path(model_root, "step5_attention")
    assert pointer.is_file()
    gen1_pointer_bytes = pointer.read_bytes()
    gen1_csv_bytes = flat_csv.read_bytes()
    gen1_ga_bytes = flat_ga_csv.read_bytes()
    gen1_sidecar_bytes = flat_sidecar.read_bytes()
    assert len(pd.read_csv(flat_csv)) == 2
    assert json.loads((out_dir / "summary.json").read_text())["admitted"] is False
    resolved_gen1 = resolve_current_generation(model_root, "step5_attention", require_admitted=False)
    assert resolved_gen1 is not None and resolved_gen1[0].admitted is False
    with pytest.raises(GenerationManifestError, match="admitted=False"):
        resolve_current_generation(model_root, "step5_attention", require_admitted=True)

    # Inject crash on cell 2 after cell 1 has written inside staged gen2.
    state["fail_on_cell"] = 1
    with pytest.raises(RuntimeError, match="Injected failure at cell 1"):
        step5_main.main(argv)

    assert pointer.read_bytes() == gen1_pointer_bytes
    assert flat_csv.read_bytes() == gen1_csv_bytes
    assert flat_ga_csv.read_bytes() == gen1_ga_bytes
    assert flat_sidecar.read_bytes() == gen1_sidecar_bytes

    gen_dirs = sorted((model_root / "generations" / "step5_attention").iterdir())
    assert len(gen_dirs) == 2
    manifested = [d for d in gen_dirs if (d / "manifest.json").is_file()]
    unmanifested = [d for d in gen_dirs if not (d / "manifest.json").is_file()]
    assert len(manifested) == 1
    assert manifested[0].name == resolved_gen1[0].generation_id
    assert len(unmanifested) == 1
    assert (unmanifested[0] / "step5_attention.csv").is_file()
    fail_summary = json.loads((out_dir / "summary.json").read_text())
    assert fail_summary["complete"] is False
    assert fail_summary["actual_rows"] == 1
    assert fail_summary["admitted"] is False


def test_fault_injection_multi_file_reducer_abort_between_outputs_preserves_prior_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash between paired dsv4_tables outputs preserves prior pointer and flat tables."""
    from frontier.profiling.other_overhead.engine_step_ops import dsv4_tables
    from frontier.profiling.other_overhead.engine_step_ops.schema import (
        INPUT_PREPARATION_TABLE,
        INPUT_SCOPE,
        SAMPLING_COLUMNS,
        SAMPLING_SCOPE,
        SAMPLING_TABLE,
    )
    from frontier.profiling.common.offline_provenance import ValidatedOfflineLineage

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    attn_csv = tmp_path / "attention.csv"
    attn_csv.write_text("schema_version\n1\n", encoding="utf-8")
    tables_dir = tmp_path / "tables"

    fake_rows = [
        {"operator": INPUT_SCOPE, "run_tag": "on", "activity_count": 61, "time_stats.input_preparation.mean": 0.2},
        {"operator": SAMPLING_SCOPE, "run_tag": "on", SAMPLING_COLUMNS[0]: 1, "activity_count": 10, "time_stats.sampling.mean": 0.1},
    ]
    rv = {
        "vllm": "0.28.0",
        "torch": "2.9.0",
        "torch_cuda": "12.8",
        "triton": "3.5.0",
        "flashinfer-python": "0.6.0",
    }
    instr = DeclaredInstrumentation(kind="cuda_event_hooks", hooks=("replay",))
    receipt = ParticipantReceipt(
        global_rank=0,
        local_rank=0,
        node_rank=0,
        node_id="node-0",
        pid=1000,
        worker_kind="cpu_offline",
        device_name="CPU",
        device_capability="cpu",
        device_uuid="CPU-0000",
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        runtime_versions=rv,
        executed_provider="dsv4_tables_reduction",
        declared_instrumentation=instr,
        standalone_stamp=None,
    )
    fake_lineage = ValidatedOfflineLineage(
        vllm_version_label="v0.28.0",
        installed_vllm_version="0.28.0",
        runtime_versions=rv,
        runtime_fingerprint=compute_runtime_fingerprint(
            vllm_version_label="v0.28.0",
            installed_vllm_version="0.28.0",
            platform="cpu",
            op_family="engine_step_ops",
            execution_mode="offline_replay",
            executed_provider="dsv4_tables_reduction",
            runtime_versions=rv,
            declared_instrumentation=instr,
            device_sku="h200",
        ),
        verification_status="verified",
        declared_instrumentation=instr,
        offline_receipt=receipt,
        launch_topology=LaunchTopology(
            launcher="single_process",
            world_size=1,
            nnodes=1,
            nproc_per_node=1,
            tp_size=1,
        ),
        replay_parents=(
            ReplayParentRef(
                role="attention_table",
                path=str(attn_csv),
                sha256=compute_file_sha256(attn_csv),
                vllm_version_label="v0.28.0",
                installed_vllm_version="0.28.0",
            ),
        ),
        parent_evidence_paths=(),
        observed_nodes=(),
        expected_nodes=(),
        observed_cells=(),
        expected_cells=(),
        extrapolation=ExtrapolationMetadata(),
        device_sku="h200",
        device_names=("CPU",),
        device_capability="cpu",
        build_variant=None,
        source_revision=None,
        standalone_stamp=None,
        raw_engine_receipts=(),
        extra_metadata={},
    )

    monkeypatch.setattr(dsv4_tables, "ensure_unverified_runtime_output_allowed", lambda *a, **kw: None)
    monkeypatch.setattr(dsv4_tables, "validate_offline_lineage", lambda **kw: fake_lineage)
    monkeypatch.setattr(dsv4_tables, "reduce_replay_rows", lambda *a, **kw: (list(fake_rows), None, None))

    argv = [
        "replay",
        "--vllm_version",
        "v0.28.0",
        "--raw_dir",
        str(raw_dir),
        "--run_tag",
        "on",
        "--needs_logits_processing",
        "1",
        "--attention_table",
        str(attn_csv),
        "--output_dir",
        str(tables_dir),
    ]
    assert dsv4_tables.main(argv) == 0

    prep_flat = tables_dir / INPUT_PREPARATION_TABLE
    samp_flat = tables_dir / SAMPLING_TABLE
    pointer = current_pointer_path(tables_dir, "engine_step_ops")
    pointer_before = pointer.read_bytes()
    prep_before = prep_flat.read_bytes()
    samp_before = samp_flat.read_bytes()

    # Run second replay where 1st staged table writes and 2nd table fails mid-reducer.
    orig_write_table = dsv4_tables.write_table
    calls = {"count": 0}
    fake_rows[0]["activity_count"] = 999

    def _failing_second_table(path, rows):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("Injected write failure between paired tables")
        return orig_write_table(path, rows)

    monkeypatch.setattr(dsv4_tables, "write_table", _failing_second_table)
    with pytest.raises(OSError, match="Injected write failure between paired tables"):
        dsv4_tables.main(argv)

    assert pointer.read_bytes() == pointer_before
    assert prep_flat.read_bytes() == prep_before
    assert samp_flat.read_bytes() == samp_before
    gen_dirs = sorted((tables_dir / "generations" / "engine_step_ops").iterdir())
    assert len(gen_dirs) == 2
    assert sum((d / "manifest.json").is_file() for d in gen_dirs) == 1


def test_fault_injection_pre_swap_hook_leaves_pointer_and_flat_files_untouched(
    tmp_path: Path,
) -> None:
    """Crash immediately before pointer swap keeps prior generation, pointer, and flat files intact."""
    root = tmp_path / "linear_root"
    pub1 = StagedGenerationPublisher(root, "linear_op", generation_id="gen-001")
    csv1 = pub1.stage_text(
        "linear_op.csv",
        "num_tokens,time_ms\n16,1.0\n",
        logical_name="linear_op.csv",
        measurement_family="CUDA_EVENT",
        flat_path=root / "linear_op.csv",
    )
    env1 = _make_envelope_for_files(producer_family="linear_op", files={"linear_op.csv": csv1})
    pub1.stage_json("linear_op_provenance.json", env1.to_dict(), flat_path=root / "linear_op_provenance.json")
    _, pointer = pub1.commit(provenance=env1, expected_cases=("c16",))

    pointer_before = pointer.read_bytes()
    csv_before = (root / "linear_op.csv").read_bytes()
    sidecar_before = (root / "linear_op_provenance.json").read_bytes()

    pub2 = StagedGenerationPublisher(root, "linear_op", generation_id="gen-002")
    csv2 = pub2.stage_text(
        "linear_op.csv",
        "num_tokens,time_ms\n16,2.0\n",
        logical_name="linear_op.csv",
        measurement_family="CUDA_EVENT",
        flat_path=root / "linear_op.csv",
    )
    env2 = _make_envelope_for_files(producer_family="linear_op", files={"linear_op.csv": csv2})
    pub2.stage_json("linear_op_provenance.json", env2.to_dict(), flat_path=root / "linear_op_provenance.json")

    hook_saw_manifest = {}

    def _abort_before_swap(manifest, gen_dir: Path) -> None:
        hook_saw_manifest["manifest_exists"] = (gen_dir / "manifest.json").is_file()
        hook_saw_manifest["gen_id"] = manifest.generation_id
        raise RuntimeError("Injected crash immediately before pointer swap")

    with pytest.raises(RuntimeError, match="Injected crash immediately before pointer swap"):
        pub2.commit(provenance=env2, expected_cases=("c16",), pre_swap_hook=_abort_before_swap)

    assert hook_saw_manifest == {"manifest_exists": True, "gen_id": "gen-002"}
    assert pointer.read_bytes() == pointer_before
    assert (root / "linear_op.csv").read_bytes() == csv_before
    assert (root / "linear_op_provenance.json").read_bytes() == sidecar_before
    resolved = resolve_current_generation(root, "linear_op")
    assert resolved is not None and resolved[0].generation_id == "gen-001"


def test_p1_2_flat_allowlist_siblings_coexist_with_staged_family_without_interference(
    tmp_path: Path,
) -> None:
    """Flat Route 2 sibling files remain untouched alongside staged Route 1 family directories."""
    vllm_root = tmp_path / "vllm"
    model_dir = vllm_root / "v0.10.2" / "compute" / "h800" / "demo"
    model_dir.mkdir(parents=True)

    attn_csv = model_dir / "attention.csv"
    moe_csv = model_dir / "moe.csv"
    attn_csv.write_text("tokens,time_ms\n64,1.2\n", encoding="utf-8")
    moe_csv.write_text("tokens,time_ms\n64,2.3\n", encoding="utf-8")
    attn_before = attn_csv.read_bytes()
    moe_before = moe_csv.read_bytes()

    allowlist = build_historical_allowlist(vllm_root)
    write_historical_allowlist(vllm_root / HISTORICAL_ALLOWLIST_FILENAME, allowlist)
    assert allowlist.schema_version == ALLOWLIST_SCHEMA_VERSION

    pub = StagedGenerationPublisher(model_dir, "linear_op", generation_id="lin-001")
    staged_csv = pub.stage_text(
        "linear_op.csv",
        "tokens,time_ms\n64,0.4\n",
        logical_name="linear_op.csv",
        measurement_family="CUDA_EVENT",
        flat_path=model_dir / "linear_op.csv",
    )
    env = _make_envelope_for_files(producer_family="linear_op", files={"linear_op.csv": staged_csv})
    pub.commit(provenance=env, expected_cases=("demo:c64",))

    assert attn_csv.read_bytes() == attn_before
    assert moe_csv.read_bytes() == moe_before
    resolved = resolve_current_generation(model_dir, "linear_op")
    assert resolved is not None and resolved[0].generation_id == "lin-001"

    # Ignoring Route 1 staged trees + newly mirrored linear_op.csv validates historical siblings.
    def _ignore_non_historical(relpath: str) -> bool:
        return _is_route1_relpath(relpath) or relpath.endswith("/linear_op.csv")

    verified = verify_historical_inventory(vllm_root, allowlist, ignore_relpath=_ignore_non_historical)
    assert verified == allowlist


def test_p1_2_second_family_publication_preserves_first_family_pointer_and_generations(
    tmp_path: Path,
) -> None:
    """Publishing moe into shared model root leaves current.linear_op and its generations untouched."""
    shared_root = tmp_path / "compute" / "h800" / "demo"

    pub_lin = StagedGenerationPublisher(shared_root, "linear_op", generation_id="lin-gen")
    lin_csv = pub_lin.stage_text(
        "linear_op.csv",
        "tokens,time_ms\n16,0.5\n",
        logical_name="linear_op.csv",
        measurement_family="CUDA_EVENT",
        flat_path=shared_root / "linear_op.csv",
    )
    lin_env = _make_envelope_for_files(producer_family="linear_op", files={"linear_op.csv": lin_csv})
    _, lin_pointer = pub_lin.commit(provenance=lin_env, expected_cases=("c16",))
    lin_pointer_before = lin_pointer.read_bytes()

    pub_moe = StagedGenerationPublisher(shared_root, "moe", generation_id="moe-gen")
    moe_csv = pub_moe.stage_text(
        "moe.csv",
        "tokens,time_ms\n16,1.5\n",
        logical_name="moe.csv",
        measurement_family="CUDA_EVENT",
        flat_path=shared_root / "moe.csv",
    )
    moe_env = _make_envelope_for_files(producer_family="moe", files={"moe.csv": moe_csv})
    pub_moe.commit(provenance=moe_env, expected_cases=("c16",))

    assert lin_pointer.read_bytes() == lin_pointer_before
    res_lin = resolve_logical_file_in_root(shared_root, "linear_op.csv", producer_family="linear_op")
    res_moe = resolve_logical_file_in_root(shared_root, "moe.csv", producer_family="moe")
    assert res_lin is not None and res_lin.manifest.generation_id == "lin-gen"
    assert res_moe is not None and res_moe.manifest.generation_id == "moe-gen"


def test_p1_2_pinned_reader_survives_mid_run_pointer_swap(tmp_path: Path) -> None:
    """Reader pinned to gen1 still reads intact gen1 bytes after concurrent pointer swap to gen2."""
    root = tmp_path / "compute" / "h800" / "demo"

    pub1 = StagedGenerationPublisher(root, "linear_op", generation_id="gen-1")
    csv1 = pub1.stage_text(
        "linear_op.csv",
        "tokens,time_ms\n16,1.1\n",
        logical_name="linear_op.csv",
        measurement_family="CUDA_EVENT",
        flat_path=root / "linear_op.csv",
    )
    env1 = _make_envelope_for_files(producer_family="linear_op", files={"linear_op.csv": csv1})
    pub1.commit(provenance=env1, expected_cases=("c16",))

    pinned = resolve_logical_file_in_root(root, "linear_op.csv", producer_family="linear_op")
    assert pinned is not None
    pinned_bytes = pinned.file_path.read_bytes()

    pub2 = StagedGenerationPublisher(root, "linear_op", generation_id="gen-2")
    csv2 = pub2.stage_text(
        "linear_op.csv",
        "tokens,time_ms\n16,2.2\n",
        logical_name="linear_op.csv",
        measurement_family="CUDA_EVENT",
        flat_path=root / "linear_op.csv",
    )
    env2 = _make_envelope_for_files(producer_family="linear_op", files={"linear_op.csv": csv2})
    pub2.commit(provenance=env2, expected_cases=("c16",))

    assert pinned.file_path.is_file()
    assert pinned.file_path.read_bytes() == pinned_bytes
    latest = resolve_logical_file_in_root(root, "linear_op.csv", producer_family="linear_op")
    assert latest is not None and latest.manifest.generation_id == "gen-2"
    assert latest.file_path != pinned.file_path
    assert latest.file_path.read_bytes() != pinned_bytes
    assert (root / "linear_op.csv").read_bytes() == latest.file_path.read_bytes()


def test_manifest_validation_tamper_extrapolated_and_completeness_guards(tmp_path: Path) -> None:
    """Completeness/rank/family mismatches, SHA-256 tampering, and extrapolated flags fail closed."""
    root = tmp_path / "guards"

    # 1. Missing/mismatched cases, measurement families, and ranks are rejected on commit.
    pub = StagedGenerationPublisher(root, "moe", generation_id="bad-meta")
    csv_path = pub.stage_text("moe.csv", "tokens,time_ms\n8,0.3\n", measurement_family="CUDA_EVENT")
    env = _make_envelope_for_files(producer_family="moe", files={"moe.csv": csv_path})

    with pytest.raises(GenerationManifestError, match="Case completeness mismatch"):
        pub.commit(provenance=env, expected_cases=("c8", "c16"), observed_cases=("c8",))
    with pytest.raises(GenerationManifestError, match="Measurement family mismatch"):
        pub.commit(
            provenance=env,
            expected_cases=("c8",),
            expected_measurement_families=("CUDA_EVENT", "KERNEL_ONLY"),
            observed_measurement_families=("CUDA_EVENT",),
        )
    with pytest.raises(GenerationManifestError, match="Contributing rank mismatch"):
        pub.commit(
            provenance=env,
            expected_cases=("c8",),
            expected_ranks=(0, 1),
            contributing_ranks=(0,),
        )
    assert not current_pointer_path(root, "moe").exists()

    # 2. Extrapolated provenance is rejected for admitted timing resolution without allow_extrapolated=True.
    extrap_pub = StagedGenerationPublisher(root, "cpu_overhead", generation_id="extrap-1")
    extrap_csv = extrap_pub.stage_text(
        "cpu_overhead.csv",
        "batch_size,time_ms\n1,0.2\n",
        logical_name="cpu_overhead.csv",
        measurement_family="VLLM_CPU_OVERHEAD_REPLAY",
        flat_path=root / "cpu_overhead.csv",
    )
    extrap_meta = ExtrapolationMetadata(
        has_extrapolated_rows=True,
        extrapolated_row_count=1,
        extrapolation_method="analytical_tp_scaling",
        extrapolated_keys=("tp=8",),
    )
    extrap_env = _make_envelope_for_files(
        producer_family="cpu_overhead",
        files={"cpu_overhead.csv": extrap_csv},
        measurement_family="VLLM_CPU_OVERHEAD_REPLAY",
        verification_status="extrapolated",
        extrapolation=extrap_meta,
    )
    manifest, _ = extrap_pub.commit(
        provenance=extrap_env,
        expected_cases=("tp=8",),
        allow_extrapolated=True,
    )
    assert manifest.provenance.extrapolation.has_extrapolated_rows is True
    with pytest.raises(GenerationManifestError, match="extrapolated"):
        resolve_current_generation(root, "cpu_overhead", require_admitted=True, allow_extrapolated=False)
    assert resolve_current_generation(root, "cpu_overhead", require_admitted=True, allow_extrapolated=True) is not None

    # 3. On-disk SHA-256 tamper (same byte size) triggers GenerationManifestError on resolve/validate.
    extrap_csv.write_text("batch_size,time_ms\n1,9.2\n", encoding="utf-8")
    with pytest.raises(GenerationManifestError, match="sha256 .* != expected"):
        resolve_current_generation(root, "cpu_overhead", allow_extrapolated=True)
    with pytest.raises(GenerationManifestError, match="sha256 .* != expected"):
        validate_generation_manifest(
            json.loads((extrap_pub.gen_dir / "manifest.json").read_text(encoding="utf-8")),
            generation_root=extrap_pub.gen_dir,
            allow_extrapolated=True,
        )

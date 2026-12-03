"""Reusable staged-generation and external-receipt helpers for Frontier tests.

All helpers write artifacts strictly through production ``frontier.provenance``
contracts and ``StagedGenerationPublisher`` so tests exercise the real Route 1
and external qualified receipt paths rather than bypassing consumer admission.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from frontier.provenance import (
    ArtifactDigest,
    DeclaredInstrumentation,
    ExtrapolationMetadata,
    GenerationManifest,
    LaunchTopology,
    ParticipantReceipt,
    PRODUCER_FAMILIES,
    ProvenanceEnvelopeV2,
    ReplayParentRef,
    StagedGenerationPublisher,
    VLLM_INSTALLED_VERSIONS,
    compute_file_sha256,
    count_csv_data_rows,
    default_generation_id,
    file_sha256,
)


_UNSET = object()

_RUNTIME_VERSIONS_BY_LABEL: dict[str, dict[str, str]] = {
    "v0.10.2": {
        "vllm": "0.10.2",
        "torch": "2.7.0",
        "torch_cuda": "12.4",
        "triton": "3.2.0",
        "flashinfer-python": "0.3.1",
    },
    "v0.28.0": {
        "vllm": "0.28.0",
        "torch": "2.9.0",
        "torch_cuda": "12.8",
        "triton": "3.5.0",
        "flashinfer-python": "0.6.0",
    },
    "step-5-preview": {
        "vllm": "0.1.dev22912+g8224bb82f",
        "torch": "2.8.0",
        "torch_cuda": "12.8",
        "triton": "3.4.0",
        "flashinfer-python": "0.4.0",
    },
}

_ROCM_RUNTIME_VERSIONS: dict[str, str] = {
    "vllm": "0.10.2",
    "torch": "2.7.0+rocm6.3",
    "torch_hip": "6.3",
    "triton": "3.2.0",
    "amd-aiter": "0.1.0",
}

_VERSIONED_LINEAR_PROVIDERS: dict[str, str] = {
    "v0.10.2": "vllm_v0_10_fp8_linear",
    "v0.28.0": "vllm_v0_28_fp8_linear",
    "step-5-preview": "vllm_step5_fp8_linear",
}

_FAMILY_CONTRACT_DEFAULTS: dict[str, dict[str, Any]] = {
    "linear_op": {
        "vllm_version_label": "v0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_v0_10_fp8_linear",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "moe": {
        "vllm_version_label": "v0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_fused",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "attention": {
        "vllm_version_label": "v0.10.2",
        "platform": "cuda",
        "execution_mode": "standalone",
        "executed_provider": "standalone_flashinfer",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": "standalone_flashinfer",
    },
    "dsa_attention": {
        "vllm_version_label": "v0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_dsa_native",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "dsv4_attention": {
        "vllm_version_label": "v0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_dsv4_eager",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "step5_attention": {
        "vllm_version_label": "step-5-preview",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_step5_attention",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "gdn_attention": {
        "vllm_version_label": "v0.10.2",
        "platform": "rocm",
        "execution_mode": "native",
        "executed_provider": "vllm_rocm_aiter_triton_dispatch",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "collectives": {
        "vllm_version_label": "v0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "nccl",
        "instrumentation_kind": "collective_observer",
        "standalone_stamp": None,
    },
    "step5_decode_sequence": {
        "vllm_version_label": "step-5-preview",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "nccl",
        "instrumentation_kind": "collective_observer",
        "standalone_stamp": None,
    },
    "nixl_kv_read": {
        "vllm_version_label": "v0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_nixl_kv_read",
        "instrumentation_kind": "none",
        "standalone_stamp": None,
    },
    "kernel_gap": {
        "vllm_version_label": "v0.10.2",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_kernel_gap_eager",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "engine_step_ops": {
        "vllm_version_label": "v0.28.0",
        "platform": "cuda",
        "execution_mode": "native",
        "executed_provider": "vllm_dsv4_kv_cache_blocks",
        "instrumentation_kind": "cuda_event_hooks",
        "standalone_stamp": None,
    },
    "cpu_overhead": {
        "vllm_version_label": "v0.10.2",
        "platform": "cpu",
        "execution_mode": "offline_replay",
        "executed_provider": "vllm_cpu_probe",
        "instrumentation_kind": "cpu_probe",
        "standalone_stamp": None,
    },
    "pp_stage_boundary": {
        "vllm_version_label": "v0.10.2",
        "platform": "cpu",
        "execution_mode": "offline_replay",
        "executed_provider": "pp_stage_boundary_materialize",
        "instrumentation_kind": "cpu_probe",
        "standalone_stamp": None,
    },
}


def _resolve_family_settings(
    producer_family: str,
    *,
    vllm_version_label: str | None,
    platform: str | None,
    execution_mode: str | None,
    executed_provider: str | None,
    instrumentation_kind: str | None,
    standalone_stamp: Any,
) -> dict[str, Any]:
    base = dict(_FAMILY_CONTRACT_DEFAULTS[producer_family])
    resolved_label = vllm_version_label or base["vllm_version_label"]
    resolved_platform = platform or base["platform"]
    resolved_mode = execution_mode or base["execution_mode"]
    resolved_provider = executed_provider
    if resolved_provider is None:
        if producer_family == "linear_op" and resolved_platform == "cuda":
            resolved_provider = _VERSIONED_LINEAR_PROVIDERS[resolved_label]
        elif (
            producer_family == "attention"
            and resolved_label == "v0.28.0"
            and platform is None
        ):
            resolved_platform = "cpu"
            resolved_mode = "offline_replay"
            resolved_provider = "vllm_mla_cuda_op_log"
        else:
            resolved_provider = base["executed_provider"]
    resolved_instr = instrumentation_kind or base["instrumentation_kind"]
    if standalone_stamp is _UNSET:
        resolved_stamp = (
            None
            if (producer_family == "attention" and resolved_label == "v0.28.0")
            else base["standalone_stamp"]
        )
    else:
        resolved_stamp = standalone_stamp

    if resolved_platform == "rocm":
        runtime_versions = dict(_ROCM_RUNTIME_VERSIONS)
        runtime_versions["vllm"] = VLLM_INSTALLED_VERSIONS[resolved_label]
    else:
        runtime_versions = dict(_RUNTIME_VERSIONS_BY_LABEL[resolved_label])
        if resolved_platform == "cpu":
            runtime_versions.pop("torch_cuda", None)
    return {
        "vllm_version_label": resolved_label,
        "installed_vllm_version": VLLM_INSTALLED_VERSIONS[resolved_label],
        "platform": resolved_platform,
        "execution_mode": resolved_mode,
        "executed_provider": resolved_provider,
        "instrumentation_kind": resolved_instr,
        "standalone_stamp": resolved_stamp,
        "runtime_versions": runtime_versions,
    }


def _build_test_envelope(
    *,
    producer_family: str,
    staged_files: Mapping[str, Path],
    settings: Mapping[str, Any],
    measurement_family: str,
    verification_status: str,
    device_sku: str,
    device_names: tuple[str, ...] | None,
    extrapolation: ExtrapolationMetadata | None,
    ranks: tuple[int, ...],
    extra_metadata: Mapping[str, Any] | None,
) -> ProvenanceEnvelopeV2:
    spec = PRODUCER_FAMILIES[producer_family]
    instr_kind = settings["instrumentation_kind"]
    hooks = () if instr_kind == "none" else ("scope",)
    worker_kind = "cpu_offline" if settings["execution_mode"] == "offline_replay" else "driver"
    is_cpu = settings["platform"] == "cpu"
    is_rocm = settings["platform"] == "rocm"
    default_dev_names = (
        ("CPU",)
        if is_cpu
        else (("AMD Instinct MI355X",) if is_rocm else (f"NVIDIA {device_sku.upper()}",))
    )
    resolved_dev_names = device_names if device_names is not None else default_dev_names
    dev_capability = "cpu" if is_cpu else ("gfx950" if is_rocm else "sm90")
    topology = LaunchTopology(
        launcher="single_process" if len(ranks) == 1 else "torchrun",
        world_size=len(ranks),
        nnodes=1,
        nproc_per_node=len(ranks),
        tp_size=len(ranks),
    )
    receipts = tuple(
        ParticipantReceipt(
            global_rank=rank,
            local_rank=rank,
            node_rank=0,
            node_id="node-0",
            pid=1000 + rank,
            worker_kind=worker_kind,
            device_name=resolved_dev_names[0],
            device_capability=dev_capability,
            device_uuid=f"GPU-{rank:04d}",
            vllm_version_label=settings["vllm_version_label"],
            installed_vllm_version=settings["installed_vllm_version"],
            runtime_versions=dict(settings["runtime_versions"]),
            executed_provider=settings["executed_provider"],
            declared_instrumentation=DeclaredInstrumentation(
                kind=instr_kind,
                hooks=hooks,
                engine_fingerprint=("fp-cpu-probe" if instr_kind == "cpu_probe" else None),
            ),
            standalone_stamp=settings["standalone_stamp"],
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
        for relpath, file_path in sorted(staged_files.items())
    )
    is_offline = settings["execution_mode"] == "offline_replay"
    first_file = next(path for _, path in sorted(staged_files.items()))
    replay_parents = (
        (
            ReplayParentRef(
                role="raw_log",
                path="raw.jsonl",
                sha256=compute_file_sha256(first_file),
                vllm_version_label=settings["vllm_version_label"],
                installed_vllm_version=settings["installed_vllm_version"],
            ),
        )
        if is_offline
        else ()
    )
    return ProvenanceEnvelopeV2(
        vllm_version_label=settings["vllm_version_label"],
        installed_vllm_version=settings["installed_vllm_version"],
        platform=settings["platform"],
        op_family=spec.op_family,
        producer_family=producer_family,
        execution_mode=settings["execution_mode"],
        executed_provider=settings["executed_provider"],
        measurement_family=measurement_family,
        verification_status=verification_status,
        runtime_versions=dict(settings["runtime_versions"]),
        declared_instrumentation=DeclaredInstrumentation(
            kind=instr_kind,
            hooks=hooks,
            engine_fingerprint=("fp-cpu-probe" if instr_kind == "cpu_probe" else None),
        ),
        launch_topology=topology,
        participant_receipts=receipts,
        device_sku=device_sku,
        device_names=resolved_dev_names,
        device_capability=dev_capability,
        standalone_stamp=settings["standalone_stamp"],
        kernel_provenance=settings["standalone_stamp"],
        artifacts=digests,
        replay_parents=replay_parents,
        is_offline_reduced=is_offline,
        extrapolation=extrapolation or ExtrapolationMetadata(),
        extra_metadata=dict(extra_metadata or {}),
    )


def publish_test_generation(
    root_dir: str | os.PathLike[str],
    producer_family: str,
    files: Mapping[str, bytes | bytearray | str | os.PathLike[str]],
    *,
    generation_id: str | None = None,
    vllm_version_label: str | None = None,
    device_sku: str | None = None,
    device_names: tuple[str, ...] | None = None,
    measurement_family: str = "CUDA_EVENT",
    verification_status: str | None = None,
    admitted: bool | None = None,
    coverage_status: str = "complete",
    mirror_flat: bool = True,
    extrapolation: ExtrapolationMetadata | None = None,
    ranks: tuple[int, ...] = (0,),
    executed_provider: str | None = None,
    platform: str | None = None,
    execution_mode: str | None = None,
    instrumentation_kind: str | None = None,
    standalone_stamp: Any = _UNSET,
    extra_metadata: Mapping[str, Any] | None = None,
) -> tuple[GenerationManifest, dict[str, Path]]:
    """Stage ``files`` via ``StagedGenerationPublisher`` and swap ``current.<family>``."""
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    if producer_family not in PRODUCER_FAMILIES:
        raise ValueError(f"Unknown producer_family {producer_family!r}")
    settings = _resolve_family_settings(
        producer_family,
        vllm_version_label=vllm_version_label,
        platform=platform,
        execution_mode=execution_mode,
        executed_provider=executed_provider,
        instrumentation_kind=instrumentation_kind,
        standalone_stamp=standalone_stamp,
    )
    resolved_status = (
        verification_status
        if verification_status is not None
        else ("development_only" if producer_family == "step5_attention" else "verified")
    )
    resolved_sku = (
        device_sku
        if device_sku is not None
        else (
            "cpu"
            if settings["platform"] == "cpu"
            else ("mi355x" if settings["platform"] == "rocm" else "h800")
        )
    )
    gen_id = generation_id or default_generation_id(prefix=producer_family)
    publisher = StagedGenerationPublisher(root, producer_family, generation_id=gen_id)

    staged_files: dict[str, Path] = {}
    flat_paths: dict[str, Path] = {}
    for relpath, content in files.items():
        norm_rel = Path(relpath).as_posix().lstrip("/")
        flat_dest = (root / norm_rel) if mirror_flat else None
        if isinstance(content, (bytes, bytearray, memoryview)):
            staged = publisher.stage_bytes(
                norm_rel,
                bytes(content),
                logical_name=norm_rel,
                measurement_family=measurement_family,
                flat_path=flat_dest,
            )
        elif isinstance(content, os.PathLike):
            staged = publisher.stage_copy(
                content,
                norm_rel,
                logical_name=norm_rel,
                measurement_family=measurement_family,
                flat_path=flat_dest,
            )
        else:
            staged = publisher.stage_text(
                norm_rel,
                str(content),
                logical_name=norm_rel,
                measurement_family=measurement_family,
                flat_path=flat_dest,
            )
        staged_files[norm_rel] = staged
        flat_paths[norm_rel] = flat_dest if flat_dest is not None else staged

    envelope = _build_test_envelope(
        producer_family=producer_family,
        staged_files=staged_files,
        settings=settings,
        measurement_family=measurement_family,
        verification_status=resolved_status,
        device_sku=resolved_sku,
        device_names=device_names,
        extrapolation=extrapolation,
        ranks=ranks,
        extra_metadata=extra_metadata,
    )
    manifest, _ = publisher.commit(
        provenance=envelope,
        expected_cases=sorted(staged_files),
        coverage_status=coverage_status,
        admitted=admitted,
    )
    return manifest, flat_paths


def stage_existing_test_files(
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    producer_family: str,
    root_dir: str | os.PathLike[str] | None = None,
    generation_id: str | None = None,
    vllm_version_label: str | None = None,
    device_sku: str | None = None,
    platform: str | None = None,
    executed_provider: str | None = None,
    measurement_family: str = "CUDA_EVENT",
    verification_status: str | None = None,
    admitted: bool | None = None,
    coverage_status: str = "complete",
    mirror_flat: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
) -> GenerationManifest:
    """Publish already-written test file(s) under a real Route 1 staged generation."""
    raw_paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    if not raw_paths:
        raise ValueError("stage_existing_test_files requires at least one path")
    resolved_paths = [Path(os.path.abspath(os.fspath(p))) for p in raw_paths]
    if root_dir is None:
        parents = {p.parent for p in resolved_paths}
        if len(parents) == 1:
            root = next(iter(parents))
        else:
            root = Path(os.path.commonpath([str(p.parent) for p in resolved_paths]))
    else:
        root = Path(os.path.abspath(os.fspath(root_dir)))

    files_map: dict[str, Path] = {}
    for p in resolved_paths:
        relpath = p.relative_to(root).as_posix()
        files_map[relpath] = p

    manifest, _ = publish_test_generation(
        root,
        producer_family,
        files_map,
        generation_id=generation_id,
        vllm_version_label=vllm_version_label,
        device_sku=device_sku,
        platform=platform,
        executed_provider=executed_provider,
        measurement_family=measurement_family,
        verification_status=verification_status,
        admitted=admitted,
        coverage_status=coverage_status,
        mirror_flat=mirror_flat,
        extra_metadata=extra_metadata,
    )
    return manifest


def write_external_qualified_receipt(
    artifact_path: str | os.PathLike[str],
    *,
    artifact_kind: str,
    vllm_version_label: str = "v0.28.0",
    installed_vllm_version: str | None = None,
    device_sku: str = "h800",
    device_name: str | None = None,
    evidence: Sequence[str | os.PathLike[str]] | None = None,
    verdict: str = "PASS",
) -> Path:
    """Write a valid sibling ``.admission.json`` receipt using ``external_qualified_receipt.v1``."""
    target = Path(os.path.abspath(os.fspath(artifact_path)))
    if not target.is_file():
        raise FileNotFoundError(f"Artifact missing for receipt creation: {target}")
    receipt_path = target.with_suffix(".admission.json")
    artifact_bytes = target.read_bytes()
    artifact_sha = file_sha256(target)

    if evidence is None:
        default_evidence = target.parent / f"{target.stem}.qualification_evidence.txt"
        default_evidence.write_text(
            f"qualified evidence for {target.name} ({artifact_kind})\n",
            encoding="utf-8",
        )
        evidence_paths = [default_evidence]
    else:
        evidence_paths = [Path(os.path.abspath(os.fspath(p))) for p in evidence]

    evidence_entries = []
    for ev_path in evidence_paths:
        rel = ev_path.relative_to(target.parent).as_posix()
        evidence_entries.append({"path": rel, "sha256": file_sha256(ev_path)})

    payload: dict[str, Any] = {
        "schema_version": "external_qualified_receipt.v1",
        "artifact_kind": artifact_kind,
        "verdict": verdict,
        "artifact_sha256": artifact_sha,
        "byte_size": len(artifact_bytes),
        "vllm_version_label": vllm_version_label,
        "installed_vllm_version": (
            installed_vllm_version
            if installed_vllm_version is not None
            else VLLM_INSTALLED_VERSIONS[vllm_version_label]
        ),
        "device_sku": device_sku,
        "evidence": evidence_entries,
    }
    if device_name is not None:
        payload["device_name"] = device_name
    receipt_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt_path

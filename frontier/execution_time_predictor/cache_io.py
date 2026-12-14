"""Durable local cache persistence helpers for predictor artifacts."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from frontier.provenance.admission import (
    AdmissionPolicy,
    AdmittedInput,
    RunAdmissionSnapshot,
    admit_path,
    admitted_dataset_fingerprint,
    has_admitted_or_present_input,
)
from frontier.provenance.uniformity import build_provenance_cache_identity


@contextmanager
def _atomic_destination(cache_file: str | os.PathLike[str], mode: str):
    """Publish a cache file only after the complete payload is on disk.

    The temporary file lives beside the destination so ``os.replace`` is an
    atomic same-filesystem operation.  A failed or interrupted dump therefore
    cannot expose a truncated final cache file to another predictor process.
    """

    destination = Path(cache_file)
    temporary_path: str | None = None
    try:
        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        with os.fdopen(file_descriptor, mode) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    except BaseException:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
        raise


def atomic_pickle_dump(value: Any, cache_file: str | os.PathLike[str]) -> None:
    """Atomically publish a complete estimator or prediction pickle."""

    with _atomic_destination(cache_file, "wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def atomic_json_dump(value: Any, cache_file: str | os.PathLike[str]) -> None:
    """Atomically publish a complete JSON artifact manifest."""

    with _atomic_destination(cache_file, "w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)


def build_cache_provenance_identity(
    *,
    snapshot: RunAdmissionSnapshot | None = None,
    policy: AdmissionPolicy | None = None,
    admitted_inputs: Sequence[AdmittedInput] | None = None,
    cluster_type: Any = None,
    compute_sku: str | None = None,
    network_sku: str | None = None,
    uniformity_digest: str | None = None,
    include_manifest_identity: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> str | None:
    """Compute a deterministic provenance cache identity, or ``None`` when unpinned."""
    normalized_entries: list[AdmittedInput] = []
    for entry in admitted_inputs or ():
        if not include_manifest_identity and snapshot is None:
            normalized_entries.append(
                replace(
                    entry,
                    resolved_path=entry.requested_path,
                    generation_id=None,
                    manifest_sha256=None,
                )
            )
        else:
            normalized_entries.append(entry)
    return build_provenance_cache_identity(
        snapshot=snapshot,
        policy=policy,
        admitted_inputs=normalized_entries,
        cluster_type=cluster_type,
        compute_sku=compute_sku,
        network_sku=network_sku,
        uniformity_digest=uniformity_digest,
        extra=extra,
    )


def resolve_provenance_cache_identity_for_inputs(
    *,
    snapshot: RunAdmissionSnapshot | None = None,
    policy: AdmissionPolicy | None = None,
    has_explicit_policy: bool = False,
    paths: Sequence[str | os.PathLike[str] | None] = (),
    admitted_inputs: Sequence[AdmittedInput] = (),
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    cluster_type: Any = None,
    compute_sku: str | None = None,
    network_sku: str | None = None,
    uniformity_digest: str | None = None,
    include_manifest_identity: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> str | None:
    """Resolve admitted inputs from snapshot/policy and return canonical provenance identity."""
    resolved_entries: list[AdmittedInput] = list(admitted_inputs)
    seen_keys = {
        (os.fspath(entry.requested_path), os.fspath(entry.resolved_path), entry.sha256)
        for entry in resolved_entries
    }
    effective_policy = policy or (snapshot.policy if snapshot is not None else None)

    for raw_path in paths:
        if not raw_path:
            continue
        path_str = os.fspath(raw_path)
        if not path_str or path_str == "unused":
            continue
        admitted: AdmittedInput | None = (
            snapshot.lookup(path_str) if snapshot is not None else None
        )
        if admitted is None and (snapshot is not None or has_explicit_policy):
            present, found = has_admitted_or_present_input(
                path_str,
                policy=effective_policy,
                snapshot=snapshot,
                producer_family=producer_family,
                expected_vllm_version=expected_vllm_version,
            )
            if present and found is not None:
                admitted = found
        if admitted is not None:
            key = (
                os.fspath(admitted.requested_path),
                os.fspath(admitted.resolved_path),
                admitted.sha256,
            )
            if key not in seen_keys:
                seen_keys.add(key)
                resolved_entries.append(admitted)

    if (
        snapshot is None
        and not has_explicit_policy
        and not resolved_entries
        and not uniformity_digest
        and not extra
    ):
        return None

    return build_cache_provenance_identity(
        snapshot=snapshot,
        policy=(effective_policy if (has_explicit_policy or snapshot is not None) else None),
        admitted_inputs=resolved_entries,
        cluster_type=cluster_type,
        compute_sku=compute_sku,
        network_sku=network_sku,
        uniformity_digest=uniformity_digest,
        include_manifest_identity=include_manifest_identity,
        extra=extra,
    )


def dataset_fingerprint(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    include_provenance: bool = False,
    cluster_type: Any = None,
    compute_sku: str | None = None,
    network_sku: str | None = None,
    uniformity_digest: str | None = None,
    include_manifest_identity: bool = True,
) -> str:
    """Identify admitted bytes and, when requested, full provenance and policy digests."""

    if not include_provenance:
        return admitted_dataset_fingerprint(
            path,
            policy=policy,
            snapshot=snapshot,
            producer_family=producer_family,
            expected_vllm_version=expected_vllm_version,
        )
    admitted = admit_path(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
    )
    prov_id = build_cache_provenance_identity(
        snapshot=snapshot,
        policy=policy,
        admitted_inputs=(admitted,),
        cluster_type=cluster_type,
        compute_sku=compute_sku,
        network_sku=network_sku,
        uniformity_digest=uniformity_digest,
        include_manifest_identity=include_manifest_identity,
    )
    return prov_id if prov_id is not None else admitted.sha256


def provenance_dataset_fingerprint(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    cluster_type: Any = None,
    compute_sku: str | None = None,
    network_sku: str | None = None,
    uniformity_digest: str | None = None,
    include_manifest_identity: bool = True,
) -> str:
    """Identify an admitted dataset with full provenance, sidecar, and policy digests."""
    return dataset_fingerprint(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
        include_provenance=True,
        cluster_type=cluster_type,
        compute_sku=compute_sku,
        network_sku=network_sku,
        uniformity_digest=uniformity_digest,
        include_manifest_identity=include_manifest_identity,
    )

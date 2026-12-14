"""Exact, input-bound NIXL READ costs for the measured KV cache transfer."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from pathlib import Path

from frontier.attention.memory import (
    AttentionKVCacheCapacity,
    AttentionKVCacheComponent,
    AttentionKVCacheGroup,
)
from frontier.entities.kv_cache_transfer_info import NixlTransferCoverage, ReplicaTopology
from frontier.model_architectures import get_model_architecture_profile
from frontier.provenance.admission import (
    AdmissionPolicy,
    RunAdmissionSnapshot,
    has_admitted_or_present_input,
    read_admitted_json,
)

SCHEMA = "nixl_read_cost.v2"


@dataclass(frozen=True)
class _Read:
    coverage: NixlTransferCoverage
    transfer_bytes_per_rank: int
    time_ms: float


@dataclass(frozen=True)
class _EntryKey:
    """What one table entry was measured on; a run must match it exactly."""

    model_architecture_profile: str
    cache_capacity: AttentionKVCacheCapacity
    source_device: str
    target_device: str
    source_topology: ReplicaTopology
    target_topology: ReplicaTopology

    def describe(self) -> str:
        def side(device: str, topology: ReplicaTopology) -> str:
            return (
                f"{device} TP{topology.attention_tp} DP{topology.attention_dp} "
                f"EP{topology.moe_ep} PP{topology.pipeline_stages}"
            )

        capacity = self.cache_capacity
        return (
            f"[{self.model_architecture_profile}, cache {capacity.family_id} "
            f"block {capacity.block_size} layers {capacity.num_layers}, "
            f"source {side(self.source_device, self.source_topology)}, "
            f"target {side(self.target_device, self.target_topology)}]"
        )


def _load_entry(entry: dict) -> tuple[_EntryKey, dict[int, _Read]]:
    for field in ("model_architecture_profile", "profile_identity", "source_device", "target_device"):
        if not isinstance(entry[field], str) or not entry[field].strip():
            raise ValueError(f"Measured NIXL entry requires {field}")
    layout = dict(entry["cache_capacity"])
    layout["components"] = tuple(AttentionKVCacheComponent(**row) for row in layout["components"])
    layout["groups"] = tuple(AttentionKVCacheGroup(**row) for row in layout["groups"])
    key = _EntryKey(
        model_architecture_profile=entry["model_architecture_profile"],
        cache_capacity=AttentionKVCacheCapacity(**layout),
        source_device=entry["source_device"],
        target_device=entry["target_device"],
        source_topology=ReplicaTopology(**entry["source_topology"]),
        target_topology=ReplicaTopology(**entry["target_topology"]),
    )
    reads = {}
    for row in entry["measurements"]:
        coverage = NixlTransferCoverage(
            num_prefill_tokens=row["num_prefill_tokens"],
            num_computed_tokens=row["num_computed_tokens"],
            cache_capacity=key.cache_capacity,
            source_topology=key.source_topology,
            target_topology=key.target_topology,
            source_device=key.source_device,
            target_device=key.target_device,
            profile_identity=entry["profile_identity"],
            duration_scope=entry["duration_scope"],
        )
        size = row["transfer_bytes_per_rank"]
        duration = row["time_ms"]
        if type(size) is not int or size <= 0:
            raise ValueError("Measured NIXL payload bytes must be a positive integer")
        if isinstance(duration, bool) or not isinstance(duration, Real) or not isfinite(duration) or duration <= 0:
            raise ValueError("Measured NIXL READ cost must be positive and finite")
        if coverage.num_prefill_tokens in reads:
            raise ValueError(
                f"Measured NIXL entry {key.describe()} repeats prompt length {coverage.num_prefill_tokens}"
            )
        reads[coverage.num_prefill_tokens] = _Read(coverage, size, float(duration))
    if not reads:
        raise ValueError(f"Measured NIXL entry {key.describe()} has no measurement rows")
    return key, reads


class NixlReadCost:
    """A measured NIXL READ table of schema ``nixl_read_cost.v2``.

    Each entry covers one model architecture profile, cache layout, device pair
    and source/target replica topology; its rows cover exact prompt lengths.
    Nothing is interpolated or extrapolated. Input validity establishes a
    consumable cost contract, not independent native qualification; the
    canonical gate owns that evidence requirement.
    """

    def __init__(self, entries: dict[_EntryKey, dict[int, _Read]]):
        self._entries = entries
        self._reads = {
            read.coverage: read for reads in entries.values() for read in reads.values()
        }

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        admission_policy: AdmissionPolicy | None = None,
        admission_snapshot: RunAdmissionSnapshot | None = None,
    ) -> "NixlReadCost":
        policy = (
            admission_policy
            if admission_policy is not None
            else (
                admission_snapshot.policy
                if admission_snapshot is not None
                else AdmissionPolicy.strict()
            )
        )
        present, _ = has_admitted_or_present_input(
            path,
            policy=policy,
            snapshot=admission_snapshot,
            producer_family="nixl_kv_read",
        )
        if not present:
            raise FileNotFoundError(f"Measured NIXL READ table {path} does not exist")
        document, _ = read_admitted_json(
            path,
            policy=policy,
            snapshot=admission_snapshot,
            producer_family="nixl_kv_read",
        )
        try:
            if document["schema"] != SCHEMA:
                raise ValueError(
                    f"Measured NIXL READ table {path} has schema {document['schema']!r}; expected {SCHEMA!r}"
                )
            entries = {}
            for entry in document["entries"]:
                key, reads = _load_entry(entry)
                if key in entries:
                    raise ValueError(f"Measured NIXL READ table {path} repeats the entry {key.describe()}")
                entries[key] = reads
            if not entries:
                raise ValueError(f"Measured NIXL READ table {path} has no entries")
        except (KeyError, TypeError) as error:
            raise ValueError(f"Incomplete measured NIXL READ table {path}: {error}") from error
        return cls(entries)

    def get_coverage(
        self, *, request, source_replica_config, target_replica_config, cache_capacity,
    ) -> NixlTransferCoverage:
        profiles = {
            get_model_architecture_profile(config.model_config).profile_id
            for config in (source_replica_config, target_replica_config)
        }
        if len(profiles) != 1:
            raise ValueError(f"Measured NIXL requires one model architecture profile on both sides, got {sorted(profiles)}")
        key = _EntryKey(
            model_architecture_profile=profiles.pop(),
            cache_capacity=cache_capacity,
            source_device=source_replica_config.device,
            target_device=target_replica_config.device,
            source_topology=ReplicaTopology.of_replica(source_replica_config),
            target_topology=ReplicaTopology.of_replica(target_replica_config),
        )
        reads = self._entries.get(key)
        if reads is None:
            covered = "; ".join(entry.describe() for entry in self._entries)
            raise ValueError(f"No measured NIXL entry covers {key.describe()}. Covered entries: {covered}")
        read = reads.get(request.num_prefill_tokens)
        if read is None:
            raise ValueError(
                f"Measured NIXL entry {key.describe()} has no row for prompt length "
                f"{request.num_prefill_tokens}. Covered prompt lengths: {sorted(reads)}"
            )
        return read.coverage

    def get_time_ms(self, *, coverage, payload) -> float:
        read = self._reads.get(coverage)
        if read is None:
            raise ValueError("Measured NIXL coverage does not belong to this table")
        if payload.transfer_bytes_per_rank != read.transfer_bytes_per_rank:
            raise ValueError("Measured NIXL payload does not match the reserved prefix")
        return read.time_ms

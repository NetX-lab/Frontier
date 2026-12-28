"""Collective-sim CC backend implementation."""

from __future__ import annotations

import importlib
import os
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from frontier.cc_backend.backends.measured_cc_backend import (
    MeasuredCCBackend,
    MeasuredCCOutOfRangeError,
)
from frontier.cc_backend.base_cc_backend import BaseCCBackend
from frontier.cc_backend.cc_backend_config import (
    COLLECTIVE_SIM_HARDWARE_FIELDS,
    CollectiveSimCCBackendConfig,
    MeasuredCCBackendConfig,
)
from frontier.cc_backend.cc_backend_factory import CCBackendFactory
from frontier.logger import init_logger
from frontier.operators.spec import CollectiveImplementation
from frontier.types import CCBackendType, ClusterType

logger = init_logger(__name__)

Payload = int | tuple[int, ...] | tuple[tuple[int, ...], ...]
PredictionKey = tuple[str, Payload, bool, str, tuple[int, ...], tuple[int, int, int, int]]


class CollectiveSimCCBackend(BaseCCBackend):
    """Topology-aware CC backend based on collective-sim."""

    _KNOWN_DOMAINS = frozenset(
        {
            "TP",
            "CP",
            "DP",
            "EP",
            "PP",
            "ATTN_TP",
            "MOE_TP",
            "ATTN_DP",
            "MOE_EP",
        }
    )
    _DOMAIN_TO_COLLECTIVE_SIM = {
        "TP": "TP",
        "ATTN_TP": "TP",
        "MOE_TP": "TP",
        "CP": "CP",
        "DP": "DP",
        "ATTN_DP": "DP",
        "EP": "EP",
        "MOE_EP": "EP",
        # collective-sim has no PP dimension; CP is used as PP proxy.
        "PP": "CP",
    }

    def __init__(
        self,
        config: CollectiveSimCCBackendConfig,
        cluster_type: ClusterType,
        device_type: str,
        network_device: str,
        num_devices: int,
        *,
        vllm_spec=None,
        admission_policy=None,
        admission_snapshot=None,
    ) -> None:
        super().__init__(
            config,
            cluster_type,
            device_type,
            network_device,
            num_devices,
            vllm_spec=vllm_spec,
            admission_policy=admission_policy,
            admission_snapshot=admission_snapshot,
        )

        self._config: CollectiveSimCCBackendConfig = config
        self._cache_size = int(config.prediction_cache_size)
        if self._cache_size <= 0:
            raise ValueError(
                f"prediction_cache_size must be > 0, got {self._cache_size}"
            )
        self._prediction_cache: OrderedDict[PredictionKey, float] = OrderedDict()
        self._prediction_cache_requests = 0
        self._prediction_cache_hits = 0
        self._prediction_cache_instance_hits = 0
        self._prediction_cache_misses = 0
        self._evictions = self._runner_launches = 0
        self._cold_runner_wall_s = self._total_wall_s = 0.0

        self._repo_root = self._resolve_collective_sim_repo_root()
        self._python_root = self._repo_root / "python"
        self._collective_sim = self._load_collective_sim_core()

        self._placement_order = self._parse_placement_order(config.placement_order)
        self._runner_out_dir = self._resolve_runner_out_dir(config)

        self._validate_cluster_parallelism_consistency()

        self._single_server_backend: Optional[MeasuredCCBackend] = None
        if config.single_server_price_source == "measured":
            single_config = MeasuredCCBackendConfig(
                profiling_data_dir=config.profiling_data_dir,
                cache_dir=config.cache_dir,
                no_cache=config.no_cache,
                collective_scaling_factors=config.collective_scaling_factors,
                summary_csv_path=config.summary_csv_path,
            )
            if self._vllm_spec is not None:
                single_config._vllm_spec = self._vllm_spec
            single_config._admission_policy = getattr(self, "_admission_policy", None)
            single_config._admission_snapshot = getattr(self, "_admission_snapshot", None)
            single_config._uniformity_report = getattr(self, "_uniformity_report", None)
            single_config._uniformity_digest = getattr(self, "_uniformity_digest", None)
            self._single_server_backend = MeasuredCCBackend(
                single_config,
                cluster_type, device_type, network_device, num_devices,
                single_server_rows_only=True,
                vllm_spec=self._vllm_spec,
                admission_policy=getattr(self, "_admission_policy", None),
                admission_snapshot=getattr(self, "_admission_snapshot", None),
            )

    def _resolve_collective_sim_repo_root(self) -> Path:
        """Resolve collective-sim repo root for both main workspaces and git worktrees."""
        direct_repo_root = Path(__file__).resolve().parent / "collective-sim"
        if (direct_repo_root / "python").exists():
            return direct_repo_root

        current = Path(__file__).resolve()
        for ancestor in current.parents:
            candidate = ancestor / "frontier" / "cc_backend" / "backends" / "collective-sim"
            if (candidate / "python").exists():
                return candidate

        raise FileNotFoundError(
            "Unable to locate collective-sim repository root. "
            f"Checked direct path {direct_repo_root} and ancestor-derived "
            "frontier/cc_backend/backends/collective-sim paths."
        )

    def _load_collective_sim_core(self):
        """Load the collective-sim Python package lazily with explicit submodule bootstrap."""
        if not self._python_root.exists():
            raise FileNotFoundError(
                f"collective-sim python package path does not exist: {self._python_root}"
            )

        python_root_str = str(self._python_root)
        if python_root_str not in sys.path:
            sys.path.insert(0, python_root_str)

        try:
            return importlib.import_module("collective_sim_core")
        except Exception as exc:  # pragma: no cover - import-path dependent
            raise RuntimeError(
                "Failed to import collective_sim_core. "
                f"python_root={self._python_root}, error={exc}"
            ) from exc

    def _resolve_runner_out_dir(self, config: CollectiveSimCCBackendConfig) -> str:
        """Resolve a writable output directory for htsim runner artifacts."""
        if config.runner_out_dir:
            out_dir = Path(config.runner_out_dir)
        else:
            out_dir = (
                Path(config.cache_dir)
                / "collective-sim"
                / self._cluster_type.name.lower()
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(out_dir, os.W_OK):
            raise PermissionError(f"runner_out_dir is not writable: {out_dir}")
        return str(out_dir)

    def _parse_placement_order(self, placement_order: str) -> Tuple[str, ...]:
        dims = tuple(
            dim.strip().upper() for dim in str(placement_order).split(",") if dim.strip()
        )
        if not dims:
            raise ValueError("placement_order must be a non-empty comma-separated list")

        unknown = [dim for dim in dims if dim not in {"TP", "CP", "DP", "EP"}]
        if unknown:
            raise ValueError(
                f"placement_order contains unsupported dims: {unknown}. "
                "Supported dims: TP,CP,DP,EP"
            )
        return self._collective_sim.unique_dims(dims)

    def _validate_cluster_parallelism_consistency(self) -> None:
        cfg = self._config
        if cfg.cluster_servers <= 0:
            raise ValueError(f"cluster_servers must be > 0, got {cfg.cluster_servers}")
        if cfg.cluster_gpus_per_server <= 0:
            raise ValueError(
                "cluster_gpus_per_server must be > 0, got "
                f"{cfg.cluster_gpus_per_server}"
            )

        for field_name in ("parallel_tp", "parallel_cp", "parallel_dp", "parallel_ep"):
            value = int(getattr(cfg, field_name))
            if value <= 0:
                raise ValueError(f"{field_name} must be > 0, got {value}")

        nodes = int(cfg.cluster_servers) * int(cfg.cluster_gpus_per_server)
        parallel_nodes = (
            int(cfg.parallel_tp)
            * int(cfg.parallel_cp)
            * int(cfg.parallel_dp)
            * int(cfg.parallel_ep)
        )
        if nodes != parallel_nodes:
            raise ValueError(
                "collective-sim cluster/parallel dims mismatch: "
                f"servers*gpus_per_server={nodes}, tp*cp*dp*ep={parallel_nodes}"
            )

    def _normalize_comm_domain(self, comm_domain: Optional[str]) -> str:
        if not comm_domain:
            raise ValueError(
                "collective-sim backend requires explicit comm_domain "
                "(ATTN_TP/MOE_TP/DP/EP/PP)"
            )

        domain = comm_domain.strip().upper()
        if domain not in self._KNOWN_DOMAINS:
            raise ValueError(
                f"Unsupported comm_domain={comm_domain!r}. "
                f"Supported domains: {sorted(self._KNOWN_DOMAINS)}"
            )

        return "ATTN_DP" if domain == "DP" else domain

    def _measured_comm_domain(self, comm_domain: Optional[str]) -> str:
        """Resolve the domain key used against single-server measured curves."""
        normalized = self._normalize_comm_domain(comm_domain)
        if normalized == "TP" and self._cluster_type != ClusterType.DECODE_FFN:
            return "ATTN_TP"
        return normalized

    def _get_static_parallel_dim_sizes(self) -> Dict[str, int]:
        cfg = self._config
        return {
            "TP": int(cfg.parallel_tp),
            "CP": int(cfg.parallel_cp),
            "DP": int(cfg.parallel_dp),
            "EP": int(cfg.parallel_ep),
        }

    def _has_runtime_parallelism_metadata(self) -> bool:
        cfg = self._config
        required = (
            cfg.runtime_num_replicas,
            cfg.runtime_num_pipeline_stages,
            cfg.runtime_attn_tensor_parallel_size,
            cfg.runtime_attn_dp,
            cfg.runtime_moe_tensor_parallel_size,
            cfg.runtime_moe_expert_parallel_size,
        )
        return all(value is not None for value in required)

    def _get_attention_parallel_dim_sizes(self) -> Dict[str, int]:
        if not self._has_runtime_parallelism_metadata():
            return self._get_static_parallel_dim_sizes()

        cfg = self._config
        return {
            "TP": int(cfg.runtime_attn_tensor_parallel_size),
            "CP": int(cfg.runtime_num_pipeline_stages),
            # runtime_num_replicas is scheduler capacity, not a collective
            # participant dimension. This backend models one complete pod.
            "DP": int(cfg.runtime_attn_dp),
            "EP": 1,
        }

    def _get_moe_parallel_dim_sizes(self) -> Dict[str, int]:
        if not self._has_runtime_parallelism_metadata():
            return self._get_static_parallel_dim_sizes()

        cfg = self._config
        return {
            "TP": int(cfg.runtime_moe_tensor_parallel_size),
            "CP": int(cfg.runtime_num_pipeline_stages),
            # MoE EP/TP ranks are local to one Replica pod. Outer replicas do
            # not form a shared DP group for workload execution.
            "DP": 1,
            "EP": int(cfg.runtime_moe_expert_parallel_size),
        }

    def _validate_selected_parallel_dim_sizes(
        self,
        parallel_dim_sizes: Dict[str, int],
        *,
        context: str,
    ) -> Dict[str, int]:
        nodes = int(self._config.cluster_servers) * int(self._config.cluster_gpus_per_server)
        parallel_nodes = (
            int(parallel_dim_sizes["TP"])
            * int(parallel_dim_sizes["CP"])
            * int(parallel_dim_sizes["DP"])
            * int(parallel_dim_sizes["EP"])
        )
        if nodes != parallel_nodes:
            raise ValueError(
                f"collective-sim per-call parallel dims mismatch for {context}: "
                f"servers*gpus_per_server={nodes}, tp*cp*dp*ep={parallel_nodes}, "
                f"parallel_dim_sizes={parallel_dim_sizes}"
            )
        return parallel_dim_sizes

    def _is_shared_domain_cluster(self) -> bool:
        return self._cluster_type in {
            ClusterType.MONOLITHIC,
            ClusterType.PREFILL,
            ClusterType.DECODE,
        }

    def _uses_shared_domain_moe_execution_world(
        self,
        *,
        normalized_domain: str,
    ) -> bool:
        if normalized_domain not in {"MOE_TP", "MOE_EP", "EP"}:
            return False
        if not self._has_runtime_parallelism_metadata():
            return False
        if not self._is_shared_domain_cluster():
            return False
        return max(
            int(self._config.runtime_moe_tensor_parallel_size or 1),
            int(self._config.runtime_moe_expert_parallel_size or 1),
        ) > 1

    def _select_parallel_dim_sizes(
        self,
        *,
        normalized_domain: str,
        participant_count: int,
    ) -> Dict[str, int]:
        attn_parallelism = self._validate_selected_parallel_dim_sizes(
            self._get_attention_parallel_dim_sizes(),
            context="attention layout",
        )
        moe_parallelism_raw: Optional[Dict[str, int]] = None
        moe_parallelism_cache: Optional[Dict[str, int]] = None

        def _get_raw_moe_parallelism() -> Dict[str, int]:
            nonlocal moe_parallelism_raw
            if moe_parallelism_raw is None:
                moe_parallelism_raw = self._get_moe_parallel_dim_sizes()
            return moe_parallelism_raw

        def _has_valid_moe_parallelism() -> bool:
            parallel_dim_sizes = _get_raw_moe_parallelism()
            nodes = int(self._config.cluster_servers) * int(self._config.cluster_gpus_per_server)
            parallel_nodes = (
                int(parallel_dim_sizes["TP"])
                * int(parallel_dim_sizes["CP"])
                * int(parallel_dim_sizes["DP"])
                * int(parallel_dim_sizes["EP"])
            )
            return nodes == parallel_nodes

        def _validated_moe_parallelism() -> Dict[str, int]:
            nonlocal moe_parallelism_cache
            if moe_parallelism_cache is None:
                moe_parallelism_cache = self._validate_selected_parallel_dim_sizes(
                    _get_raw_moe_parallelism(),
                    context="moe layout",
                )
            return moe_parallelism_cache

        if normalized_domain in {"ATTN_TP"}:
            return attn_parallelism
        if normalized_domain in {"MOE_TP"}:
            if self._uses_shared_domain_moe_execution_world(
                normalized_domain=normalized_domain,
            ):
                return attn_parallelism
            return _validated_moe_parallelism()
        if normalized_domain in {"ATTN_DP", "DP"}:
            return attn_parallelism
        if normalized_domain in {"MOE_EP", "EP"}:
            if self._uses_shared_domain_moe_execution_world(
                normalized_domain=normalized_domain,
            ):
                return attn_parallelism
            return _validated_moe_parallelism()
        if normalized_domain in {"CP", "PP"}:
            if self._cluster_type == ClusterType.DECODE_FFN:
                return _validated_moe_parallelism()
            return attn_parallelism
        if normalized_domain == "TP":
            if not self._has_runtime_parallelism_metadata():
                return attn_parallelism
            if self._cluster_type == ClusterType.DECODE_FFN:
                return _validated_moe_parallelism()
            if self._cluster_type == ClusterType.DECODE_ATTN:
                return attn_parallelism
            if not _has_valid_moe_parallelism():
                return attn_parallelism

            moe_parallelism = _validated_moe_parallelism()
            if attn_parallelism == moe_parallelism:
                return attn_parallelism

            raise ValueError(
                "Ambiguous comm_domain='TP' for a shared attention/MoE runtime layout. "
                "Use comm_domain='ATTN_TP' or 'MOE_TP' explicitly. "
                f"cluster_type={self._cluster_type}, "
                f"attention_layout={attn_parallelism}, moe_layout={moe_parallelism}, "
                f"participant_count={participant_count}"
            )
        return attn_parallelism

    def _get_effective_domain_size(
        self,
        *,
        normalized_domain: str,
        mapped_domain: str,
        parallel_dim_sizes: Dict[str, int],
    ) -> int:
        if self._uses_shared_domain_moe_execution_world(
            normalized_domain=normalized_domain,
        ):
            return int(parallel_dim_sizes["TP"]) * int(parallel_dim_sizes["DP"])
        return self._get_domain_size(
            mapped_domain=mapped_domain,
            parallel_dim_sizes=parallel_dim_sizes,
        )

    def _build_shared_domain_moe_participant_ranks(
        self,
        *,
        participant_count: int,
        parallel_dim_sizes: Dict[str, int],
    ) -> Tuple[int, ...]:
        coords = {"TP": 0, "CP": 0, "DP": 0, "EP": 0}
        participant_ranks = []
        for dp_index in range(int(parallel_dim_sizes["DP"])):
            for tp_index in range(int(parallel_dim_sizes["TP"])):
                participant_ranks.append(
                    self._linearize_rank(
                        {**coords, "TP": tp_index, "DP": dp_index},
                        parallel_dim_sizes,
                    )
                )
        return tuple(participant_ranks[:participant_count])

    def _get_domain_size(
        self,
        *,
        mapped_domain: str,
        parallel_dim_sizes: Dict[str, int],
    ) -> int:
        return int(parallel_dim_sizes[mapped_domain])

    def _get_rank_strides(self, parallel_dim_sizes: Dict[str, int]) -> Dict[str, int]:
        strides: Dict[str, int] = {}
        stride = 1
        for dim in self._placement_order:
            strides[dim] = stride
            stride *= int(parallel_dim_sizes[dim])
        return strides

    def _linearize_rank(
        self,
        coords: Dict[str, int],
        parallel_dim_sizes: Dict[str, int],
    ) -> int:
        rank = 0
        strides = self._get_rank_strides(parallel_dim_sizes)
        for dim in self._placement_order:
            rank += int(coords.get(dim, 0)) * int(strides[dim])
        return rank

    def _build_participant_ranks(
        self,
        *,
        normalized_domain: str,
        mapped_domain: str,
        participant_count: int,
        parallel_dim_sizes: Dict[str, int],
        first_coordinate: int = 0,
    ) -> Tuple[int, ...]:
        if self._uses_shared_domain_moe_execution_world(
            normalized_domain=normalized_domain,
        ):
            return self._build_shared_domain_moe_participant_ranks(
                participant_count=participant_count,
                parallel_dim_sizes=parallel_dim_sizes,
            )

        coords = {"TP": 0, "CP": 0, "DP": 0, "EP": 0}
        return tuple(
            self._linearize_rank(
                {**coords, mapped_domain: first_coordinate + index},
                parallel_dim_sizes,
            )
            for index in range(participant_count)
        )

    def _build_collective_spec(
        self,
        *,
        kind: str,
        tensor_bytes: Payload,
        mapped_domain: str,
        participant_ranks: Tuple[int, ...],
    ) -> Dict[str, Any]:
        cfg = self._config
        collective_spec: Dict[str, Any] = {
            "kind": kind,
            "domain_dims": [mapped_domain],
            "placement_order": list(self._placement_order),
            "exclude_intra_server": bool(cfg.collective_exclude_intra_server),
            "use_triggers": bool(cfg.collective_use_triggers),
            "allreduce_model": str(cfg.allreduce_model),
            "allgather_model": str(cfg.allgather_model),
            "reducescatter_model": str(cfg.reducescatter_model),
            "alltoall_model": str(cfg.alltoall_model),
            "alltoall_channels": int(cfg.alltoall_channels),
            "alltoall_chunk_bytes": int(cfg.alltoall_chunk_bytes),
            "alltoall_chunk_inflight_per_peer": int(
                cfg.alltoall_chunk_inflight_per_peer
            ),
            "nchannels": int(getattr(cfg, "nchannels", 8)),
        }
        ranked = (kind in ("allgather", "reducescatter") and isinstance(tensor_bytes, tuple)
                  and isinstance(tensor_bytes[0], tuple))
        collective_spec["rank_tensor_bytes" if ranked else "tensor_bytes"] = tensor_bytes
        # Omitting explicit ranks runs the same DP shards concurrently on every TP rail.
        if not (ranked and mapped_domain == "DP"):
            collective_spec["participant_ranks"] = list(participant_ranks)
        if kind == "p2p":
            collective_spec.update(
                {
                    "p2p_src_index": int(cfg.p2p_src_index),
                    "p2p_dst_index": int(cfg.p2p_dst_index),
                    "p2p_direction": str(cfg.p2p_direction),
                }
            )
        return collective_spec

    def _build_scenario(
        self,
        *,
        kind: str,
        tensor_bytes: Payload,
        mapped_domain: str,
        participant_ranks: Tuple[int, ...],
        parallel_dim_sizes: Dict[str, int],
    ) -> Dict[str, Any]:
        cfg = self._config
        hardware: Dict[str, Dict[str, Any]] = {"topology": {}, "network": {}, "intra_server": {}}
        for field_name, (section, key, no_profile_value) in COLLECTIVE_SIM_HARDWARE_FIELDS.items():
            value = getattr(cfg, field_name)
            if value is None:
                if cfg.scenario_profile:
                    continue
                value = no_profile_value
            hardware[section][key] = value
        scenario: Dict[str, Any] = {
            "cluster": {
                "servers": int(cfg.cluster_servers),
                "gpus_per_server": int(cfg.cluster_gpus_per_server),
            },
            "parallelism": {
                "tp": int(parallel_dim_sizes["TP"]),
                "cp": int(parallel_dim_sizes["CP"]),
                "dp": int(parallel_dim_sizes["DP"]),
                "ep": int(parallel_dim_sizes["EP"]),
            },
            **hardware,
            "runner": {
                "end_us": cfg.runner_end_us,
                "build": bool(cfg.runner_build),
                "progress": bool(cfg.runner_progress),
                "print_args": bool(cfg.runner_print_args),
                "stop_on_finished": bool(cfg.runner_stop_on_finished),
                "heartbeat_s": cfg.runner_heartbeat_s,
                "out_dir": self._runner_out_dir,
            },
            "collective": self._build_collective_spec(
                kind=kind,
                tensor_bytes=tensor_bytes,
                mapped_domain=mapped_domain,
                participant_ranks=participant_ranks,
            ),
        }

        if cfg.scenario_profile:
            scenario["scenario_profile"] = str(cfg.scenario_profile)
        return scenario

    def _get_cached_prediction(self, key: PredictionKey) -> Optional[float]:
        if key not in self._prediction_cache:
            return None

        value = self._prediction_cache.pop(key)
        self._prediction_cache[key] = value
        return value

    def _set_cached_prediction(self, key: PredictionKey, value: float) -> None:
        self._prediction_cache[key] = value
        if len(self._prediction_cache) > self._cache_size:
            self._prediction_cache.popitem(last=False)
            self._evictions += 1

    def get_prediction_cache_stats(self) -> Dict[str, int]:
        """Return lightweight runtime stats for the in-memory prediction cache."""
        return {
            "requests": int(self._prediction_cache_requests),
            "hits": int(self._prediction_cache_hits),
            "instance_hits": int(self._prediction_cache_instance_hits),
            "shared_hits": 0,
            "misses": int(self._prediction_cache_misses),
            "unique_entries": int(len(self._prediction_cache)),
            "resident_entries": int(len(self._prediction_cache)),
            "cache_capacity": int(self._cache_size),
        }

    def get_runtime_stats(self) -> dict:
        return dict(calls=self._prediction_cache_requests, resident_keys=len(self._prediction_cache),
                    hits=self._prediction_cache_hits, misses=self._prediction_cache_misses, evictions=self._evictions,
                    runner_launches=self._runner_launches, cold_runner_wall_s=self._cold_runner_wall_s,
                    total_wall_s=self._total_wall_s)

    def _predict_collective_time(self, scenario: Dict[str, Any]) -> float:
        """Invoke collective-sim predictor and return predicted time in ms."""
        start = time.perf_counter()
        result = self._collective_sim.predict_collective_time(scenario, repo_root=str(self._repo_root))
        # The ranked zero-flow path needs no native simulation.
        if result.get("raw_runner_payload", {}).get("expected_flows") != 0:
            self._runner_launches += 1
            self._cold_runner_wall_s += time.perf_counter() - start
        predicted = float(result["predicted_time_ms"])
        if predicted < 0:
            raise ValueError(f"collective-sim returned negative time: {predicted}")
        return predicted

    def _resolve_participants(
        self, comm_domain: Optional[str], participant_count: int, source_stage: Optional[int] = None,
    ) -> Tuple[str, Dict[str, int], Tuple[int, ...]]:
        """Place a group on the pod: its mapped domain, dimension sizes and ranks.

        A pipeline send starts at its source stage; every other group starts at the pod's first rank.
        """
        normalized_domain = self._normalize_comm_domain(comm_domain)
        mapped_domain = self._DOMAIN_TO_COLLECTIVE_SIM[normalized_domain]
        parallel_dim_sizes = self._select_parallel_dim_sizes(
            normalized_domain=normalized_domain,
            participant_count=participant_count,
        )
        self._collective_sim.validate_placement_order(self._placement_order, parallel_dim_sizes)
        domain_size = self._get_effective_domain_size(
            normalized_domain=normalized_domain,
            mapped_domain=mapped_domain,
            parallel_dim_sizes=parallel_dim_sizes,
        )
        pipeline_send = normalized_domain == "PP" and source_stage is not None
        if pipeline_send:
            self._validate_pipeline_send(source_stage, domain_size)
        first_coordinate = source_stage if pipeline_send else 0
        if first_coordinate + participant_count > domain_size:
            raise ValueError(
                f"{normalized_domain} has effective size {domain_size}; requested {participant_count} "
                f"participants from coordinate {first_coordinate}"
            )
        participant_ranks = self._build_participant_ranks(
            normalized_domain=normalized_domain,
            mapped_domain=mapped_domain,
            participant_count=participant_count,
            parallel_dim_sizes=parallel_dim_sizes,
            first_coordinate=first_coordinate,
        )
        return mapped_domain, parallel_dim_sizes, participant_ranks

    def _validate_pipeline_send(self, source_stage: int, num_stages: int) -> None:
        """A pipeline send is one flow from its stage, participant 0, to the next, participant 1."""
        if type(source_stage) is not int or not 0 <= source_stage < num_stages - 1:
            raise ValueError(
                f"pipeline stage {source_stage!r} does not send in a {num_stages}-stage "
                "pipeline: a send leaves a whole-numbered stage before the last"
            )
        cfg = self._config
        selectors = (cfg.p2p_src_index, cfg.p2p_dst_index, cfg.p2p_direction)
        # Types are compared too: False, True and 0.0 equal the forward pair's indices.
        if tuple(map(type, selectors)) != (int, int, str) or selectors != (0, 1, "0->1"):
            raise ValueError(
                "a pipeline send is one flow from its stage to the next and needs "
                "p2p_src_index=0, p2p_dst_index=1 and p2p_direction='0->1', got "
                f"p2p_src_index={selectors[0]!r}, p2p_dst_index={selectors[1]!r} and "
                f"p2p_direction={selectors[2]!r}"
            )

    def _in_one_server(self, ranks: tuple[int, ...]) -> bool:
        gpus_per_server = int(self._config.cluster_gpus_per_server)
        return len({rank // gpus_per_server for rank in ranks}) == 1

    def measured_backend_for(
        self, comm_domain, num_devices, *, source_stage=None,
    ) -> Optional[MeasuredCCBackend]:
        """The measured backend when it prices one-server groups and this group sits in one server.

        ``source_stage`` is the stage a pipeline send leaves from. It places a group on the
        PP domain at that stage; groups on other domains ignore it.
        """
        if self._single_server_backend is None:
            return None
        participants = self._resolve_participants(comm_domain, num_devices, source_stage)
        if num_devices <= 1 or not self._in_one_server(participants[2]):
            return None
        return self._single_server_backend

    def _predict(
        self,
        *,
        kind: str,
        tensor_bytes: int,
        comm_domain: Optional[str],
        participant_count: int,
        source_stage: Optional[int] = None,
        cuda_graph: bool = False,
    ) -> float:
        self._validate_data_size(tensor_bytes)

        participants = self._resolve_participants(comm_domain, participant_count, source_stage)
        return self._predict_for_participants(kind, int(tensor_bytes), participants, cuda_graph)

    def _predict_for_participants(self, kind: str, tensor_bytes: Payload, participants, cuda_graph: bool = False) -> float:
        start = time.perf_counter()
        mapped_domain, parallel_dim_sizes, participant_ranks = participants
        dim_signature = (
            int(parallel_dim_sizes["TP"]),
            int(parallel_dim_sizes["CP"]),
            int(parallel_dim_sizes["DP"]),
            int(parallel_dim_sizes["EP"]),
        )
        key = (kind, tensor_bytes, bool(cuda_graph), mapped_domain, participant_ranks, dim_signature)
        self._prediction_cache_requests += 1
        cached = self._get_cached_prediction(key)
        if cached is not None:
            self._prediction_cache_hits += 1
            self._prediction_cache_instance_hits += 1
            self._total_wall_s += time.perf_counter() - start
            return cached
        self._prediction_cache_misses += 1

        scenario = self._build_scenario(
            kind=kind,
            tensor_bytes=tensor_bytes,
            mapped_domain=mapped_domain,
            participant_ranks=participant_ranks,
            parallel_dim_sizes=parallel_dim_sizes,
        )
        try:
            predicted = self._predict_collective_time(scenario)
        finally:
            self._total_wall_s += time.perf_counter() - start
        self._set_cached_prediction(key, predicted)
        return predicted

    def estimate_intra_server_allreduce_launch_overhead_ms(
        self,
        *,
        num_devices: int,
        comm_domain: Optional[str] = None,
    ) -> float:
        self._validate_num_devices(num_devices, "allreduce")
        if num_devices <= 1:
            return 0.0
        participants = self._resolve_participants(comm_domain, num_devices)
        mapped_domain, parallel_dim_sizes, participant_ranks = participants
        if self._single_server_backend is not None and self._in_one_server(participant_ranks):
            return 0.0
        # The launch term is independent of size; use the smallest valid AllReduce operand.
        launch_overhead_us = self._collective_sim.estimate_intra_server_allreduce_launch_overhead_us(
            self._build_scenario(
                kind="allreduce",
                tensor_bytes=1,
                mapped_domain=mapped_domain,
                participant_ranks=participant_ranks,
                parallel_dim_sizes=parallel_dim_sizes,
            )
        )
        return launch_overhead_us / 1000.0

    def _predict_allreduce(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
        *,
        cuda_graph: bool = False,
    ) -> float:
        self._validate_num_devices(num_devices, "allreduce")
        if num_devices <= 1:
            return 0.0
        measured = self.measured_backend_for(comm_domain, num_devices)
        if measured is not None:
            return measured._predict_allreduce(
                data_size_bytes,
                num_devices,
                cluster_type,
                self._measured_comm_domain(comm_domain),
                cuda_graph=cuda_graph,
            )
        return self._predict(
            kind="allreduce",
            cuda_graph=cuda_graph,
            tensor_bytes=data_size_bytes,
            comm_domain=comm_domain,
            participant_count=num_devices,
        )

    def _predict_allgather(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        self._validate_num_devices(num_devices, "allgather")
        if num_devices <= 1:
            return 0.0
        measured = self.measured_backend_for(comm_domain, num_devices)
        if measured is not None:
            return measured._predict_allgather(
                data_size_bytes, num_devices, cluster_type, self._measured_comm_domain(comm_domain)
            )
        return self._predict(
            kind="allgather",
            tensor_bytes=data_size_bytes,
            comm_domain=comm_domain,
            participant_count=num_devices,
        )

    def _predict_allgather_group(self, tensor_bytes, num_devices, cluster_type=None, comm_domain=None) -> float:
        self._validate_num_devices(num_devices, "allgather")
        sizes = self._allgather_sizes(tensor_bytes)
        if num_devices <= 1:
            return 0.0
        measured = self.measured_backend_for(comm_domain, num_devices)
        if measured is not None:
            return measured._predict_allgather(
                sum(sizes), num_devices, cluster_type, self._measured_comm_domain(comm_domain)
            )
        participants = self._resolve_participants(comm_domain, num_devices)
        return self._predict_for_participants("allgather", sizes, participants)

    def allgather_group_diagnostics(self, tensor_bytes, num_devices, comm_domain):
        """Describe the planner for this call independently of prediction cache history."""
        if len(tensor_bytes) < 2 or num_devices <= 1 or self.measured_backend_for(comm_domain, num_devices) is not None:
            return {}
        domain, dims, ranks = self._resolve_participants(comm_domain, num_devices)
        scenario = self._build_scenario(kind="allgather", tensor_bytes=tensor_bytes, mapped_domain=domain,
                                        parallel_dim_sizes=dims, participant_ranks=ranks)
        return self._collective_sim.Scenario.from_dict(scenario).allgather_group_diagnostics()

    def _predict_broadcast(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        raise NotImplementedError(
            "collective-sim backend does not support broadcast prediction"
        )

    def _predict_send_recv(
        self,
        data_size_bytes: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
        *,
        source_stage: Optional[int],
    ) -> float:
        if self._normalize_comm_domain(comm_domain) == "PP" and source_stage is None:
            raise ValueError("a pipeline send needs the stage it leaves from")
        measured = self.measured_backend_for(comm_domain, 2, source_stage=source_stage)
        if measured is not None:
            return measured._predict_send_recv(
                data_size_bytes, cluster_type, comm_domain, source_stage=source_stage)
        return self._predict(
            kind="p2p",
            tensor_bytes=data_size_bytes,
            comm_domain=comm_domain,
            participant_count=2,
            source_stage=source_stage,
        )

    def _predict_reduce_scatter(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        self._validate_num_devices(num_devices, "reduce_scatter")
        if num_devices <= 1:
            return 0.0
        measured = self.measured_backend_for(comm_domain, num_devices)
        if measured is not None:
            return measured._predict_reduce_scatter(
                data_size_bytes, num_devices, cluster_type, self._measured_comm_domain(comm_domain)
            )

        tensor_bytes = data_size_bytes // num_devices
        return self._predict(
            kind="reducescatter",
            tensor_bytes=tensor_bytes,
            comm_domain=comm_domain,
            participant_count=num_devices,
        )

    def _predict_all_to_all(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        self._validate_num_devices(num_devices, "all_to_all")
        if num_devices <= 1:
            return 0.0
        measured = self.measured_backend_for(comm_domain, num_devices)
        if measured is not None:
            return measured._predict_all_to_all(data_size_bytes, num_devices, cluster_type, comm_domain)
        return self._predict(
            kind="alltoall",
            tensor_bytes=data_size_bytes,
            comm_domain=comm_domain,
            participant_count=num_devices,
        )

    def predict_all_to_allv(self, matrix: Sequence[Sequence[int]], *, comm_domain: str) -> float:
        """Price a matrix of directed bytes in participant order, in milliseconds."""
        from collective_sim_core.schema import validate_all_to_allv, validate_all_to_allv_schedule

        validate_all_to_allv(matrix)
        n = len(matrix)
        if n == 1:
            return 0.0
        participants = self._resolve_participants(comm_domain, n)
        counts = Counter(rank // self._config.cluster_gpus_per_server for rank in participants[2])
        if len(counts) == 1:
            if self._single_server_backend is not None:
                return self._single_server_backend.predict_all_to_allv(matrix, comm_domain=comm_domain)
            raise ValueError("one-server all-to-allv requires a measured all-to-allv row; none is available")
        if len(set(counts.values())) != 1:
            raise ValueError(f"all-to-allv needs the same number of participants on each server, got {dict(counts)}")
        validate_all_to_allv_schedule("alltoall", self._config.alltoall_model)
        return self._predict_for_participants("alltoall", tuple(tuple(row) for row in matrix), participants)

    def supports_cross_server_dp_collectives(self, num_devices) -> bool:
        _, dims, ranks = self._resolve_participants("ATTN_DP", num_devices)
        return (len(ranks) == dims["DP"] and dims["CP"] == dims["EP"] == 1
                and not self._in_one_server(ranks)
                and self._config.allgather_model == self._config.reducescatter_model == "nccl_ring")

    def _ranked_operand(self, operation, rank_tensor_bytes, num_devices):
        from collective_sim_core.schema import normalize_rank_tensor_bytes

        self._validate_num_devices(num_devices, operation)
        if operation not in ("allgather", "reduce_scatter"):
            raise NotImplementedError(f"Unsupported ranked collective {operation!r}")
        rows = normalize_rank_tensor_bytes(rank_tensor_bytes)
        if len(rows) != num_devices:
            raise ValueError(f"rank_tensor_bytes has {len(rows)} rows for {num_devices} participants")
        return ("reducescatter" if operation == "reduce_scatter" else "allgather"), rows

    @staticmethod
    def _measured_uniform_rank_ms(measured, operation, sizes, num_devices, comm_domain, cuda_graph):
        per_rank = sum(sizes)
        size = per_rank if operation == "allgather" else per_rank * num_devices
        curve_key = (
            ("all_gatherv" if operation == "allgather" else "reduce_scatterv", "dp", num_devices, cuda_graph)
            if comm_domain == "ATTN_DP"
            else measured._curve_key(
                operation,
                CollectiveImplementation.GROUP_COORDINATOR_DIM0,
                num_devices,
                comm_domain,
                cuda_graph,
            )
        )
        if (per_rank > 0 or len(sizes) > 1) and 0 in sizes:
            raise MeasuredCCOutOfRangeError(
                curve_key, size, None,
                reason=f"zero tensor component in measured per-rank tensor bytes {sizes}",
            )
        if operation == "reduce_scatter" and len(sizes) != 1:
            raise MeasuredCCOutOfRangeError(
                curve_key, size, None,
                reason=f"multi-tensor reduce_scatter has no measured coverage for per-rank tensor bytes {sizes}",
            )
        if operation == "allgather":
            if comm_domain == "ATTN_TP" and len(sizes) != 1:
                raise MeasuredCCOutOfRangeError(
                    curve_key, size, None,
                    reason=f"multi-tensor TP allgather has no measured coverage for per-rank tensor bytes {sizes}",
                )
            if comm_domain in ("EP", "MOE_EP") and len(sizes) not in (1, 3):
                raise MeasuredCCOutOfRangeError(
                    curve_key, size, None,
                    reason=f"unsupported EP allgather tensor count ({len(sizes)}) for per-rank tensor bytes {sizes}",
                )
            if comm_domain == "ATTN_DP" and len(sizes) not in (1, 3, 4):
                raise MeasuredCCOutOfRangeError(
                    curve_key, size, None,
                    reason=f"unsupported DP allgather tensor count ({len(sizes)}) for per-rank tensor bytes {sizes}",
                )
        if comm_domain == "ATTN_DP" and per_rank:
            op = "all_gatherv" if operation == "allgather" else "reduce_scatterv"
            # Every tensor must divide into the same integral number of rows.
            widths = {key[3] for key in measured._dp_curves if key[:3] == (op, "dp", num_devices)
                      and key[4:6] == (cuda_graph, False) and per_rank % key[3] == 0
                      and all(b % (per_rank // key[3]) == 0 for b in sizes)}
            if len(widths) > 1:
                raise MeasuredCCOutOfRangeError(
                    (op, "dp", num_devices, cuda_graph), size, None,
                    reason=f"ambiguous measured DP row widths {sorted(widths)} for per-rank tensor bytes {sizes}",
                )
            if widths:
                width, = widths
                return measured._predict_dp_rows(operation, (per_rank // width,) * num_devices, width,
                                                 cuda_graph, comm_domain)
        return measured._predict(operation, size, num_devices, comm_domain, cuda_graph)

    def predict_ranked_collective(self, operation, rank_tensor_bytes, num_devices, *, cluster_type=None,
                                  comm_domain=None, cuda_graph=False) -> float:
        """Price ordered per-rank gather contributions or reduced output shards, in ms."""
        if comm_domain is not None:
            comm_domain = self._normalize_comm_domain(comm_domain)
        return self._scaled(operation, comm_domain, self._predict_ranked_collective(
            operation, rank_tensor_bytes, num_devices, comm_domain=comm_domain, cuda_graph=cuda_graph))

    def _uses_scalar_ep_reducescatter(
        self, kind: str, mapped_domain: str, rows: tuple[tuple[int, ...], ...],
    ) -> bool:
        return (
            kind == "reducescatter"
            and mapped_domain == "EP"
            and self._config.reducescatter_model != "nccl_ring"
            and len(rows[0]) == 1
            and rows[0][0] > 0
            and all(row == rows[0] for row in rows)
        )

    def _ranked_participants(
        self, comm_domain: Optional[str], num_devices: int,
    ) -> Tuple[str, Dict[str, int], Tuple[int, ...]]:
        participants = self._resolve_participants(comm_domain, num_devices)
        if participants[0] == "DP" and not self.supports_cross_server_dp_collectives(num_devices):
            raise NotImplementedError("Ranked DP requires a complete cross-server DP group and nccl_ring")
        return participants

    def _predict_ranked_collective(self, operation, rank_tensor_bytes, num_devices, *, comm_domain, cuda_graph):
        kind, rows = self._ranked_operand(operation, rank_tensor_bytes, num_devices)
        if comm_domain is not None:
            comm_domain = self._normalize_comm_domain(comm_domain)
        if num_devices == 1:
            return 0.0
        measured = self.measured_backend_for(comm_domain, num_devices)
        if measured is not None:
            if any(row != rows[0] for row in rows):
                raise NotImplementedError("Unequal measured collectives need the original ordered token rows")
            return self._measured_uniform_rank_ms(
                measured,
                operation,
                rows[0],
                num_devices,
                self._measured_comm_domain(comm_domain),
                cuda_graph,
            )
        participants = self._ranked_participants(comm_domain, num_devices)
        if self._uses_scalar_ep_reducescatter(kind, participants[0], rows):
            return self._predict_for_participants(kind, rows[0][0], participants, cuda_graph)

        from collective_sim_core.schema import validate_rank_tensor_bytes

        cfg = self._config
        validate_rank_tensor_bytes(rows, kind, cfg.allgather_model, cfg.reducescatter_model, cfg.nchannels, num_devices)
        return self._predict_for_participants(kind, rows, participants, cuda_graph)

    def ranked_collective_diagnostics(self, operation, rank_tensor_bytes, num_devices, *, cluster_type=None,
                                      comm_domain=None, cuda_graph=False):
        from collective_sim_core.ranked_ring_plan import ranked_ring_mode

        kind, rows = self._ranked_operand(operation, rank_tensor_bytes, num_devices)
        if num_devices == 1 or self.measured_backend_for(comm_domain, num_devices) is not None:
            return {}
        domain, dims, ranks = self._ranked_participants(comm_domain, num_devices)
        if self._uses_scalar_ep_reducescatter(kind, domain, rows):
            return {}
        scenario = self._collective_sim.Scenario.from_dict(self._build_scenario(
            kind=kind, tensor_bytes=rows, mapped_domain=domain, participant_ranks=ranks, parallel_dim_sizes=dims))
        mode = ranked_ring_mode(kind, rows)
        plan = scenario.allgather_group_diagnostics()
        if not plan and mode != "all_zero":
            tuned = scenario.ring_tuning_record is not None and not self._in_one_server(ranks)
            plan = dict(protocol_source="tuning_record" if tuned else "unframed",
                        overridden_hardware_fields=list(scenario.overridden_hardware_fields))
        return dict(mode=mode, cuda_graph=bool(cuda_graph), participant_ranks=ranks,
                    concurrent_groups=dims["TP"] if domain == "DP" else 1, **plan)

    def predict_dp_rows(self, operation, rows, row_bytes, cuda_graph, comm_domain):
        if comm_domain is not None:
            comm_domain = self._normalize_comm_domain(comm_domain)
        return super().predict_dp_rows(operation, rows, row_bytes, cuda_graph, comm_domain)

    def _predict_dp_rows(self, operation, rows, row_bytes, cuda_graph, comm_domain):
        normalized_domain = self._normalize_comm_domain(comm_domain)
        if normalized_domain != "ATTN_DP":
            raise ValueError(f"predict_dp_rows requires DP/ATTN_DP domain, got {comm_domain!r}")
        if (
            not isinstance(rows, Sequence)
            or isinstance(rows, (str, bytes))
            or not rows
            or any(type(count) is not int or count < 0 for count in rows)
        ):
            raise ValueError(
                f"rows must be a nonempty sequence of non-negative exact integers, got {rows!r}"
            )
        if type(row_bytes) is not int or row_bytes <= 0:
            raise ValueError(f"row_bytes must be a positive exact integer, got {row_bytes!r}")
        rows = tuple(rows)
        measured = self.measured_backend_for(normalized_domain, len(rows))
        if measured is not None:
            return measured._predict_dp_rows(operation, rows, row_bytes, cuda_graph, normalized_domain)
        if operation != "reduce_scatter":
            raise NotImplementedError(f"DP {operation} requires ordered per-tensor bytes for each rank")
        return self._predict_ranked_collective(operation, tuple((r * row_bytes,) for r in rows), len(rows),
                                               comm_domain=normalized_domain, cuda_graph=cuda_graph)


CCBackendFactory.register(CCBackendType.COLLECTIVE_SIM, CollectiveSimCCBackend)

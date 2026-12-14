from typing import Optional, TYPE_CHECKING

from frontier.execution_time_predictor.measurement_input_paths import substitute_input_path
from frontier.kv_cache_transfer.base_kv_cache_transfer_predictor import BaseKVCacheTransferPredictor
from frontier.kv_cache_transfer.nixl_read_cost import NixlReadCost
from frontier.types import ClusterType

if TYPE_CHECKING:
    from frontier.config import ReplicaConfig
    from frontier.config.kv_cache_transfer_config import MeasuredKVCacheTransferConfig
    from frontier.config.vllm_versions import VllmSimulatorSpec
    from frontier.entities import Batch, Request


class MeasuredKVCacheTransferPredictor(BaseKVCacheTransferPredictor):
    """Measured NIXL READ-to-GPU-ready time for the attention family's prompt pages.

    The attention family sizes the pages; the measured table gives the time of
    the READ for the request's prompt length, cache layout, devices and source
    and target topologies. The table path resolves from the PREFILL replica, and
    the table loads on the first transfer.
    """

    def __init__(
        self,
        config: "MeasuredKVCacheTransferConfig",
        *,
        vllm_spec: Optional["VllmSimulatorSpec"] = None,
        admission_policy=None,
        admission_snapshot=None,
    ) -> None:
        super().__init__(
            config,
            vllm_spec=vllm_spec,
            admission_policy=admission_policy,
            admission_snapshot=admission_snapshot,
        )
        self._config: "MeasuredKVCacheTransferConfig" = config
        self._tables: dict[str, NixlReadCost] = {}

    def _get_table(self, source_replica_config: "ReplicaConfig") -> NixlReadCost:
        vllm_spec = (
            getattr(self, "_vllm_spec", None)
            or getattr(self._config, "_vllm_spec", None)
            or getattr(source_replica_config, "_vllm_spec", None)
        )
        path = substitute_input_path(
            self._config.nixl_read_profile,
            device=source_replica_config.device,
            model=source_replica_config.model_config.get_name(),
            network_device=source_replica_config.network_device,
            vllm_spec=vllm_spec,
        )
        if path not in self._tables:
            kwargs = {}
            policy = getattr(self, "_admission_policy", None) or getattr(
                self._config, "_admission_policy", None
            )
            snapshot = getattr(self, "_admission_snapshot", None) or getattr(
                self._config, "_admission_snapshot", None
            )
            if policy is not None:
                kwargs["admission_policy"] = policy
            if snapshot is not None:
                kwargs["admission_snapshot"] = snapshot
            self._tables[path] = NixlReadCost.from_file(path, **kwargs)
        return self._tables[path]

    def get_measured_nixl_coverage(
        self, *, request, source_replica_config, target_replica_config, cache_capacity,
    ):
        coverage = self._get_table(source_replica_config).get_coverage(
            request=request,
            source_replica_config=source_replica_config,
            target_replica_config=target_replica_config,
            cache_capacity=cache_capacity,
        )
        if (
            request.prefill_compute_target < request.num_prefill_tokens
            and coverage.num_computed_tokens != request.prefill_compute_target
        ):
            raise ValueError("Measured NIXL prefix does not match the P compute target")
        return coverage

    def get_measured_nixl_transfer_info_for_request(
        self, *, request, replica_config, cache_capacity,
        source_prompt_common_blocks, target_reserved_common_blocks, coverage,
    ):
        payload = self._get_nixl_transfer_payload(
            request=request, replica_config=replica_config,
            cache_capacity=cache_capacity,
            source_prompt_common_blocks=source_prompt_common_blocks,
            target_reserved_common_blocks=target_reserved_common_blocks,
            prompt_tokens=coverage.num_computed_tokens,
        )
        return payload, self._get_table(replica_config).get_time_ms(
            coverage=coverage, payload=payload,
        )

    def get_transfer_time(
        self,
        source_cluster_type: ClusterType,
        target_cluster_type: ClusterType,
        batch: "Batch",
        kv_cache_size_bytes: int,
    ) -> float:
        raise NotImplementedError("The measured KV cache transfer prices NIXL READs per request")

    def get_kv_cache_size(self, batch: "Batch", replica_config: "ReplicaConfig") -> int:
        raise NotImplementedError("The measured KV cache transfer sizes NIXL pages per request")

    def get_kv_cache_size_for_request(
        self, request: "Request", replica_config: "ReplicaConfig"
    ) -> int:
        raise NotImplementedError("The measured KV cache transfer sizes NIXL pages after the D reservation")

    def supports_latency_hiding(self) -> bool:
        return self._config.enable_latency_hiding

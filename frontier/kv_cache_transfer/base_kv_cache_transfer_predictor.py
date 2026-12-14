from abc import ABC, abstractmethod
from typing import Optional, TYPE_CHECKING

from frontier.attention.memory import get_attention_kv_transfer_payload
from frontier.provenance.admission import AdmissionPolicy, RunAdmissionSnapshot
from frontier.types import ClusterType

if TYPE_CHECKING:
    from frontier.config import ReplicaConfig
    from frontier.config.kv_cache_transfer_config import BaseKVCacheTransferConfig
    from frontier.config.vllm_versions import VllmSimulatorSpec
    from frontier.entities import Batch, Request


class BaseKVCacheTransferPredictor(ABC):
    """Abstract base class for KV cache transfer predictors."""

    def __init__(
        self,
        config: "BaseKVCacheTransferConfig",
        *,
        vllm_spec: Optional["VllmSimulatorSpec"] = None,
        admission_policy: Optional[AdmissionPolicy] = None,
        admission_snapshot: Optional[RunAdmissionSnapshot] = None,
    ) -> None:
        self._config = config
        self._vllm_spec = (
            vllm_spec if vllm_spec is not None else getattr(config, "_vllm_spec", None)
        )
        self._admission_snapshot = (
            admission_snapshot
            if admission_snapshot is not None
            else getattr(config, "_admission_snapshot", None)
        )
        self._admission_policy = (
            admission_policy
            if admission_policy is not None
            else getattr(config, "_admission_policy", None)
        )

    @abstractmethod
    def get_transfer_time(
        self,
        source_cluster_type: ClusterType,
        target_cluster_type: ClusterType,
        batch: "Batch",
        kv_cache_size_bytes: int,
    ) -> float:
        pass

    @abstractmethod
    def get_kv_cache_size(self, batch: "Batch", replica_config: "ReplicaConfig") -> int:
        pass

    @abstractmethod
    def get_kv_cache_size_for_request(
        self, request: "Request", replica_config: "ReplicaConfig"
    ) -> int:
        pass

    @abstractmethod
    def supports_latency_hiding(self) -> bool:
        pass

    def get_transfer_info(
        self,
        source_cluster_type: ClusterType,
        target_cluster_type: ClusterType,
        batch: "Batch",
        replica_config: "ReplicaConfig",
    ) -> tuple[int, float]:
        kv_cache_size = self.get_kv_cache_size(batch, replica_config)
        transfer_time = self.get_transfer_time(
            source_cluster_type, target_cluster_type, batch, kv_cache_size
        )
        return kv_cache_size, transfer_time

    def get_transfer_info_for_request(
        self,
        source_cluster_type: ClusterType,
        target_cluster_type: ClusterType,
        request: "Request",
        replica_config: "ReplicaConfig",
    ) -> tuple[int, float]:
        kv_cache_size = self.get_kv_cache_size_for_request(request, replica_config)
        transfer_time = self.get_transfer_time(
            source_cluster_type, target_cluster_type, None, kv_cache_size
        )
        return kv_cache_size, transfer_time

    def _get_nixl_transfer_payload(
        self, *, request, replica_config, cache_capacity,
        source_prompt_common_blocks, target_reserved_common_blocks, prompt_tokens,
    ):
        if self._config.kv_connector != "nixl":
            raise ValueError("Structural NIXL sizing requires kv_connector='nixl'")
        if (
            type(source_prompt_common_blocks) is not int
            or source_prompt_common_blocks <= 0
        ):
            raise ValueError("source_prompt_common_blocks must be a positive int")
        if (
            type(target_reserved_common_blocks) is not int
            or target_reserved_common_blocks < source_prompt_common_blocks
        ):
            raise ValueError(
                "D reservation does not cover every source-backed prompt common block"
            )
        payload = get_attention_kv_transfer_payload(
            replica_config.model_config,
            cache_capacity,
            prompt_tokens=prompt_tokens,
            tensor_parallel_size=int(replica_config.attn_tensor_parallel_size),
            target_reserved_blocks=target_reserved_common_blocks,
        )
        if any(
            component.page_count > source_prompt_common_blocks
            for component in payload.components
        ):
            raise ValueError("NIXL payload exceeds the source-backed prompt pages")
        return payload

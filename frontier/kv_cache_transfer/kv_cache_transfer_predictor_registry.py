from typing import Optional, TYPE_CHECKING

from frontier.kv_cache_transfer.analytical_kv_cache_transfer_predictor import (
    AnalyticalKVCacheTransferPredictor,
)
from frontier.kv_cache_transfer.base_kv_cache_transfer_predictor import (
    BaseKVCacheTransferPredictor,
)
from frontier.kv_cache_transfer.measured_kv_cache_transfer_predictor import (
    MeasuredKVCacheTransferPredictor,
)
from frontier.types import KVCacheTransferType
from frontier.utils.base_registry import BaseRegistry

if TYPE_CHECKING:
    from frontier.config.kv_cache_transfer_config import BaseKVCacheTransferConfig
    from frontier.config.vllm_versions import VllmSimulatorSpec


class KVCacheTransferPredictorRegistry(BaseRegistry):
    """Registry for KV cache transfer predictors."""

    @classmethod
    def get_key_from_str(cls, key_str: str) -> KVCacheTransferType:
        return KVCacheTransferType.from_str(key_str)

    @classmethod
    def get(
        cls,
        predictor_type: KVCacheTransferType,
        config: "BaseKVCacheTransferConfig",
        *,
        vllm_spec: Optional["VllmSimulatorSpec"] = None,
    ) -> BaseKVCacheTransferPredictor:
        if predictor_type not in cls._registry:
            raise ValueError(
                f"KV cache transfer predictor type {predictor_type} is not registered"
            )
        if vllm_spec is not None:
            return cls._registry[predictor_type](config, vllm_spec=vllm_spec)
        return cls._registry[predictor_type](config)


KVCacheTransferPredictorRegistry.register(
    KVCacheTransferType.ANALYTICAL, AnalyticalKVCacheTransferPredictor
)
KVCacheTransferPredictorRegistry.register(
    KVCacheTransferType.MEASURED, MeasuredKVCacheTransferPredictor
)

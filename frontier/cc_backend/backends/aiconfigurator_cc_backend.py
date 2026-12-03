"""Aiconfigurator CC backend implementation."""

from __future__ import annotations

import math
from typing import Optional

from frontier.cc_backend.base_cc_backend import BaseCCBackend
from frontier.cc_backend.cc_backend_config import AiconfiguratorCCBackendConfig
from frontier.cc_backend.cc_backend_factory import CCBackendFactory
from frontier.config.config import AICONFIGURATOR_BACKEND_RELEASE_ERROR
from frontier.config.quantization_manager import get_quantization_manager
from frontier.logger import init_logger
from frontier.types import CCBackendType, ClusterType

logger = init_logger(__name__)


class AiconfiguratorCCBackend(BaseCCBackend):
    """CC backend backed by local aiconfigurator perf databases."""

    _ALLREDUCE_DOMAINS = frozenset(
        {"TP", "ATTN_TP", "MOE_TP", "DP", "ATTN_DP", "EP", "MOE_EP"}
    )
    _ALLGATHER_DOMAINS = frozenset(
        {"TP", "ATTN_TP", "MOE_TP", "DP", "ATTN_DP", "EP", "MOE_EP"}
    )
    _COLLECTIVE_DOMAINS = frozenset({"DP", "ATTN_DP", "EP", "MOE_EP"})
    _SEND_RECV_DOMAINS = frozenset({"PP"})
    _PRECISION_ALIASES = {
        "fp16": "half",
        "bf16": "half",
        "float16": "half",
        "half": "half",
        "int8": "int8",
        "fp8": "fp8",
    }
    _DATABASE_MODE_NAMES = {
        "silicon": "SILICON",
        "hybrid": "HYBRID",
        "empirical": "EMPIRICAL",
        "sol": "SOL",
        "sol_full": "SOL_FULL",
    }

    def __init__(
        self,
        config: AiconfiguratorCCBackendConfig,
        cluster_type: ClusterType,
        device_type: str,
        network_device: str,
        num_devices: int,
        *,
        vllm_spec=None,
        admission_policy=None,
        admission_snapshot=None,
    ) -> None:
        raise ValueError(AICONFIGURATOR_BACKEND_RELEASE_ERROR)

    def _parse_comm_quant_mode(self, raw_value: str):
        normalized = str(raw_value).strip().lower()
        if normalized not in self._PRECISION_ALIASES:
            raise ValueError(
                f"Unsupported aiconfigurator communication dtype {raw_value!r} in raw data"
            )
        alias = self._PRECISION_ALIASES[normalized]
        return getattr(self._common_module.CommQuantMode, alias)

    def _normalize_comm_domain(
        self,
        comm_domain: Optional[str],
        *,
        allowed_domains,
        operation: str,
    ) -> str:
        if not comm_domain:
            raise ValueError(
                f"aiconfigurator backend requires explicit comm_domain for {operation}"
            )
        normalized = str(comm_domain).strip().upper()
        if normalized not in allowed_domains:
            raise ValueError(
                f"Unsupported comm_domain={comm_domain!r} for {operation}. "
                f"Supported domains: {sorted(allowed_domains)}"
            )
        return normalized

    def _get_quant_mode(self, operation_name: str, cluster_type: Optional[ClusterType]):
        precision = get_quantization_manager().get_precision(operation_name, cluster_type)
        normalized = self._PRECISION_ALIASES.get(precision.value)
        if normalized is None:
            raise ValueError(
                f"Unsupported communication precision {precision.value!r} for "
                f"operation={operation_name!r} in aiconfigurator backend"
            )
        return getattr(self._common_module.CommQuantMode, normalized)

    def _get_bytes_per_element(
        self, operation_name: str, cluster_type: Optional[ClusterType]
    ) -> float:
        return get_quantization_manager().get_bytes_per_element(
            operation_name, cluster_type
        )

    def _bytes_to_elements(
        self,
        data_size_bytes: int,
        *,
        operation_name: str,
        cluster_type: Optional[ClusterType],
    ) -> int:
        bytes_per_element = self._get_bytes_per_element(operation_name, cluster_type)
        if bytes_per_element <= 0:
            raise ValueError(
                f"Invalid bytes_per_element={bytes_per_element} for operation {operation_name}"
            )
        return int(math.ceil(data_size_bytes / bytes_per_element))

    def _query_custom_allreduce(
        self,
        *,
        quant_mode,
        tp_size: int,
        message_elements: int,
    ) -> float:
        if tp_size <= 1:
            return 0.0

        tp_tables = self._custom_allreduce_table.get(quant_mode)
        if not tp_tables:
            raise ValueError(
                f"No custom allreduce data for quant_mode={quant_mode.name!r}"
            )

        max_tp = max(tp_tables.keys())
        base_tp = min(tp_size, max_tp)
        size_table = tp_tables[base_tp]
        size_keys = sorted(size_table.keys())
        if len(size_keys) < 2:
            raise ValueError(
                f"Custom allreduce table for tp_size={base_tp} is too small for interpolation"
            )
        size_left, size_right = self._database._nearest_1d_point_helper(
            message_elements,
            size_keys,
            inner_only=False,
        )
        latency = float(
            self._database._interp_1d(
                [size_left, size_right],
                [size_table[size_left], size_table[size_right]],
                message_elements,
            )
        )
        if tp_size > max_tp:
            if tp_size > self._database.system_spec["node"]["num_gpus_per_node"]:
                scale_factor = (
                    (tp_size - 1)
                    / tp_size
                    * max_tp
                    / (max_tp - 1)
                    * self._database.system_spec["node"]["intra_node_bw"]
                    / self._database.system_spec["node"]["inter_node_bw"]
                )
            else:
                scale_factor = (tp_size - 1) / tp_size * max_tp / (max_tp - 1)
            latency *= scale_factor
        return latency

    def _predict_allreduce(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
        *,
        cuda_graph: bool,
    ) -> float:
        self._validate_data_size(data_size_bytes)
        self._validate_num_devices(num_devices, "allreduce")
        normalized_domain = self._normalize_comm_domain(
            comm_domain,
            allowed_domains=self._ALLREDUCE_DOMAINS,
            operation="allreduce",
        )
        if num_devices <= 1:
            return 0.0

        quant_mode = self._get_quant_mode("allreduce", cluster_type)
        message_elements = self._bytes_to_elements(
            data_size_bytes,
            operation_name="allreduce",
            cluster_type=cluster_type,
        )
        if normalized_domain in {"TP", "ATTN_TP", "MOE_TP"}:
            if self._config.tp_allreduce_impl == "custom_allreduce":
                return self._query_custom_allreduce(
                    quant_mode=quant_mode,
                    tp_size=num_devices,
                    message_elements=message_elements,
                )
            if self._config.tp_allreduce_impl != "nccl_all_reduce":
                raise ValueError(
                    f"Unsupported tp_allreduce_impl={self._config.tp_allreduce_impl!r}"
                )

        result = self._database.query_nccl(
            quant_mode,
            num_devices,
            "all_reduce",
            message_elements,
            database_mode=self._database_mode,
        )
        return float(result)

    def _predict_allgather(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        self._validate_data_size(data_size_bytes)
        self._validate_num_devices(num_devices, "allgather")
        self._normalize_comm_domain(
            comm_domain,
            allowed_domains=self._ALLGATHER_DOMAINS,
            operation="allgather",
        )
        if num_devices <= 1:
            return 0.0

        quant_mode = self._get_quant_mode("allgather", cluster_type)
        message_elements = self._bytes_to_elements(
            data_size_bytes,
            operation_name="allgather",
            cluster_type=cluster_type,
        )
        result = self._database.query_nccl(
            quant_mode,
            num_devices,
            "all_gather",
            message_elements,
            database_mode=self._database_mode,
        )
        return float(result)

    def _predict_broadcast(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        raise NotImplementedError(
            "aiconfigurator backend does not support broadcast prediction"
        )

    def _predict_send_recv(
        self,
        data_size_bytes: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
        *,
        source_stage: Optional[int],
    ) -> float:
        self._validate_data_size(data_size_bytes)
        self._normalize_comm_domain(
            comm_domain,
            allowed_domains=self._SEND_RECV_DOMAINS,
            operation="send_recv",
        )
        result = self._database.query_p2p(
            data_size_bytes,
            database_mode=self._database_mode,
        )
        return float(result)

    def _predict_reduce_scatter(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        self._validate_data_size(data_size_bytes)
        self._validate_num_devices(num_devices, "reduce_scatter")
        self._normalize_comm_domain(
            comm_domain,
            allowed_domains=self._COLLECTIVE_DOMAINS,
            operation="reduce_scatter",
        )
        if num_devices <= 1:
            return 0.0

        quant_mode = self._get_quant_mode("reduce_scatter", cluster_type)
        message_elements = self._bytes_to_elements(
            data_size_bytes,
            operation_name="reduce_scatter",
            cluster_type=cluster_type,
        )
        result = self._database.query_nccl(
            quant_mode,
            num_devices,
            "reduce_scatter",
            message_elements,
            database_mode=self._database_mode,
        )
        return float(result)

    def _predict_all_to_all(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        self._validate_data_size(data_size_bytes)
        self._validate_num_devices(num_devices, "all_to_all")
        self._normalize_comm_domain(
            comm_domain,
            allowed_domains=self._COLLECTIVE_DOMAINS,
            operation="all_to_all",
        )
        if num_devices <= 1:
            return 0.0

        quant_mode = self._get_quant_mode("all_to_all", cluster_type)
        message_elements = self._bytes_to_elements(
            data_size_bytes,
            operation_name="all_to_all",
            cluster_type=cluster_type,
        )
        result = self._database.query_nccl(
            quant_mode,
            num_devices,
            "alltoall",
            message_elements,
            database_mode=self._database_mode,
        )
        return float(result)


CCBackendFactory.register(CCBackendType.AICONFIGURATOR, AiconfiguratorCCBackend)

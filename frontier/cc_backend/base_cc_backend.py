"""
Abstract base class for Collective Communication backends.

This module defines the interface that all CC backend implementations must follow.
"""

from abc import ABC, abstractmethod
import math
from typing import Optional, TYPE_CHECKING

from frontier.cc_backend.cc_backend_config import COLLECTIVE_OPERATIONS
from frontier.config import global_vars
from frontier.logger import init_logger
from frontier.provenance.admission import AdmissionPolicy, RunAdmissionSnapshot
from frontier.types import ClusterType

if TYPE_CHECKING:
    from frontier.cc_backend.cc_backend_config import BaseCCBackendConfig
    from frontier.config.vllm_versions import VllmSimulatorSpec

logger = init_logger(__name__)


class BaseCCBackend(ABC):
    """
    Abstract base class for collective communication backends.

    All communication prediction backends must inherit from this class
    and implement the abstract ``_predict_*`` method of each collective
    operation. The public ``predict_*`` methods multiply that time by the
    factor declared for this backend's cluster role, the call's communication
    domain and the operation, so every caller sees one scaled time per
    collective.

    Attributes:
        _config: Backend configuration
        _cluster_type: Type of cluster this backend serves
        _device_type: Device type (e.g., "a100", "h100")
        _network_device: Network device identifier (e.g., "a100_pairwise_nvlink")
        _num_devices: Number of devices in the cluster
    """

    # Supported collective operations for dispatch
    SUPPORTED_OPERATIONS = frozenset(COLLECTIVE_OPERATIONS)

    def __init__(
        self,
        config: "BaseCCBackendConfig",
        cluster_type: ClusterType,
        device_type: str,
        network_device: str,
        num_devices: int,
        *,
        vllm_spec: Optional["VllmSimulatorSpec"] = None,
        admission_policy: Optional[AdmissionPolicy] = None,
        admission_snapshot: Optional[RunAdmissionSnapshot] = None,
    ) -> None:
        """
        Initialize the CC backend.

        Args:
            config: Backend configuration
            cluster_type: Type of cluster (MONOLITHIC, PREFILL, DECODE, etc.)
            device_type: Device type (e.g., "a100", "h100")
            network_device: Network device identifier (e.g., "a100_pairwise_nvlink")
            num_devices: Number of devices in the cluster
            vllm_spec: Optional resolved VllmSimulatorSpec for version-scoped resolution

        Raises:
            ValueError: If num_devices < 1
        """
        if num_devices < 1:
            raise ValueError(f"num_devices must be >= 1, got {num_devices}")

        self._config = config
        self._cluster_type = cluster_type
        self._device_type = device_type
        self._network_device = network_device
        self._num_devices = num_devices
        self._vllm_spec = (
            vllm_spec if vllm_spec is not None else getattr(config, "_vllm_spec", None)
        )
        self._admission_snapshot = (
            admission_snapshot
            if admission_snapshot is not None
            else getattr(config, "_admission_snapshot", None)
        )
        explicit_policy = (
            admission_policy
            if admission_policy is not None
            else getattr(config, "_admission_policy", None)
        )
        self._has_explicit_admission_policy = explicit_policy is not None
        self._uniformity_report = getattr(config, "_uniformity_report", None)
        self._uniformity_digest = getattr(config, "_uniformity_digest", None)
        self._admission_policy = (
            explicit_policy
            if explicit_policy is not None
            else (
                self._admission_snapshot.policy
                if self._admission_snapshot is not None
                else AdmissionPolicy.strict(
                    expected_vllm_version=(
                        self._vllm_spec.label if self._vllm_spec is not None else None
                    )
                )
            )
        )

        logger.info(
            f"Initialized {self.__class__.__name__} for cluster_type={cluster_type}, "
            f"device_type={device_type}, network_device={network_device}, "
            f"num_devices={num_devices}"
        )

    @property
    def config(self) -> "BaseCCBackendConfig":
        """Get the backend configuration."""
        return self._config

    @property
    def cluster_type(self) -> ClusterType:
        """Get the cluster type."""
        return self._cluster_type

    @property
    def device_type(self) -> str:
        """Get the device type."""
        return self._device_type

    @property
    def network_device(self) -> str:
        """Get the network device identifier."""
        return self._network_device

    @property
    def num_devices(self) -> int:
        """Get the number of devices."""
        return self._num_devices

    def _resolve_path(
        self,
        path_template: str,
        *,
        vllm_version: Optional[str] = None,
    ) -> str:
        """
        Resolve path template with actual values.

        Args:
            path_template: Path template with placeholders like {profiling_data_dir}
                          and {NETWORK_DEVICE}; profiling_data_dir may contain
                          {VLLM_VERSION}
            vllm_version: Optional explicit vLLM version label overriding injected spec

        Returns:
            Resolved path string
        """
        resolved_version = vllm_version
        if resolved_version is None:
            spec = getattr(self, "_vllm_spec", None)
            if spec is None:
                spec = getattr(self._config, "_vllm_spec", None)
            resolved_version = (
                spec.label if spec is not None else global_vars.get_vllm_version()
            )
        return path_template.format(
            profiling_data_dir=self._config.profiling_data_dir.replace(
                "{VLLM_VERSION}", resolved_version
            ),
            NETWORK_DEVICE=self._network_device,
        )

    def _scaled(self, operation: str, comm_domain: Optional[str], time_ms: float) -> float:
        spec = getattr(self, "_vllm_spec", None)
        if spec is None:
            spec = getattr(self._config, "_vllm_spec", None)
        return time_ms * self._config.collective_scaling_factor(
            self._cluster_type,
            comm_domain,
            operation,
            vllm_spec=spec,
        )

    def measured_backend_for(self, comm_domain, num_devices) -> Optional["BaseCCBackend"]:
        """The measured backend that prices this group, or None when no measured table does."""
        return None

    def predict_dp_rows(self, operation, rows, row_bytes, cuda_graph, comm_domain):
        """Price a DP-group gather or scatter from each rank's row count."""
        return self._scaled(operation, comm_domain, self._predict_dp_rows(
            operation, rows, row_bytes, cuda_graph, comm_domain))

    def _predict_dp_rows(self, operation, rows, row_bytes, cuda_graph, comm_domain):
        raise NotImplementedError(
            f"{type(self).__name__} does not support per-rank DP row pricing"
        )

    def predict_comm_cost(self, comm_op: str, **kwargs) -> float:
        """
        Unified interface for predicting communication cost.

        This method dispatches to the appropriate specific operation method
        based on the comm_op parameter.

        Args:
            comm_op: Operation type ("allreduce", "allgather", "broadcast",
                     "send_recv", "reduce_scatter", "all_to_all")
            **kwargs: Operation-specific parameters:
                - data_size_bytes (int): Size of data in bytes (required for all ops)
                - num_devices (int): Number of participating devices (required for collective ops)
                - cluster_type (ClusterType, optional): Context-aware cluster type
                - comm_domain (str, optional): Communication domain label (TP/DP/EP/PP)
                - cuda_graph (bool): Whether an all-reduce runs inside a captured
                  CUDA graph (required for "allreduce")
                - source_stage (int): Pipeline stage a send leaves for the next
                  stage (required for a "send_recv" on the PP domain)

        Notes:
            Callers are responsible for providing data_size_bytes that already
            accounts for any precision or quantization adjustments.

        Returns:
            Predicted execution time in milliseconds, scaled by the
            factor declared for this role, domain and operation

        Raises:
            NotImplementedError: If operation is not supported
            ValueError: If required parameters are missing or invalid
        """
        dispatch_map = {
            "allreduce": self.predict_allreduce,
            "allgather": self.predict_allgather,
            "broadcast": self.predict_broadcast,
            "send_recv": self.predict_send_recv,
            "reduce_scatter": self.predict_reduce_scatter,
            "all_to_all": self.predict_all_to_all,
        }

        if comm_op not in dispatch_map:
            raise NotImplementedError(
                f"Unsupported communication operation: {comm_op}. "
                f"Supported operations: {list(dispatch_map.keys())}"
            )

        logger.debug(f"Dispatching {comm_op} with kwargs: {kwargs}")
        return dispatch_map[comm_op](**kwargs)

    def _validate_data_size(self, data_size_bytes: int) -> None:
        """
        Validate data_size_bytes parameter.

        Args:
            data_size_bytes: Size of data in bytes

        Raises:
            ValueError: If data_size_bytes is negative
        """
        if data_size_bytes < 0:
            raise ValueError(
                f"data_size_bytes must be non-negative, got {data_size_bytes}"
            )

    def _validate_num_devices(self, num_devices: int, operation: str) -> None:
        """
        Validate num_devices parameter for collective operations.

        Args:
            num_devices: Number of participating devices
            operation: Name of the operation (for error message)

        Raises:
            ValueError: If num_devices < 1
        """
        if num_devices < 1:
            raise ValueError(
                f"num_devices must be >= 1 for {operation}, got {num_devices}"
            )

    def predict_allreduce(
        self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None, *, cuda_graph,
    ) -> float:
        return self._scaled("allreduce", comm_domain, self._predict_allreduce(
            data_size_bytes, num_devices, cluster_type, comm_domain, cuda_graph=cuda_graph))

    def predict_allgather(
        self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None,
    ) -> float:
        return self._scaled("allgather", comm_domain, self._predict_allgather(
            data_size_bytes, num_devices, cluster_type, comm_domain))

    @staticmethod
    def _allgather_sizes(tensor_bytes) -> tuple[int, ...]:
        if not isinstance(tensor_bytes, (list, tuple)) or not tensor_bytes or any(
            type(size) is not int or size <= 0 for size in tensor_bytes
        ):
            raise ValueError("tensor_bytes must be a nonempty list or tuple of positive exact integers")
        return tuple(tensor_bytes)

    def predict_allgather_group(self, tensor_bytes, num_devices, cluster_type=None, comm_domain=None) -> float:
        """Price a group of ordered all-gathers; each size is one rank's contribution."""
        return self._scaled("allgather", comm_domain, self._predict_allgather_group(
            tensor_bytes, num_devices, cluster_type, comm_domain))

    def _predict_allgather_group(self, tensor_bytes, num_devices, cluster_type=None, comm_domain=None) -> float:
        return self._predict_allgather(sum(self._allgather_sizes(tensor_bytes)), num_devices, cluster_type, comm_domain)

    def predict_broadcast(
        self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None,
    ) -> float:
        return self._scaled("broadcast", comm_domain, self._predict_broadcast(
            data_size_bytes, num_devices, cluster_type, comm_domain))

    def predict_send_recv(
        self, data_size_bytes, cluster_type=None, comm_domain=None, *, source_stage=None,
    ) -> float:
        return self._scaled("send_recv", comm_domain, self._predict_send_recv(
            data_size_bytes, cluster_type, comm_domain, source_stage=source_stage))

    def predict_reduce_scatter(
        self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None,
    ) -> float:
        return self._scaled("reduce_scatter", comm_domain, self._predict_reduce_scatter(
            data_size_bytes, num_devices, cluster_type, comm_domain))

    def predict_all_to_all(
        self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None,
    ) -> float:
        return self._scaled("all_to_all", comm_domain, self._predict_all_to_all(
            data_size_bytes, num_devices, cluster_type, comm_domain))

    @abstractmethod
    def _predict_allreduce(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
        *,
        cuda_graph: bool,
    ) -> float:
        """
        Predict all-reduce communication time.

        All-reduce combines values from all processes and distributes the result
        back to all processes.

        Args:
            data_size_bytes: Size of data in bytes
            num_devices: Number of participating devices
            cluster_type: Optional cluster type for context-aware prediction
            comm_domain: Optional communication domain label
            cuda_graph: Whether the call runs inside a captured CUDA graph.
                Backends without graph-specific data ignore it.

        Returns:
            Predicted execution time in milliseconds

        Raises:
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def _predict_allgather(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        """
        Predict all-gather communication time.

        All-gather gathers data from all processes and distributes the combined
        data to all processes.

        Args:
            data_size_bytes: Size of data per device in bytes
            num_devices: Number of participating devices
            cluster_type: Optional cluster type for context-aware prediction

        Returns:
            Predicted execution time in milliseconds

        Raises:
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def _predict_broadcast(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        """
        Predict broadcast communication time.

        Broadcast sends data from one process to all other processes.

        Args:
            data_size_bytes: Size of data in bytes
            num_devices: Number of participating devices
            cluster_type: Optional cluster type for context-aware prediction

        Returns:
            Predicted execution time in milliseconds

        Raises:
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def _predict_send_recv(
        self,
        data_size_bytes: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
        *,
        source_stage: Optional[int],
    ) -> float:
        """
        Predict point-to-point send/recv communication time.

        Send/recv is a point-to-point communication between two processes.

        Args:
            data_size_bytes: Size of data in bytes
            cluster_type: Optional cluster type for context-aware prediction
            source_stage: Pipeline stage the send leaves for the next stage, or
                None for a send outside the PP domain; backends without rank
                placement do not use it

        Returns:
            Predicted execution time in milliseconds

        Raises:
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def _predict_reduce_scatter(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        """
        Predict reduce-scatter communication time.

        Reduce-scatter reduces data from all processes and scatters the result
        across all processes.

        Args:
            data_size_bytes: Size of data in bytes
            num_devices: Number of participating devices
            cluster_type: Optional cluster type for context-aware prediction

        Returns:
            Predicted execution time in milliseconds

        Raises:
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def _predict_all_to_all(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        comm_domain: Optional[str] = None,
    ) -> float:
        """
        Predict all-to-all communication time.

        All-to-all exchanges data between all pairs of processes.

        Args:
            data_size_bytes: Total size of data in bytes
            num_devices: Number of participating devices
            cluster_type: Optional cluster type for context-aware prediction

        Returns:
            Predicted execution time in milliseconds

        Raises:
            ValueError: If parameters are invalid
        """
        pass

    # ========================================================================
    # High-Level Communication APIs (Concrete Methods)
    # ========================================================================
    # These methods provide high-level abstractions for common communication
    # patterns, encapsulating data size calculation and delegating to the
    # appropriate low-level prediction methods.

    def predict_expert_parallel_communication(
        self,
        num_tokens: int,
        embedding_dim: int,
        router_topk: int,
        num_devices: int,
        cluster_type: Optional[ClusterType] = None,
        precision: Optional[str] = None,
    ) -> float:
        """
        Predict expert parallel communication time for MoE token dispatch/return.

        This high-level API encapsulates the data size calculation for MoE
        expert parallel communication (All-to-All operation) and delegates
        to the underlying predict_all_to_all() method.

        In MoE models, expert parallel communication involves:
        1. Dispatch: Sending tokens to their assigned experts across devices
        2. Combine: Gathering results back from experts

        Data size calculation:
            data_size_bytes = embedding_dim * bytes_per_element * num_tokens * router_topk

        Args:
            num_tokens: Number of tokens in the batch
            embedding_dim: Model embedding dimension (hidden size)
            router_topk: Number of experts each token is routed to
            num_devices: Number of devices participating in expert parallelism
            cluster_type: Optional cluster type for context-aware prediction
            precision: Optional precision label for data size calculation (default: FP16)

        Returns:
            Predicted execution time in milliseconds

        Raises:
            ValueError: If parameters are invalid (negative values)

        Example:
            >>> cc_backend.predict_expert_parallel_communication(
            ...     num_tokens=1024,
            ...     embedding_dim=4096,
            ...     router_topk=2,
            ...     num_devices=8,
            ...     cluster_type=ClusterType.DECODE_FFN
            ... )
            0.125  # milliseconds
        """
        # Validate parameters
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if router_topk <= 0:
            raise ValueError(f"router_topk must be positive, got {router_topk}")
        if num_devices < 1:
            raise ValueError(f"num_devices must be >= 1, got {num_devices}")

        # Calculate data size for all-to-all communication
        # Formula: embedding_dim * bytes_per_element * num_tokens * router_topk
        bytes_per_element = 2
        if precision is not None:
            from frontier.config.precision_type import PrecisionType

            bytes_per_element = PrecisionType.from_string(precision).bytes_per_element
        data_size_bytes = int(
            math.ceil(embedding_dim * bytes_per_element * num_tokens * router_topk)
        )

        logger.debug(
            f"predict_expert_parallel_communication: num_tokens={num_tokens}, "
            f"embedding_dim={embedding_dim}, router_topk={router_topk}, "
            f"num_devices={num_devices}, data_size_bytes={data_size_bytes}"
        )

        # Delegate to the low-level all-to-all prediction
        return self.predict_all_to_all(
            data_size_bytes=data_size_bytes,
            num_devices=num_devices,
            cluster_type=cluster_type,
            comm_domain="EP",
        )

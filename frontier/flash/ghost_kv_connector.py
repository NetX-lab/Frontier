"""GhostKVConnector: vLLM v1 KVConnectorBase_V1 for virtual NIXL & PCIe transfers.

Reproduces step-boundary completion buffer semantics (matching Frontier's
`vllm_v1_nixl_reads.py`): completed `NixlWireComplete` events land in the
worker connector's completion buffer and are surfaced strictly when the target
decode lane's next step calls `get_finished()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Set, Tuple

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


TransferDirection = Literal["load", "save"]
SupervisorScheduleFn = Callable[[float, str, Optional[int], Optional[int], str], None]


@dataclass(slots=True)
class GhostTransferDescriptor:
    """One virtual P-D NIXL RDMA or host-DRAM PCIe KV transfer descriptor."""

    req_id: str
    num_tokens: int
    num_bytes: int
    direction: TransferDirection
    src_lane_id: Optional[int] = None
    dst_lane_id: Optional[int] = None


@dataclass
class GhostKVConnectorMetadata(KVConnectorMetadata):
    """Scheduler -> worker metadata carrying queued ghost KV transfers."""

    loads: List[GhostTransferDescriptor] = field(default_factory=list)
    saves: List[GhostTransferDescriptor] = field(default_factory=list)


@dataclass(frozen=True)
class GhostKVTransferPricing:
    """Analytical or NixlReadCost-backed KV wire/PCIe transfer pricing."""

    nixl_bw_gb_s: float = 50.0        # H200 InfiniBand default (GB/s per link)
    nixl_latency_ms: float = 0.05     # Base RDMA handshake + launch overhead
    pcie_bw_gb_s: float = 64.0        # PCIe Gen5 x16 unidirectional default
    pcie_latency_ms: float = 0.02
    kv_bytes_per_token: float = 16384.0
    nixl_read_cost: Optional[Any] = None  # Optional Frontier NixlReadCost instance

    def compute_kv_bytes(
        self,
        num_tokens: int,
        kv_bytes_per_token: Optional[float] = None,
        *,
        explicit_bytes: Optional[int] = None,
    ) -> int:
        if explicit_bytes is not None and explicit_bytes > 0:
            return int(explicit_bytes)
        bpt = self.kv_bytes_per_token if kv_bytes_per_token is None else kv_bytes_per_token
        return max(0, int(round(num_tokens * bpt)))

    def price_nixl_ms(self, num_bytes: int) -> float:
        if num_bytes <= 0:
            return 0.0
        # 1 GB/s = 1e6 bytes/ms
        return self.nixl_latency_ms + (num_bytes / (self.nixl_bw_gb_s * 1e6))

    def price_pcie_ms(self, num_bytes: int) -> float:
        if num_bytes <= 0:
            return 0.0
        return self.pcie_latency_ms + (num_bytes / (self.pcie_bw_gb_s * 1e6))


class GhostKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Out-of-tree vLLM v1 KV connector supporting HMA and step-boundary NIXL."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
        *,
        pricing: Optional[GhostKVTransferPricing] = None,
        lane_id: int = 0,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._pricing = pricing or GhostKVTransferPricing()
        self._lane_id = int(lane_id)
        # Scheduler-side queues
        self._pending_loads: List[GhostTransferDescriptor] = []
        self._pending_saves: List[GhostTransferDescriptor] = []
        self._inflight_sends: Set[str] = set()
        self._inflight_recvs: Set[str] = set()
        # Worker-side step-boundary completion buffers
        self._completed_sending: Set[str] = set()
        self._completed_recving: Set[str] = set()
        self._supervisor_callback: Optional[SupervisorScheduleFn] = None

    def set_pricing(self, pricing: GhostKVTransferPricing) -> None:
        self._pricing = pricing

    def set_lane_id(self, lane_id: int) -> None:
        self._lane_id = int(lane_id)

    def bind_supervisor_callback(self, cb: Optional[SupervisorScheduleFn]) -> None:
        self._supervisor_callback = cb

    # ------------------------------------------------------------------
    # Scheduler-side methods
    # ------------------------------------------------------------------

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        params = request.kv_transfer_params
        if not params:
            return 0, False
        remote_tokens = int(params.get("remote_kv_tokens", 0))
        target = min(remote_tokens, max(0, request.num_prompt_tokens - 1))
        if target <= num_computed_tokens:
            return 0, False
        # Async load between scheduler steps
        return target - num_computed_tokens, True

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        if num_external_tokens <= 0:
            return
        params = request.kv_transfer_params or {}
        num_bytes = self._pricing.compute_kv_bytes(
            num_external_tokens,
            explicit_bytes=params.get("remote_kv_bytes"),
        )
        desc = GhostTransferDescriptor(
            req_id=request.request_id,
            num_tokens=int(num_external_tokens),
            num_bytes=num_bytes,
            direction="load",
            src_lane_id=params.get("remote_lane_id"),
            dst_lane_id=self._lane_id,
        )
        self._pending_loads.append(desc)
        self._inflight_recvs.add(request.request_id)

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        meta = GhostKVConnectorMetadata(
            loads=list(self._pending_loads),
            saves=list(self._pending_saves),
        )
        self._pending_loads.clear()
        self._pending_saves.clear()
        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self._kv_transfer_config.is_kv_producer:
            return False, None
        num_bytes = self._pricing.compute_kv_bytes(request.num_prompt_tokens)
        self._inflight_sends.add(request.request_id)
        return True, {
            "remote_engine_id": self._kv_transfer_config.engine_id,
            "remote_lane_id": self._lane_id,
            "remote_kv_tokens": int(request.num_prompt_tokens),
            "remote_kv_bytes": num_bytes,
            "block_ids": list(block_ids),
        }

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        flat = list(block_ids[0]) if block_ids else []
        return self.request_finished(request, flat)

    def update_connector_output(self, kv_connector_output: Any) -> None:
        if kv_connector_output is None:
            return
        if kv_connector_output.finished_sending:
            self._inflight_sends.difference_update(kv_connector_output.finished_sending)
        if kv_connector_output.finished_recving:
            self._inflight_recvs.difference_update(kv_connector_output.finished_recving)

    def has_pending_push_work(self) -> bool:
        return bool(self._inflight_sends or self._pending_saves)

    # ------------------------------------------------------------------
    # Worker-side methods
    # ------------------------------------------------------------------

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        return

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def schedule_step_transfers(
        self,
        metadata: Optional[KVConnectorMetadata],
        now_ms: float = 0.0,
        supervisor_callback: Optional[SupervisorScheduleFn] = None,
    ) -> float:
        """Price queued transfers in metadata.

        Async loads schedule a `NixlWireComplete` callback on the supervisor
        (zero inline stall); if no callback is attached, returns total wire ms.
        """
        if not isinstance(metadata, GhostKVConnectorMetadata):
            return 0.0
        cb = supervisor_callback or self._supervisor_callback
        sync_ms = 0.0
        for desc in metadata.loads:
            wire_ms = self._pricing.price_nixl_ms(desc.num_bytes)
            if cb is not None:
                cb(now_ms + wire_ms, desc.req_id, desc.src_lane_id, desc.dst_lane_id, "recv")
            else:
                sync_ms += wire_ms
                self.mark_transfer_complete(desc.req_id, "recv")
        for desc in metadata.saves:
            wire_ms = self._pricing.price_nixl_ms(desc.num_bytes)
            if cb is not None:
                cb(now_ms + wire_ms, desc.req_id, desc.src_lane_id, desc.dst_lane_id, "send")
            else:
                sync_ms += wire_ms
                self.mark_transfer_complete(desc.req_id, "send")
        return sync_ms

    def mark_transfer_complete(
        self, req_id: str, kind: Literal["send", "recv"]
    ) -> None:
        """Deposit a completed wire transfer into the step-boundary buffer."""
        if kind == "send":
            self._completed_sending.add(req_id)
        else:
            self._completed_recving.add(req_id)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Drain transfers completed prior to the current step boundary."""
        sent = self._completed_sending if self._completed_sending else None
        recvd = self._completed_recving if self._completed_recving else None
        if sent is not None:
            self._completed_sending = set()
        if recvd is not None:
            self._completed_recving = set()
        return sent, recvd

    def has_completed_pending(self) -> bool:
        return bool(self._completed_sending or self._completed_recving)


def register_ghost_kv_connector() -> None:
    """Idempotently register GhostKVConnector in vLLM's KVConnectorFactory."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    if "GhostKVConnector" not in KVConnectorFactory._registry:
        KVConnectorFactory.register_connector(
            "GhostKVConnector",
            "frontier.flash.ghost_kv_connector",
            "GhostKVConnector",
        )

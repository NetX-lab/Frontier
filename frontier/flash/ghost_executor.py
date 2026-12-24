"""FrontierGhostExecutor: out-of-tree vLLM v1 Executor plugin with zero VRAM.

Plugs into `vllm.v1.executor.abstract.Executor` so unmodified `EngineCore`,
`Scheduler`, `KVCacheManager`, and `BlockPool` execute on CPU with:
  - SPMD rank quotienting (1 EngineCore per TP/EP pod; 0 follower processes)
  - Zero-VRAM KV capacity handshake via Frontier's `get_attention_kv_cache_capacity`
  - Compiled microsecond step pricing via `FrontierFlashLUT` (.flut mmap)
  - 4-op `GhostRealizer` returning native `ModelRunnerOutput`
  - Shadow `KVAccountingInvariantChecker` and `OutsideProfileAccumulator` guards
"""

from __future__ import annotations

import bisect
import json
import os
import tempfile
import threading
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Literal, Optional, Sequence, Tuple

import torch

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    DraftTokenIds,
    KVConnectorOutput,
    ModelRunnerOutput,
)

from frontier.flash.crn import CRNStreamManager
from frontier.flash.ghost_kv_connector import (
    GhostKVConnector,
    GhostKVTransferPricing,
    register_ghost_kv_connector,
)
from frontier.flash.ghost_realizer import (
    GhostRealizer,
    MoERoutingConfig,
    SemanticOracleHook,
    SpecDecodeConfig,
    StoppingHazardConfig,
)
from frontier.flash.invariants import (
    KVAccountingInvariantChecker,
    OOPMode,
    OutsideProfileAccumulator,
)
from frontier.flash.lut_evaluator import FrontierFlashLUT
from frontier.flash.platform import activate_frontier_flash_platform


DecodeGraphMode = Literal["full_decode_only", "full_and_piecewise", "piecewise", "none"]

def _default_frontier_root() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "data" / "config" / "models").is_dir():
        return repo_root
    return Path.home() / "Frontier"


# Process-wide cache of materialized offline model config directories
_MODEL_DIR_CACHE: Dict[str, str] = {}
_CONTEXT_LOCAL = threading.local()


@dataclass
class GhostExecutorConfig:
    """Runtime configuration passed to FrontierGhostExecutor via context stack."""

    flut_path: Optional[str | Path] = None
    lut: Optional[FrontierFlashLUT] = None
    crn_seed: int = 42
    stopping_config: StoppingHazardConfig = field(default_factory=StoppingHazardConfig)
    spec_decode_config: SpecDecodeConfig = field(default_factory=SpecDecodeConfig)
    moe_routing_config: MoERoutingConfig = field(default_factory=MoERoutingConfig)
    semantic_hook: Optional[SemanticOracleHook] = None
    oop_mode: OOPMode = "warn"
    oop_penalty_multiplier: float = 1.25
    max_oop_fraction: Optional[float] = None
    check_kv_invariants: bool = True
    num_gpu_blocks_override: Optional[int] = None
    gpu_memory_utilization: float = 0.90
    cudagraph_capture_sizes: Tuple[int, ...] = (
        1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 128, 256
    )
    decode_cuda_graph_mode: DecodeGraphMode = "full_decode_only"
    kv_transfer_pricing: GhostKVTransferPricing = field(default_factory=GhostKVTransferPricing)
    frontier_model_name: Optional[str] = None
    kv_cache_dtype: str = "auto"
    lane_id: int = 0
    # Optional override for non-DSV4 single-pod memory calculation
    device_total_memory_gb: Optional[float] = None
    # When True, decode step context length uses mean instead of max (matches Frontier standard)
    use_mean_decode_context: bool = False
    # Optional supervisor callback for async NIXL completion scheduling
    nixl_schedule_cb: Optional[Callable[..., None]] = None
    # Optional bypassed worker-side host overhead model (never includes schedule!)
    worker_overhead_csv: Optional[str | Path] = None
    worker_overhead_kernel_only_csv: Optional[str | Path] = None
    prefill_cuda_event_delta_ms: float = 0.0
    async_host_overlap: bool = False


def _get_context_stack() -> List[GhostExecutorConfig]:
    stack = getattr(_CONTEXT_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CONTEXT_LOCAL.stack = stack
    return stack


@contextmanager
def ghost_executor_context(cfg: GhostExecutorConfig) -> Generator[GhostExecutorConfig, None, None]:
    """Bind a GhostExecutorConfig for EngineCore construction on this thread."""
    stack = _get_context_stack()
    stack.append(cfg)
    try:
        yield cfg
    finally:
        stack.pop()


@dataclass(slots=True)
class StepTiming:
    """Lightweight per-step timing record emitted by FrontierGhostExecutor."""

    gpu_step_ms: float
    comm_ms: float
    kv_transfer_ms: float
    out_of_profile: bool
    num_seqs: int
    total_tokens: int
    is_dummy: bool
    moe_straggler_ratio: float = 1.0
    worker_host_ms: float = 0.0


class WorkerHostOverheadModel:
    """O(1) lookup for bypassed worker-side host phases ONLY.

    Adds `prepare_inputs_e2e_median + sampler_e2e_median + process_model_outputs_median`
    from Frontier cpu_overheads CSVs, NEVER `schedule_median` (which is executed
    natively and charged live via CLOCK_THREAD_CPUTIME_ID).
    """

    def __init__(
        self,
        *,
        cpu_overhead_csv: Optional[str | Path] = None,
        cpu_overhead_kernel_only_csv: Optional[str | Path] = None,
        prefill_cuda_event_delta_ms: float = 0.0,
    ) -> None:
        self._decode_by_bs: Dict[int, float] = {}
        self._decode_host_by_bs: Dict[int, float] = {}
        self._decode_samp_by_bs: Dict[int, float] = {}
        self._decode_keys: List[int] = []
        self._prefill_by_tok: Dict[int, float] = {}
        self._prefill_host_by_tok: Dict[int, float] = {}
        self._prefill_samp_by_tok: Dict[int, float] = {}
        self._prefill_keys: List[int] = []
        self._prefill_cuda_event_delta_ms = float(prefill_cuda_event_delta_ms)
        if cpu_overhead_kernel_only_csv:
            self._load_csv(Path(cpu_overhead_kernel_only_csv), is_decode=True)
        if cpu_overhead_csv:
            self._load_csv(Path(cpu_overhead_csv), is_decode=False)

    def _load_csv(self, path: Path, *, is_decode: bool) -> None:
        import csv
        if not path.is_file():
            return
        with path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            rows: Dict[int, List[float]] = {}
            host_rows: Dict[int, List[float]] = {}
            samp_rows: Dict[int, List[float]] = {}
            for row in reader:
                try:
                    prep = float(row.get("prepare_inputs_e2e_median") or 0.0)
                    samp = float(row.get("sampler_e2e_median") or 0.0)
                    proc = float(row.get("process_model_outputs_median") or 0.0)
                    host = prep + proc
                    val = host + samp
                    if val <= 0.0:
                        continue
                    key = int(round(float(row["batch_size"] if is_decode else row["num_prefill_tokens"])))
                    if key <= 0:
                        continue
                    rows.setdefault(key, []).append(val)
                    host_rows.setdefault(key, []).append(host)
                    samp_rows.setdefault(key, []).append(samp)
                except (KeyError, ValueError, TypeError):
                    continue
        if is_decode:
            for k, vals in rows.items():
                vals.sort()
                hvals = sorted(host_rows[k])
                svals = sorted(samp_rows[k])
                self._decode_by_bs[k] = vals[len(vals) // 2]
                self._decode_host_by_bs[k] = hvals[len(hvals) // 2]
                self._decode_samp_by_bs[k] = svals[len(svals) // 2]
            self._decode_keys = sorted(self._decode_by_bs)
        else:
            for k, vals in rows.items():
                vals.sort()
                hvals = sorted(host_rows[k])
                svals = sorted(samp_rows[k])
                self._prefill_by_tok[k] = vals[len(vals) // 2]
                self._prefill_host_by_tok[k] = hvals[len(hvals) // 2]
                self._prefill_samp_by_tok[k] = svals[len(svals) // 2]
            self._prefill_keys = sorted(self._prefill_by_tok)

    @staticmethod
    def _interp(keys: List[int], table: Dict[int, float], x: int) -> float:
        if not keys:
            return 0.0
        if x in table:
            return table[x]
        idx = bisect.bisect_left(keys, x)
        if idx == 0:
            return table[keys[0]]
        if idx >= len(keys):
            return table[keys[-1]]
        lo = keys[idx - 1]
        hi = keys[idx]
        frac = (x - lo) / max(1, hi - lo)
        vlo = table[lo]
        vhi = table[hi]
        return vlo + frac * (vhi - vlo)

    def lookup_split_ms(
        self, *, is_prefill: bool, batch_size: int, num_tokens: int
    ) -> Tuple[float, float]:
        """Return (host_overlap_ms, sampler_ms) with prefill CUDA_EVENT delta on sampler/gpu side."""
        if is_prefill:
            host_ms = self._interp(self._prefill_keys, self._prefill_host_by_tok, num_tokens)
            samp_ms = self._prefill_cuda_event_delta_ms + self._interp(
                self._prefill_keys, self._prefill_samp_by_tok, num_tokens
            )
            return host_ms, samp_ms
        host_ms = self._interp(self._decode_keys, self._decode_host_by_bs, batch_size)
        samp_ms = self._interp(self._decode_keys, self._decode_samp_by_bs, batch_size)
        return host_ms, samp_ms

    def lookup_ms(self, *, is_prefill: bool, batch_size: int, num_tokens: int) -> float:
        host_ms, samp_ms = self.lookup_split_ms(
            is_prefill=is_prefill, batch_size=batch_size, num_tokens=num_tokens
        )
        return host_ms + samp_ms


def _make_resolved_future(value: Any) -> Future:
    fut: Future = Future()
    fut.set_result(value)
    return fut


def _resolve_kv_bytes_from_frontier(
    frontier_model_name: Optional[str],
    *,
    block_size: int,
    tp: int,
    dp: int,
    ep: int,
    device: str,
    kv_cache_dtype: str,
) -> Optional[Tuple[int, int, str]]:
    """Query Frontier's `get_attention_kv_cache_capacity` without allocating GPU VRAM.

    Returns `(physical_block_size_bytes, reserved_blocks, family_id)` or None
    if the model/family does not have a registered Frontier capacity resolver.
    """
    if not frontier_model_name:
        return None
    try:
        from frontier.attention.families import DEEPSEEK_V4_ATTENTION_FAMILY
        from frontier.attention.model_binding import bind_attention_family
        from frontier.attention.memory import (
            AttentionKVCacheSelection,
            get_attention_kv_cache_capacity,
        )
        from frontier.config import BaseModelConfig

        prev_cwd = os.getcwd()
        frontier_root = _default_frontier_root()
        if frontier_root.is_dir():
            os.chdir(frontier_root)
        try:
            model_cfg = BaseModelConfig.create_from_name(frontier_model_name)
        finally:
            os.chdir(prev_cwd)
        is_dsv4 = "deepseek-v4" in frontier_model_name.lower() or (
            getattr(model_cfg, "model_type", "") == "deepseek_v4"
        )
        if is_dsv4:
            family = DEEPSEEK_V4_ATTENTION_FAMILY
            eff_dtype = "fp8" if kv_cache_dtype in ("auto", "fp8_ds_mla") else kv_cache_dtype
            sel = AttentionKVCacheSelection(
                device=device,
                gpu_platform="cuda",
                block_size=block_size,
                attention_backend="FLASHMLA_SPARSE_DSV4",
                kv_cache_dtype=eff_dtype,
                indexer_kv_cache_dtype=eff_dtype,
                decode_context_parallel_size=1,
                attention_tensor_parallel_size=tp,
            )
            cap = get_attention_kv_cache_capacity(
                family, model_cfg, block_size=block_size, selection=sel
            )
            return (cap.physical_block_size_bytes, cap.reserved_blocks, cap.family_id)

        family = bind_attention_family(model_cfg)
        if family.kv_cache_capacity_resolver is not None:
            sel = AttentionKVCacheSelection(
                device=device,
                gpu_platform="cuda",
                block_size=block_size,
                attention_backend=None,
                kv_cache_dtype=None if kv_cache_dtype == "auto" else kv_cache_dtype,
                indexer_kv_cache_dtype=None,
                decode_context_parallel_size=1,
                attention_tensor_parallel_size=tp,
            )
            cap = get_attention_kv_cache_capacity(
                family, model_cfg, block_size=block_size, selection=sel
            )
            return (cap.physical_block_size_bytes, cap.reserved_blocks, cap.family_id)
    except Exception:
        return None
    return None


def _estimate_weight_bytes_per_rank(manifest: Dict[str, Any], tp: int, ep: int) -> int:
    rf = manifest.get("roofline_params", {})
    n_layers = int(manifest.get("num_layers", rf.get("num_layers", 32)))
    hidden = float(rf.get("hidden_size", 4096))
    inter = float(rf.get("intermediate_size", rf.get("moe_intermediate_size", 11008)))
    n_exp = int(rf.get("num_experts", 0))
    vocab = float(rf.get("vocab_size", 32000))
    wbytes = float(rf.get("weight_bytes", 2.0))

    attn_params = 4.0 * hidden * hidden
    if n_exp > 0:
        mlp_params = n_exp * 3.0 * hidden * inter / max(1, ep)
        layer_bytes = (attn_params / max(1, tp) + mlp_params) * wbytes
    else:
        mlp_params = 3.0 * hidden * inter
        layer_bytes = (attn_params + mlp_params) * wbytes / max(1, tp)
    emb_bytes = 2.0 * vocab * hidden * wbytes / max(1, tp)
    return int(n_layers * layer_bytes + emb_bytes)


class FrontierGhostExecutor(Executor):
    """Zero-VRAM, SPMD-quotiented vLLM v1 Executor backed by FrontierFlashLUT."""

    uses_ray: bool = False
    supports_pp: bool = False

    def _resolve_config(self) -> GhostExecutorConfig:
        stack = _get_context_stack()
        if stack:
            return stack[-1]
        add = getattr(self.vllm_config, "additional_config", None) or {}
        if isinstance(add, dict) and "frontier_flash" in add:
            ff = add["frontier_flash"]
            if isinstance(ff, GhostExecutorConfig):
                return ff
            if isinstance(ff, dict):
                return GhostExecutorConfig(**ff)
        flut_env = os.environ.get("FRONTIER_FLASH_FLUT_PATH")
        if flut_env:
            return GhostExecutorConfig(flut_path=flut_env)
        raise RuntimeError(
            "FrontierGhostExecutor requires a GhostExecutorConfig via "
            "ghost_executor_context(), vllm_config.additional_config['frontier_flash'], "
            "or FRONTIER_FLASH_FLUT_PATH."
        )

    def _init_executor(self) -> None:
        self.cfg: GhostExecutorConfig = self._resolve_config()
        if self.cfg.lut is not None:
            self.lut = self.cfg.lut
            self._owns_lut = False
        elif self.cfg.flut_path is not None:
            self.lut = FrontierFlashLUT.load(self.cfg.flut_path, strict=False)
            self._owns_lut = True
        else:
            raise ValueError("GhostExecutorConfig must specify `lut` or `flut_path`")

        manifest = self.lut.manifest
        self._is_dsv4: bool = bool(manifest.get("dsv4_attn_packed", False))
        self._model_family: str = str(manifest.get("model_family", "dense"))
        self._is_moe: bool = self._model_family == "moe" or self._is_dsv4
        self._tp: int = int(manifest.get("tp", self.parallel_config.tensor_parallel_size or 1))
        self._dp: int = int(manifest.get("dp", self.parallel_config.data_parallel_size or 1))
        self._ep: int = int(manifest.get("ep", 1))
        self._device_name: str = str(manifest.get("device", "h200"))

        rf = manifest.get("roofline_params", {})
        self._num_layers: int = int(manifest.get("num_layers", rf.get("num_layers", 32)))
        self._num_kv_heads: int = int(rf.get("num_kv_heads", 1 if self._is_dsv4 else 8))
        self._head_dim: int = int(rf.get("head_dim", 128))
        self._vocab_size: int = int(manifest.get("vocab_size", rf.get("vocab_size", 32000)))
        self._num_experts: int = int(manifest.get("num_experts", rf.get("num_experts", 0)))
        self._topk_experts: int = int(manifest.get("topk_experts", rf.get("topk_experts", 0)))
        self._kv_bytes_per_token_total: float = (
            float(rf.get("kv_bytes_per_token_per_layer", 2048.0))
            * float(self._num_layers)
            / max(1, self._tp if not self._is_dsv4 else 1)
        )

        # CRN & 4-Op GhostRealizer
        self.crn = CRNStreamManager(master_seed=self.cfg.crn_seed)
        moe_cfg = self.cfg.moe_routing_config
        if self._is_moe and self._num_experts > 0 and moe_cfg.num_experts != self._num_experts:
            moe_cfg = MoERoutingConfig(
                policy=moe_cfg.policy,
                num_experts=self._num_experts,
                topk=self._topk_experts or moe_cfg.topk,
                ep_size=max(1, self._ep),
                zipf_alpha=moe_cfg.zipf_alpha,
                dirichlet_alpha=moe_cfg.dirichlet_alpha,
                temporal_rho=moe_cfg.temporal_rho,
            )
        self.ghost_realizer = GhostRealizer(
            self.crn,
            vocab_size=self._vocab_size,
            stopping_config=self.cfg.stopping_config,
            spec_decode_config=self.cfg.spec_decode_config,
            moe_routing_config=moe_cfg,
            semantic_hook=self.cfg.semantic_hook,
        )

        # Q2 epistemic outside_profile accumulator
        self.oop_accumulator = OutsideProfileAccumulator(
            mode=self.cfg.oop_mode,
            penalty_multiplier=self.cfg.oop_penalty_multiplier,
            max_oop_fraction=self.cfg.max_oop_fraction,
        )

        # CUDA graph capture bucket lookup table (sorted tuple)
        self._capture_sizes: Tuple[int, ...] = tuple(sorted(self.cfg.cudagraph_capture_sizes))
        self._max_capture_size: int = self._capture_sizes[-1] if self._capture_sizes else 0
        self._decode_graph_mode: DecodeGraphMode = self.cfg.decode_cuda_graph_mode

        # Zero-VRAM KV capacity handshake via Frontier memory resolver
        block_size = int(self.cache_config.block_size or manifest.get("block_size", 16))
        frontier_model = self.cfg.frontier_model_name or str(manifest.get("model_name", ""))
        cap_info = _resolve_kv_bytes_from_frontier(
            frontier_model,
            block_size=block_size,
            tp=self._tp,
            dp=self._dp,
            ep=self._ep,
            device=self._device_name,
            kv_cache_dtype=self.cfg.kv_cache_dtype,
        )
        self.kv_capacity_info: Optional[Tuple[int, int, str]] = cap_info
        if cap_info is not None:
            self._physical_block_bytes, self._reserved_blocks, self._capacity_family_id = cap_info
        else:
            self._physical_block_bytes = max(
                1024, int(round(self._kv_bytes_per_token_total * block_size))
            )
            self._reserved_blocks = 1
            self._capacity_family_id = "generic"

        # Worker-side compact request trackers
        self._req_prompt_lens: Dict[str, int] = {}
        self._req_computed: Dict[str, int] = {}
        self._req_is_decode: Dict[str, bool] = {}

        # Pricing/state hooks
        self.num_gpu_blocks: int = 0
        self.invariant_checker: Optional[KVAccountingInvariantChecker] = None
        self.kv_connector: Optional[GhostKVConnector] = None
        self.last_model_output: ModelRunnerOutput = EMPTY_MODEL_RUNNER_OUTPUT
        self.last_step_timing: Optional[StepTiming] = None
        self.step_idx: int = 0
        self.virtual_time_ms: float = 0.0
        self.gpu_busy_until_ms: float = 0.0
        self.total_steps: int = 0
        self.total_dummy_steps: int = 0
        self.total_kv_swap_bytes: int = 0
        self._nixl_schedule_cb: Optional[Callable[..., None]] = self.cfg.nixl_schedule_cb
        if (
            self.cfg.worker_overhead_csv
            or self.cfg.worker_overhead_kernel_only_csv
            or self.cfg.prefill_cuda_event_delta_ms != 0.0
        ):
            self._worker_overhead: Optional[WorkerHostOverheadModel] = WorkerHostOverheadModel(
                cpu_overhead_csv=self.cfg.worker_overhead_csv,
                cpu_overhead_kernel_only_csv=self.cfg.worker_overhead_kernel_only_csv,
                prefill_cuda_event_delta_ms=self.cfg.prefill_cuda_event_delta_ms,
            )
        else:
            self._worker_overhead = None

        # Sync KV transfer pricing default bytes/token if caller left default
        if self.cfg.kv_transfer_pricing.kv_bytes_per_token == 16384.0 and self._kv_bytes_per_token_total > 0:
            p = self.cfg.kv_transfer_pricing
            self._kv_pricing = GhostKVTransferPricing(
                nixl_bw_gb_s=p.nixl_bw_gb_s,
                nixl_latency_ms=p.nixl_latency_ms,
                pcie_bw_gb_s=p.pcie_bw_gb_s,
                pcie_latency_ms=p.pcie_latency_ms,
                kv_bytes_per_token=self._kv_bytes_per_token_total,
                nixl_read_cost=p.nixl_read_cost,
            )
        else:
            self._kv_pricing = self.cfg.kv_transfer_pricing

    def set_virtual_time_ms(self, vtime_ms: float) -> None:
        self.virtual_time_ms = float(vtime_ms)

    def bind_nixl_schedule_callback(self, cb: Optional[Callable[..., None]]) -> None:
        self._nixl_schedule_cb = cb
        if self.kv_connector is not None:
            self.kv_connector.bind_supervisor_callback(cb)

    # ------------------------------------------------------------------
    # SPMD rank-quotiented KV cache & memory handshake
    # ------------------------------------------------------------------

    def get_kv_cache_specs(self) -> list[dict[str, KVCacheSpec]]:
        """Return a 1-worker KVCacheSpec dict (SPMD rank quotienting)."""
        block_size = int(self.cache_config.block_size or 16)
        dtype = self.model_config.dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.bfloat16
        n_layers = max(1, self._num_layers)
        if self._is_dsv4:
            # Uniform single-group MLA spec padded so physical block bytes match
            # Frontier's get_attention_kv_cache_capacity() handshake exactly.
            per_layer_bytes = max(
                1024, (self._physical_block_bytes + n_layers - 1) // n_layers
            )
            specs: dict[str, KVCacheSpec] = {}
            for i in range(n_layers):
                raw_min = block_size * self._head_dim * 2
                padded = max(per_layer_bytes, raw_min)
                specs[f"model.layers.{i}.self_attn.attn"] = MLAAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=self._head_dim,
                    dtype=dtype,
                    page_size_padded=padded,
                )
            self._spec_block_bytes = sum(s.page_size_bytes for s in specs.values())
            return [specs]

        num_kv_heads_per_rank = max(1, self._num_kv_heads // max(1, self._tp))
        specs = {}
        for i in range(n_layers):
            specs[f"model.layers.{i}.self_attn.attn"] = FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=num_kv_heads_per_rank,
                head_size=self._head_dim,
                dtype=dtype,
            )
        self._spec_block_bytes = sum(s.page_size_bytes for s in specs.values())
        return [specs]

    def determine_available_memory(self) -> list[int]:
        """Compute virtual GPU KV cache bytes with zero physical VRAM allocation."""
        spec_bytes = max(1, int(getattr(self, "_spec_block_bytes", self._physical_block_bytes)))
        if self.cfg.num_gpu_blocks_override is not None:
            target_blocks = int(self.cfg.num_gpu_blocks_override)
            return [target_blocks * spec_bytes]

        rf = self.lut.manifest.get("roofline_params", {})
        total_gb = (
            self.cfg.device_total_memory_gb
            if self.cfg.device_total_memory_gb is not None
            else float(rf.get("total_memory_gb", 141.0))
        )
        util = float(self.cfg.gpu_memory_utilization or self.cache_config.gpu_memory_utilization or 0.90)
        total_bytes = int(total_gb * (1024 ** 3))
        weight_bytes = _estimate_weight_bytes_per_rank(self.lut.manifest, self._tp, self._ep)
        usable = max(spec_bytes * 64, int(total_bytes * util) - weight_bytes)
        # Convert HBM budget using Frontier's physical_block_size_bytes, then map
        # to vLLM's spec_bytes so vLLM creates the exact same num_gpu_blocks!
        target_blocks = max(64, usable // max(1, self._physical_block_bytes))
        return [target_blocks * spec_bytes]

    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        kv_cfg = kv_cache_configs[0]
        self.num_gpu_blocks = int(kv_cfg.num_blocks)
        block_size = int(self.cache_config.block_size or 16)
        group_bs = [g.kv_cache_spec.block_size for g in kv_cfg.kv_cache_groups] or [block_size]
        self.invariant_checker = KVAccountingInvariantChecker(
            num_gpu_blocks=self.num_gpu_blocks,
            block_size=block_size,
            enable_prefix_caching=bool(self.cache_config.enable_prefix_caching),
            enabled=bool(self.cfg.check_kv_invariants),
            group_block_sizes=group_bs,
        )
        # Instantiate worker-side GhostKVConnector if KV transfer is configured
        if self.vllm_config.kv_transfer_config is not None:
            from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

            conn = GhostKVConnector(
                self.vllm_config,
                KVConnectorRole.WORKER,
                kv_cfg,
                pricing=self._kv_pricing,
                lane_id=self.cfg.lane_id,
            )
            conn.bind_supervisor_callback(self._nixl_schedule_cb)
            self.kv_connector = conn

    def init_kv_output_aggregator(self, connector: Any) -> None:
        # Critical for SPMD rank quotienting: aggregator expects 1 logical worker,
        # not tp_size * pp_size follower processes!
        self.kv_output_aggregator = KVOutputAggregator.from_connector(connector, world_size=1)

    def get_kv_connector_handshake_metadata(self) -> list[dict]:
        return [{}]

    def compile_or_warm_up_model(self) -> None:
        return

    @cached_property
    def supported_tasks(self) -> tuple:
        return ("generate",)

    def collective_rpc(
        self,
        method: Any,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
    ) -> Any:
        if non_block:
            return _make_resolved_future([None])
        return [None]

    def check_health(self) -> None:
        return

    def shutdown(self) -> None:
        if self._owns_lut:
            try:
                self.lut.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Step pricing & 4-op ghost execution
    # ------------------------------------------------------------------

    def _pad_graph_size(self, n: int) -> Tuple[int, bool]:
        """Return (padded_rows, used_cuda_graph) for a decode batch size n."""
        if not self._capture_sizes or self._decode_graph_mode == "none":
            return n, False
        idx = bisect.bisect_left(self._capture_sizes, n)
        if idx < len(self._capture_sizes):
            return self._capture_sizes[idx], True
        return n, False

    def get_decode_batch_graph_params(self, total_tokens: int) -> Tuple[int, bool, int]:
        """Return (padded_rows, use_graph, mode_id) for pure decode matching _price_step."""
        if self._decode_graph_mode == "none":
            return total_tokens, False, 2
        padded_rows, use_graph = self._pad_graph_size(total_tokens)
        if self._decode_graph_mode in ("full_decode_only", "full_and_piecewise"):
            mode_id = 0 if use_graph else 2
        else:
            mode_id = 1 if use_graph else 2
        if self._is_dsv4 and self._tp > 1 and (padded_rows % self._tp != 0 or padded_rows < self._tp):
            padded_rows = max(self._tp, ((padded_rows + self._tp - 1) // self._tp) * self._tp)
        return padded_rows, use_graph, mode_id

    def price_pure_decode_step_raw(
        self,
        *,
        num_seqs: int,
        total_tokens: int,
        max_c_before: int,
        sum_c_before: int,
        padded_rows: int,
        use_graph: bool,
        mode_id: int,
        step_idx: int,
    ) -> Tuple[float, float, float, bool]:
        """Raw (gpu_ms, comm_ms, kv_ms, oop) matching _price_step for balanced pure decode."""
        if self._is_dsv4:
            gpu_ms, comm_ms, kv_ms = self.lut.predict_dsv4_step(
                padded_rows=padded_rows,
                num_seqs=num_seqs,
                num_q_tokens=total_tokens,
                max_context_len=max_c_before,
                phase=0,
                mode=mode_id,
                plan=1,
                selected_logits_rows=num_seqs,
                cache_zero_blocks=0,
            )
            oop = bool(self.lut.last_out_of_profile)
        else:
            kv_ctx = (
                int(round(sum_c_before / max(1, num_seqs)))
                if self.cfg.use_mean_decode_context
                else max_c_before
            )
            total_routed = 0.0
            n_exp_dev = 0.0
            if self._is_moe:
                moe_sample = self.ghost_realizer.sample_moe_routing(padded_rows, step_idx, 0)
                total_routed = float(moe_sample.total_routed_tokens)
                n_exp_dev = float(max(1, self._num_experts // max(1, self._ep)))
            gpu_ms, comm_ms, kv_ms = self.lut.predict_standard_step(
                num_tokens=padded_rows,
                batch_size=num_seqs,
                kv_cache_size=kv_ctx,
                is_prefill=False,
                cuda_graph=use_graph,
                total_routed_tokens=total_routed,
                num_experts_per_device=n_exp_dev,
            )
            oop = bool(self.lut.last_out_of_profile)
        if self._worker_overhead is not None:
            h_ms, s_ms = self._worker_overhead.lookup_split_ms(
                is_prefill=False,
                batch_size=num_seqs,
                num_tokens=total_tokens,
            )
            gpu_ms += s_ms if self.cfg.async_host_overlap else (h_ms + s_ms)
        return (gpu_ms, comm_ms, kv_ms, oop)

    def price_dummy_step_raw(self) -> Tuple[float, float, float, bool]:
        """Raw (gpu_ms, comm_ms, kv_ms, oop) matching _price_step(is_dummy=True)."""
        if self._is_dsv4:
            gpu_ms, comm_ms, kv_ms = self.lut.predict_dsv4_step(
                padded_rows=max(1, self._tp),
                num_seqs=0,
                num_q_tokens=0,
                max_context_len=0,
                phase=3,
                mode=0 if self._decode_graph_mode != "none" else 2,
                plan=1,
            )
        else:
            gpu_ms, comm_ms, kv_ms = self.lut.predict_standard_step(
                num_tokens=1,
                batch_size=1,
                kv_cache_size=0,
                is_prefill=False,
                cuda_graph=self._decode_graph_mode != "none",
            )
        return (gpu_ms, comm_ms, kv_ms, bool(self.lut.last_out_of_profile))

    def _price_step(
        self,
        scheduler_output: SchedulerOutput,
        *,
        is_dummy: bool = False,
    ) -> StepTiming:
        if is_dummy:
            if self._is_dsv4:
                gpu_ms, comm_ms, kv_ms = self.lut.predict_dsv4_step(
                    padded_rows=max(1, self._tp),
                    num_seqs=0,
                    num_q_tokens=0,
                    max_context_len=0,
                    phase=3,
                    mode=0 if self._decode_graph_mode != "none" else 2,
                    plan=1,
                )
                oop = int(self.lut.last_out_of_profile)
            else:
                gpu_ms, comm_ms, kv_ms = self.lut.predict_standard_step(
                    num_tokens=1,
                    batch_size=1,
                    kv_cache_size=0,
                    is_prefill=False,
                    cuda_graph=self._decode_graph_mode != "none",
                )
                oop = int(self.lut.last_out_of_profile)
            adj_ms = self.oop_accumulator.record(gpu_ms, bool(oop), reason="dummy_step")
            return StepTiming(
                gpu_step_ms=adj_ms,
                comm_ms=comm_ms,
                kv_transfer_ms=kv_ms,
                out_of_profile=bool(oop),
                num_seqs=0,
                total_tokens=0,
                is_dummy=True,
            )

        num_sched = scheduler_output.num_scheduled_tokens
        total_toks = int(scheduler_output.total_num_scheduled_tokens)
        kv_meta_early = scheduler_output.kv_connector_metadata
        kv_ms_early = 0.0
        if kv_meta_early is not None and self.kv_connector is not None:
            kv_ms_early = self.kv_connector.schedule_step_transfers(
                kv_meta_early,
                now_ms=self.virtual_time_ms,
                supervisor_callback=self._nixl_schedule_cb,
            )
        if total_toks == 0 or not num_sched:
            return StepTiming(0.0, 0.0, kv_ms_early, False, 0, 0, False)

        num_seqs = len(num_sched)
        any_prefill = False
        max_c_before = 0
        max_prefill_c_before = 0
        sum_c_before = 0
        selected_logits_rows = 0
        req_prompt_lens = self._req_prompt_lens
        req_computed = self._req_computed

        for rid, q_toks in num_sched.items():
            c_before = req_computed.get(rid, 0)
            p_len = req_prompt_lens.get(rid, 0)
            if c_before > max_c_before:
                max_c_before = c_before
            sum_c_before += c_before
            if q_toks > 1 or c_before < p_len:
                any_prefill = True
                if c_before > max_prefill_c_before:
                    max_prefill_c_before = c_before
            if (c_before + q_toks) >= p_len:
                selected_logits_rows += 1

        # Determine CUDA graph mode & padded rows
        if self._decode_graph_mode == "none":
            padded_rows = total_toks
            use_graph = False
            mode_id = 2  # NONE
        elif any_prefill:
            if self._decode_graph_mode == "full_and_piecewise":
                padded_rows, use_graph = self._pad_graph_size(total_toks)
                mode_id = 1 if use_graph else 2
            elif self._decode_graph_mode == "piecewise":
                padded_rows, use_graph = self._pad_graph_size(total_toks)
                mode_id = 1 if use_graph else 2
            else:
                padded_rows = total_toks
                use_graph = False
                mode_id = 2  # NONE
        else:
            padded_rows, use_graph = self._pad_graph_size(total_toks)
            if self._decode_graph_mode in ("full_decode_only", "full_and_piecewise"):
                mode_id = 0 if use_graph else 2
            else:
                mode_id = 1 if use_graph else 2

        straggler_ratio = 1.0
        if self._is_dsv4:
            phase = 2 if any_prefill else 0
            if not any_prefill and self._tp > 1 and (padded_rows % self._tp != 0 or padded_rows < self._tp):
                padded_rows = max(self._tp, ((padded_rows + self._tp - 1) // self._tp) * self._tp)
            plan_id = 0 if phase == 2 else 1
            zero_blocks = len(scheduler_output.new_block_ids_to_zero) if scheduler_output.new_block_ids_to_zero else 0
            gpu_ms, comm_ms, kv_ms = self.lut.predict_dsv4_step(
                padded_rows=padded_rows,
                num_seqs=num_seqs,
                num_q_tokens=total_toks,
                max_context_len=max_c_before,
                phase=phase,
                mode=mode_id,
                plan=plan_id,
                selected_logits_rows=selected_logits_rows,
                cache_zero_blocks=zero_blocks,
            )
            oop = int(self.lut.last_out_of_profile)
            if self.cfg.moe_routing_config.policy != "balanced":
                moe_sample = self.ghost_realizer.sample_moe_routing(
                    padded_rows, self.step_idx, 0
                )
                straggler_ratio = moe_sample.straggler_ratio
                # Apply straggler skew conservatively to compute portion
                if straggler_ratio > 1.0:
                    compute_part = max(0.0, gpu_ms - comm_ms)
                    skew_scale = 1.0 + 0.15 * (straggler_ratio - 1.0)
                    gpu_ms = compute_part * skew_scale + comm_ms
        else:
            # Standard dense / MoE .flut path:
            # In Frontier's v0.10.2 attention.csv, mixed prefill+decode batches record
            # `kv_cache_size` for the prefill sequence(s) (0 on cold prefill), not the
            # concurrent decode sequence's context length.
            if any_prefill:
                kv_ctx = max_prefill_c_before
            elif self.cfg.use_mean_decode_context:
                kv_ctx = int(round(sum_c_before / max(1, num_seqs)))
            else:
                kv_ctx = max_c_before
            total_routed = 0.0
            n_exp_dev = 0.0
            if self._is_moe:
                moe_sample = self.ghost_realizer.sample_moe_routing(
                    padded_rows, self.step_idx, 0
                )
                total_routed = float(moe_sample.total_routed_tokens)
                n_exp_dev = float(max(1, self._num_experts // max(1, self._ep)))
                straggler_ratio = moe_sample.straggler_ratio
            gpu_ms, comm_ms, kv_ms = self.lut.predict_standard_step(
                num_tokens=padded_rows,
                batch_size=num_seqs,
                kv_cache_size=kv_ctx,
                is_prefill=any_prefill,
                cuda_graph=use_graph,
                total_routed_tokens=total_routed,
                num_experts_per_device=n_exp_dev,
            )
            oop = int(self.lut.last_out_of_profile)
            if self._is_moe and straggler_ratio > 1.0:
                gpu_ms = gpu_ms * (1.0 + 0.15 * (straggler_ratio - 1.0))

        # Include KV connector metadata transfer time already scheduled above
        kv_ms += kv_ms_early

        reason = f"{'prefill' if any_prefill else 'decode'}_tok{padded_rows}_ctx{max_c_before}" if oop else ""
        adj_gpu_ms = self.oop_accumulator.record(gpu_ms, bool(oop), reason=reason)
        worker_host_ms = 0.0
        if self._worker_overhead is not None:
            h_ms, s_ms = self._worker_overhead.lookup_split_ms(
                is_prefill=any_prefill,
                batch_size=num_seqs,
                num_tokens=total_toks,
            )
            if self.cfg.async_host_overlap:
                worker_host_ms = h_ms
                adj_gpu_ms += s_ms
            else:
                adj_gpu_ms += h_ms + s_ms
        return StepTiming(
            gpu_step_ms=adj_gpu_ms,
            comm_ms=comm_ms,
            kv_transfer_ms=kv_ms,
            out_of_profile=bool(oop),
            num_seqs=num_seqs,
            total_tokens=total_toks,
            is_dummy=False,
            moe_straggler_ratio=straggler_ratio,
            worker_host_ms=worker_host_ms,
        )

    def _sync_worker_state(self, scheduler_output: SchedulerOutput) -> None:
        req_prompt = self._req_prompt_lens
        req_comp = self._req_computed
        req_dec = self._req_is_decode

        finished = scheduler_output.finished_req_ids
        if finished:
            for rid in finished:
                req_prompt.pop(rid, None)
                req_comp.pop(rid, None)
                req_dec.pop(rid, None)
                self.ghost_realizer.release_request(rid)

        preempted = scheduler_output.preempted_req_ids
        if preempted:
            for rid in preempted:
                if rid in req_comp:
                    req_comp[rid] = 0
                if rid in req_dec:
                    req_dec[rid] = False

        for nr in scheduler_output.scheduled_new_reqs:
            rid = nr.req_id
            p_len = len(nr.prompt_token_ids) if nr.prompt_token_ids is not None else 0
            req_prompt[rid] = p_len
            req_comp[rid] = int(nr.num_computed_tokens)
            req_dec[rid] = req_comp[rid] >= p_len

        cached = scheduler_output.scheduled_cached_reqs
        if cached.req_ids:
            c_rids = cached.req_ids
            c_comp = cached.num_computed_tokens
            for i in range(len(c_rids)):
                rid = c_rids[i]
                c = int(c_comp[i])
                req_comp[rid] = c
                if c >= req_prompt.get(rid, 0):
                    req_dec[rid] = True

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        non_block: bool = False,
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        """Validate invariants, price step via .flut, and materialize 4-op output."""
        if self.invariant_checker is not None:
            self.invariant_checker.verify_step(scheduler_output)

        self._sync_worker_state(scheduler_output)
        timing = self._price_step(scheduler_output, is_dummy=False)
        self.last_step_timing = timing
        self.total_steps += 1

        # Drain any step-boundary KV connector completions
        kv_out: Optional[KVConnectorOutput] = None
        if self.kv_connector is not None and self.kv_connector.has_completed_pending():
            sent, recvd = self.kv_connector.get_finished(scheduler_output.finished_req_ids)
            if sent or recvd:
                kv_out = KVConnectorOutput(
                    finished_sending=sent,
                    finished_recving=recvd,
                )

        num_sched = scheduler_output.num_scheduled_tokens
        if not num_sched:
            out = ModelRunnerOutput.with_kv_conn_output_only(kv_out)
            self.last_model_output = out
            self.step_idx += 1
            return _make_resolved_future(out) if non_block else out

        req_ids = list(num_sched.keys())
        req_id_to_index = {rid: i for i, rid in enumerate(req_ids)}
        spec_dict = scheduler_output.scheduled_spec_decode_tokens
        req_prompt = self._req_prompt_lens
        req_comp = self._req_computed
        gr = self.ghost_realizer
        step_i = self.step_idx

        sampled_token_ids: List[List[int]] = []
        for rid in req_ids:
            q_toks = num_sched[rid]
            c_before = req_comp.get(rid, 0)
            c_after = c_before + q_toks
            req_comp[rid] = c_after
            n_draft = len(spec_dict[rid]) if (spec_dict and rid in spec_dict) else 0
            toks = gr.realize_tokens(
                rid,
                computed_after=c_after,
                prompt_len=req_prompt.get(rid, 0),
                num_draft_tokens=n_draft,
                step_idx=step_i,
            )
            sampled_token_ids.append(toks)
            # If spec decode rejected tokens, rollback local computed counter in sync
            # with vLLM's Scheduler.update_from_output!
            if n_draft > 0 and toks:
                n_acc = max(len(toks) - 1, 0)
                n_rej = n_draft - n_acc
                if n_rej > 0:
                    req_comp[rid] = max(0, req_comp[rid] - n_rej)

        # Prepare next step's draft tokens if speculative decoding is active
        if self.cfg.spec_decode_config.enabled and self.cfg.spec_decode_config.num_spec_tokens > 0:
            gr.prepare_draft_tokens(req_ids, self.cfg.spec_decode_config.num_spec_tokens)

        out = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index=req_id_to_index,
            sampled_token_ids=sampled_token_ids,
            kv_connector_output=kv_out,
        )
        self.last_model_output = out
        self.step_idx += 1
        return _make_resolved_future(out) if non_block else out

    def sample_tokens(
        self,
        grammar_output: Any,
        non_block: bool = False,
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        out = self.last_model_output
        return _make_resolved_future(out) if non_block else out

    def execute_dummy_batch(self) -> None:
        timing = self._price_step(SchedulerOutput.make_empty(), is_dummy=True)
        self.last_step_timing = timing
        self.total_dummy_steps += 1
        self.step_idx += 1

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.ghost_realizer.take_draft_token_ids()  # type: ignore[return-value]


def _get_offline_model_dir(frontier_model_json: Path) -> str:
    key = str(frontier_model_json.resolve())
    cached = _MODEL_DIR_CACHE.get(key)
    if cached and Path(cached, "config.json").is_file():
        return cached
    raw = json.loads(frontier_model_json.read_text())
    # Ensure HuggingFace config compatibility for standard Frontier model JSONs
    if "model_type" not in raw:
        name_low = frontier_model_json.stem.lower()
        if "llama" in name_low:
            raw["model_type"] = "llama"
            raw.setdefault("architectures", ["LlamaForCausalLM"])
        elif "qwen3" in name_low:
            raw["model_type"] = "qwen3_moe"
            raw.setdefault("architectures", ["Qwen3MoeForCausalLM"])
        elif "deepseek" in name_low:
            raw["model_type"] = "deepseek_v4"
            raw.setdefault("architectures", ["DeepseekV4ForCausalLM"])
    raw.setdefault("architectures", ["LlamaForCausalLM"])
    td = tempfile.mkdtemp(prefix="ff_model_")
    Path(td, "config.json").write_text(json.dumps(raw))
    _MODEL_DIR_CACHE[key] = td
    return td


def build_vllm_config_for_ghost(
    frontier_model_name: str,
    *,
    frontier_root: str | Path | None = None,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    max_num_batched_tokens: int = 4096,
    block_size: int = 16,
    enable_chunked_prefill: bool = False,
    enable_prefix_caching: bool = False,
    dtype: str = "float16",
    tp: int = 1,
    dp: int = 1,
    enable_expert_parallel: bool = False,
    kv_transfer_config: Any = None,
    speculative_config: Any = None,
    gpu_memory_utilization: float = 0.90,
    disable_hybrid_kv_cache_manager: bool = True,
) -> VllmConfig:
    """Build an offline VllmConfig wired to FrontierFlashPlatform & FrontierGhostExecutor."""
    activate_frontier_flash_platform()
    if kv_transfer_config is not None:
        register_ghost_kv_connector()

    root = Path(frontier_root) if frontier_root else _default_frontier_root()
    models_dir = root / "data" / "config" / "models"
    fname = frontier_model_name.replace("/", "__") + ".json"
    cfg_path = models_dir / fname
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Frontier model config not found: {cfg_path}")

    model_dir = _get_offline_model_dir(cfg_path)
    model_cfg = ModelConfig(
        model=model_dir,
        skip_tokenizer_init=True,
        dtype=dtype,
        max_model_len=max_model_len,
    )
    cache_cfg = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=enable_prefix_caching,
        cache_dtype="auto",
    )
    sched_cfg = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=enable_chunked_prefill,
        is_encoder_decoder=bool(model_cfg.is_encoder_decoder),
        async_scheduling=False,
        disable_hybrid_kv_cache_manager=disable_hybrid_kv_cache_manager,
    )
    parallel_cfg = ParallelConfig(
        tensor_parallel_size=tp,
        pipeline_parallel_size=1,
        data_parallel_size=dp,
        enable_expert_parallel=enable_expert_parallel,
        distributed_executor_backend=FrontierGhostExecutor,
    )
    load_cfg = LoadConfig(load_format="dummy")
    device_cfg = DeviceConfig(device="cpu")
    comp_cfg = CompilationConfig(mode=CompilationMode.NONE)

    vllm_cfg = VllmConfig(
        model_config=model_cfg,
        cache_config=cache_cfg,
        parallel_config=parallel_cfg,
        scheduler_config=sched_cfg,
        device_config=device_cfg,
        load_config=load_cfg,
        compilation_config=comp_cfg,
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
    )
    # Force our executor class directly (vLLM may normalize string names)
    vllm_cfg.parallel_config.distributed_executor_backend = FrontierGhostExecutor
    vllm_cfg.scheduler_config.async_scheduling = False
    return vllm_cfg

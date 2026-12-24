"""FrontierFlashForkServer: warm-template os.fork() RSI evaluation harness.

Boots ONE single-threaded parent daemon (`Threads: 1`, `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`) that imports `torch`/`vllm` once (~5.25s), `mmap`s the
`.flut` hardware table read-only, and preloads workload traces.

Each RSI candidate is evaluated inside an isolated `os.fork()` child (< 5 ms spawn):
  - Hot-reloads mutated `vllm/v1/core/` Python modules from the candidate's
    scratch path via `importlib` (topological closure) without polluting parent.
  - Runs the native virtual-time benchmark (`enable_wave_folding=False` by default!).
  - Writes fixed-size metrics to a `MAP_SHARED` anonymous result slot.
  - Exits cleanly via `os._exit(0)`.
"""

from __future__ import annotations

import errno
import importlib
import importlib.util
import mmap
import os
import signal
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from frontier.flash.clock_supervisor import (
    CPUWatchdogTimeoutError,
    HostCPUTimer,
    SimulationResult,
    VirtualClockSupervisor,
    WorkloadRequest,
    _deterministic_prompt_tokens,
    load_frontier_trace,
)
from frontier.flash.crn import CRNStreamManager
from frontier.flash.ghost_executor import (
    FrontierGhostExecutor,
    GhostExecutorConfig,
    build_vllm_config_for_ghost,
    ghost_executor_context,
)
from frontier.flash.ghost_kv_connector import GhostKVTransferPricing
from frontier.flash.ghost_realizer import (
    MoERoutingConfig,
    SpecDecodeConfig,
    StoppingHazardConfig,
)
from frontier.flash.invariants import KVInvariantViolationError, OOPMode
from frontier.flash.lut_evaluator import FrontierFlashLUT, OutOfProfileError


# Status codes written into the MAP_SHARED binary result slot
STATUS_OK = 0
STATUS_WATCHDOG_TIMEOUT = 1
STATUS_KV_INVARIANT_VIOLATION = 2
STATUS_OUT_OF_PROFILE = 3
STATUS_PATCH_ERROR = 4
STATUS_RUNTIME_ERROR = 5

STATUS_NAMES: Dict[int, str] = {
    STATUS_OK: "OK",
    STATUS_WATCHDOG_TIMEOUT: "WATCHDOG_TIMEOUT",
    STATUS_KV_INVARIANT_VIOLATION: "KV_INVARIANT_VIOLATION",
    STATUS_OUT_OF_PROFILE: "OUT_OF_PROFILE",
    STATUS_PATCH_ERROR: "PATCH_ERROR",
    STATUS_RUNTIME_ERROR: "RUNTIME_ERROR",
}

_SLOT_MAGIC = 0x46465253  # b"FFRS"
_ERR_MAX_BYTES = 256
# magic(I), status(i), ttft_p50, ttft_p99, tpot_p50, tpot_p99,
# throughput_rps, token_throughput_tps, e2e_mean_ms, e2e_p99_ms,
# host_cpu_ms, oop_fraction, sim_wallclock_s, spawn_ms,
# kv_peak_blocks(q), total_steps(q), total_folded_steps(q), error(256s)
_SLOT_STRUCT = struct.Struct(f"<Ii12d3q{_ERR_MAX_BYTES}s")
_SLOT_SIZE = (_SLOT_STRUCT.size + 63) & ~63  # cache-line aligned (392 -> 448 B)


def enforce_single_threaded_env() -> None:
    """Force single-threaded BLAS/OpenMP/PyTorch env before importing torch/vllm."""
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[var] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def get_process_thread_count() -> int:
    """Return exact OS thread count for the current process."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return threading.active_count()


# Topological dependency graph for vllm.v1.core modules.
# If an upstream module is patched, downstream modules that bind classes via
# `from ... import ...` must be reloaded so they reference the new class object.
_VLLM_CORE_RELOAD_ORDER: Tuple[str, ...] = (
    "vllm.v1.core.kv_cache_utils",
    "vllm.v1.core.block_pool",
    "vllm.v1.core.single_type_kv_cache_manager",
    "vllm.v1.core.kv_cache_coordinator",
    "vllm.v1.core.kv_cache_manager",
    "vllm.v1.core.sched.request_queue",
    "vllm.v1.core.sched.utils",
    "vllm.v1.core.sched.output",
    "vllm.v1.core.sched.scheduler",
    "vllm.v1.core.sched.async_scheduler",
)

_VLLM_CORE_DEPENDENTS: Dict[str, Tuple[str, ...]] = {
    "vllm.v1.core.kv_cache_utils": (
        "vllm.v1.core.block_pool",
        "vllm.v1.core.single_type_kv_cache_manager",
        "vllm.v1.core.kv_cache_coordinator",
        "vllm.v1.core.kv_cache_manager",
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.block_pool": (
        "vllm.v1.core.single_type_kv_cache_manager",
        "vllm.v1.core.kv_cache_coordinator",
        "vllm.v1.core.kv_cache_manager",
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.single_type_kv_cache_manager": (
        "vllm.v1.core.kv_cache_coordinator",
        "vllm.v1.core.kv_cache_manager",
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.kv_cache_coordinator": (
        "vllm.v1.core.kv_cache_manager",
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.kv_cache_manager": (
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.sched.request_queue": (
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.sched.utils": (
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.sched.output": (
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.core.sched.async_scheduler",
    ),
    "vllm.v1.core.sched.scheduler": (
        "vllm.v1.core.sched.async_scheduler",
    ),
}


def _discover_patch_dir_overrides(patch_dir: Path) -> Dict[str, Path]:
    """Map mutated `.py` files under `patch_dir/vllm/...` to module names."""
    if not patch_dir.is_dir():
        raise FileNotFoundError(f"patch_dir does not exist: {patch_dir}")
    overrides: Dict[str, Path] = {}
    vllm_root = patch_dir / "vllm"
    search_roots: List[Tuple[Path, str]] = []
    if vllm_root.is_dir():
        search_roots.append((vllm_root, "vllm"))
    else:
        # Allow pointing directly at a directory containing `core/...` or flat files.
        raise FileNotFoundError(
            f"Expected 'vllm/' package hierarchy under patch_dir={patch_dir}"
        )
    for root, prefix in search_roots:
        for py_file in sorted(root.rglob("*.py")):
            rel = py_file.relative_to(root)
            if rel.name == "__init__.py":
                parts = list(rel.parts[:-1])
            else:
                parts = list(rel.parts[:-1]) + [rel.stem]
            mod_name = ".".join([prefix] + parts) if parts else prefix
            overrides[mod_name] = py_file
    return overrides


def _load_module_from_path(mod_name: str, file_path: Path) -> Any:
    if not file_path.is_file():
        raise FileNotFoundError(f"Override file not found for {mod_name}: {file_path}")
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    if "." in mod_name:
        parent_name, attr = mod_name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, attr, mod)
    return mod


def reload_vllm_core_modules(
    *,
    patch_dir: Optional[str | Path] = None,
    module_overrides: Optional[Dict[str, str | Path]] = None,
) -> List[str]:
    """Hot-reload mutated `vllm/v1/core/` modules and their dependents via importlib.

    Intended to be called inside a forked child process so the warm parent's
    `sys.modules` remains completely untouched.
    """
    overrides: Dict[str, Path] = {}
    if patch_dir is not None:
        overrides.update(_discover_patch_dir_overrides(Path(patch_dir)))
    if module_overrides:
        for name, path in module_overrides.items():
            overrides[str(name)] = Path(path)

    if not overrides:
        return []

    importlib.invalidate_caches()

    # Compute transitive closure of downstream vllm.v1.core dependents.
    to_reload: set[str] = set(overrides.keys())
    changed = True
    while changed:
        changed = False
        for mod_name in list(to_reload):
            for dep in _VLLM_CORE_DEPENDENTS.get(mod_name, ()):
                if dep not in to_reload and dep in sys.modules:
                    to_reload.add(dep)
                    changed = True

    ordered: List[str] = [m for m in _VLLM_CORE_RELOAD_ORDER if m in to_reload]
    ordered.extend(sorted(m for m in to_reload if m not in ordered))

    reloaded: List[str] = []
    for mod_name in ordered:
        if mod_name in overrides:
            _load_module_from_path(mod_name, overrides[mod_name])
        else:
            mod = sys.modules.get(mod_name)
            if mod is None:
                importlib.import_module(mod_name)
            else:
                importlib.reload(mod)
        reloaded.append(mod_name)

    # Keep EngineCore's module-level binding and spec registry in sync if
    # single_type_kv_cache_manager was reloaded.
    if "vllm.v1.core.single_type_kv_cache_manager" in reloaded:
        reg_mod = sys.modules.get("vllm.v1.kv_cache_spec_registry")
        if reg_mod is not None and hasattr(reg_mod, "_REGISTRY_KVCACHESPEC_LIST"):
            reg_mod._REGISTRY_KVCACHESPEC_LIST.clear()
        core_mod = sys.modules.get("vllm.v1.engine.core")
        st_mod = sys.modules.get("vllm.v1.core.single_type_kv_cache_manager")
        if core_mod is not None and st_mod is not None and hasattr(st_mod, "register_all_kvcache_specs"):
            core_mod.register_all_kvcache_specs = st_mod.register_all_kvcache_specs

    return reloaded


@dataclass
class CandidateSpec:
    """Specification for a single RSI candidate evaluation inside a forked child."""

    candidate_id: str
    patch_dir: Optional[str | Path] = None
    module_overrides: Optional[Dict[str, str | Path]] = None
    vllm_config_overrides: Dict[str, Any] = field(default_factory=dict)
    executor_config_overrides: Dict[str, Any] = field(default_factory=dict)
    supervisor_overrides: Dict[str, Any] = field(default_factory=dict)
    trace_name: Optional[str] = None
    crn_seed: Optional[int] = None


@dataclass(slots=True)
class CandidateResult:
    """Structured metrics returned from a candidate's MAP_SHARED result slot."""

    candidate_id: str
    ttft_p50: float
    ttft_p99: float
    tpot_p50: float
    tpot_p99: float
    throughput: float
    token_throughput_tps: float
    e2e_mean_ms: float
    e2e_p99_ms: float
    host_cpu_ms: float
    oop_fraction: float
    kv_peak_blocks: int
    total_steps: int
    total_folded_steps: int
    spawn_ms: float
    sim_wallclock_s: float
    wallclock_ms: float
    status: str
    error: str = ""
    parent_fork_ms: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "ttft_p50": self.ttft_p50,
            "ttft_p99": self.ttft_p99,
            "tpot_p50": self.tpot_p50,
            "tpot_p99": self.tpot_p99,
            "throughput": self.throughput,
            "token_throughput_tps": self.token_throughput_tps,
            "e2e_mean_ms": self.e2e_mean_ms,
            "e2e_p99_ms": self.e2e_p99_ms,
            "host_cpu_ms": self.host_cpu_ms,
            "oop_fraction": self.oop_fraction,
            "kv_peak_blocks": self.kv_peak_blocks,
            "total_steps": self.total_steps,
            "total_folded_steps": self.total_folded_steps,
            "parent_fork_ms": self.parent_fork_ms,
            "spawn_ms": self.spawn_ms,
            "sim_wallclock_s": self.sim_wallclock_s,
            "wallclock_ms": self.wallclock_ms,
            "status": self.status,
            "error": self.error,
        }


def _pack_slot(
    buf: mmap.mmap,
    slot_idx: int,
    *,
    status_code: int,
    ttft_p50: float = 0.0,
    ttft_p99: float = 0.0,
    tpot_p50: float = 0.0,
    tpot_p99: float = 0.0,
    throughput_rps: float = 0.0,
    token_throughput_tps: float = 0.0,
    e2e_mean_ms: float = 0.0,
    e2e_p99_ms: float = 0.0,
    host_cpu_ms: float = 0.0,
    oop_fraction: float = 0.0,
    sim_wallclock_s: float = 0.0,
    spawn_ms: float = 0.0,
    kv_peak_blocks: int = 0,
    total_steps: int = 0,
    total_folded_steps: int = 0,
    error: str = "",
) -> None:
    err_bytes = error.encode("utf-8", errors="replace")[:_ERR_MAX_BYTES]
    packed = _SLOT_STRUCT.pack(
        _SLOT_MAGIC,
        int(status_code),
        float(ttft_p50),
        float(ttft_p99),
        float(tpot_p50),
        float(tpot_p99),
        float(throughput_rps),
        float(token_throughput_tps),
        float(e2e_mean_ms),
        float(e2e_p99_ms),
        float(host_cpu_ms),
        float(oop_fraction),
        float(sim_wallclock_s),
        float(spawn_ms),
        int(kv_peak_blocks),
        int(total_steps),
        int(total_folded_steps),
        err_bytes,
    )
    off = slot_idx * _SLOT_SIZE
    buf[off : off + _SLOT_STRUCT.size] = packed


def _unpack_slot(
    buf: mmap.mmap,
    slot_idx: int,
    candidate_id: str,
    wallclock_ms: float,
    wait_status: int,
    parent_fork_ms: float = 0.0,
) -> CandidateResult:
    off = slot_idx * _SLOT_SIZE
    vals = _SLOT_STRUCT.unpack(buf[off : off + _SLOT_STRUCT.size])
    magic = vals[0]
    if magic != _SLOT_MAGIC:
        if os.WIFSIGNALED(wait_status):
            sig = os.WTERMSIG(wait_status)
            err = f"Child terminated by signal {sig}"
        elif os.WIFEXITED(wait_status):
            err = f"Child exited with code {os.WEXITSTATUS(wait_status)} without writing result slot"
        else:
            err = f"Child did not populate result slot (wait_status={wait_status})"
        return CandidateResult(
            candidate_id=candidate_id,
            ttft_p50=0.0, ttft_p99=0.0, tpot_p50=0.0, tpot_p99=0.0,
            throughput=0.0, token_throughput_tps=0.0,
            e2e_mean_ms=0.0, e2e_p99_ms=0.0,
            host_cpu_ms=0.0, oop_fraction=0.0,
            kv_peak_blocks=0, total_steps=0, total_folded_steps=0,
            spawn_ms=0.0, sim_wallclock_s=0.0, wallclock_ms=wallclock_ms,
            status="CRASHED", error=err, parent_fork_ms=parent_fork_ms,
        )

    status_code = vals[1]
    err = vals[17].rstrip(b"\x00").decode("utf-8", errors="replace")
    return CandidateResult(
        candidate_id=candidate_id,
        ttft_p50=vals[2],
        ttft_p99=vals[3],
        tpot_p50=vals[4],
        tpot_p99=vals[5],
        throughput=vals[6],
        token_throughput_tps=vals[7],
        e2e_mean_ms=vals[8],
        e2e_p99_ms=vals[9],
        host_cpu_ms=vals[10],
        oop_fraction=vals[11],
        kv_peak_blocks=vals[14],
        total_steps=vals[15],
        total_folded_steps=vals[16],
        spawn_ms=vals[13],
        sim_wallclock_s=vals[12],
        wallclock_ms=wallclock_ms,
        status=STATUS_NAMES.get(status_code, f"UNKNOWN_{status_code}"),
        error=err,
        parent_fork_ms=parent_fork_ms,
    )


class FrontierFlashForkServer:
    """Single-threaded warm-template daemon for high-throughput RSI evaluation."""

    def __init__(
        self,
        *,
        flut_path: str | Path,
        frontier_model_name: str,
        trace_path: Optional[str | Path] = None,
        requests: Optional[Sequence[WorkloadRequest]] = None,
        traces: Optional[Dict[str, Sequence[WorkloadRequest]]] = None,
        trace_loader_kwargs: Optional[Dict[str, Any]] = None,
        vllm_config_kwargs: Optional[Dict[str, Any]] = None,
        executor_config_kwargs: Optional[Dict[str, Any]] = None,
        crn_seed: int = 42,
        watchdog_ms: float = 50.0,
        charge_host_cpu: bool = True,
        oop_mode: OOPMode = "warn",
        oop_penalty_multiplier: float = 1.25,
        max_oop_fraction: Optional[float] = None,
        check_kv_invariants: bool = True,
        enable_wave_folding: bool = False,
        max_fold_k: int = 256,
        async_host_overlap: bool = False,
        max_workers: Optional[int] = None,
        stopping_config: Optional[StoppingHazardConfig] = None,
        spec_decode_config: Optional[SpecDecodeConfig] = None,
        moe_routing_config: Optional[MoERoutingConfig] = None,
        kv_transfer_pricing: Optional[GhostKVTransferPricing] = None,
    ) -> None:
        self.flut_path = Path(flut_path)
        self.frontier_model_name = str(frontier_model_name)
        self._trace_path = Path(trace_path) if trace_path is not None else None
        self._raw_requests = list(requests) if requests is not None else None
        self._raw_traces = {k: list(v) for k, v in traces.items()} if traces else {}
        self._trace_loader_kwargs = dict(trace_loader_kwargs or {})

        self.vllm_config_kwargs: Dict[str, Any] = dict(vllm_config_kwargs or {})
        self.executor_config_kwargs: Dict[str, Any] = dict(executor_config_kwargs or {})
        self.crn_seed = int(crn_seed)
        self.watchdog_ms = float(watchdog_ms)
        self.charge_host_cpu = bool(charge_host_cpu)
        self.oop_mode: OOPMode = oop_mode
        self.oop_penalty_multiplier = float(oop_penalty_multiplier)
        self.max_oop_fraction = max_oop_fraction
        self.check_kv_invariants = bool(check_kv_invariants)
        # Mandatory RSI safety invariant: strictly OFF (K=1) by default!
        self.enable_wave_folding = bool(enable_wave_folding)
        self.max_fold_k = int(max_fold_k)
        self.async_host_overlap = bool(async_host_overlap)
        self.max_workers = max(1, int(max_workers or (os.cpu_count() or 1)))
        self.stopping_config = stopping_config or StoppingHazardConfig()
        self.spec_decode_config = spec_decode_config or SpecDecodeConfig()
        self.moe_routing_config = moe_routing_config or MoERoutingConfig()
        self.kv_transfer_pricing = kv_transfer_pricing or GhostKVTransferPricing()

        self._started = False
        self._lut: Optional[FrontierFlashLUT] = None
        self._engine_core_cls: Any = None
        self._traces: Dict[str, List[WorkloadRequest]] = {}
        self._default_trace_name: str = "default"
        self.parent_threads: int = 0
        self.boot_time_s: float = 0.0

    def _preload_prompt_tokens(
        self, reqs: Sequence[WorkloadRequest], *, unique_per_req: bool
    ) -> List[WorkloadRequest]:
        crn = CRNStreamManager(master_seed=self.crn_seed)
        vocab = 32000
        if self._lut is not None:
            rf = self._lut.manifest.get("roofline_params", {})
            vocab = int(self._lut.manifest.get("vocab_size", rf.get("vocab_size", 32000)))
        out: List[WorkloadRequest] = []
        for wr in reqs:
            if wr.prompt_token_ids is not None:
                out.append(wr)
            else:
                p_ids = _deterministic_prompt_tokens(
                    crn, wr.request_id, wr.prompt_tokens, vocab, unique_per_req=unique_per_req
                )
                out.append(
                    WorkloadRequest(
                        request_id=wr.request_id,
                        arrival_s=wr.arrival_s,
                        prompt_tokens=wr.prompt_tokens,
                        output_tokens=wr.output_tokens,
                        prompt_token_ids=p_ids,
                        ignore_eos=wr.ignore_eos,
                        kv_transfer_params=wr.kv_transfer_params,
                    )
                )
        return out

    def start(self) -> "FrontierFlashForkServer":
        """Boot the warm single-threaded template process once."""
        if self._started:
            return self
        t0 = time.perf_counter()
        enforce_single_threaded_env()

        import torch
        try:
            torch.set_num_threads(1)
        except RuntimeError:
            pass
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        # Import vLLM + EngineCore once in the parent daemon.
        from frontier.flash.platform import activate_frontier_flash_platform

        activate_frontier_flash_platform()
        from vllm.v1.engine.core import EngineCore

        self._engine_core_cls = EngineCore

        # mmap the .flut hardware archive read-only (shared zero-copy across forks).
        self._lut = FrontierFlashLUT.load(self.flut_path, strict=False)

        # Warm the offline HuggingFace config dir and Frontier KV resolver once
        # so forked children skip ~300 ms of redundant lazy imports and disk I/O.
        from frontier.flash.ghost_executor import _resolve_kv_bytes_from_frontier

        _ = build_vllm_config_for_ghost(
            self.frontier_model_name, **self.vllm_config_kwargs
        )
        manifest = self._lut.manifest
        _resolve_kv_bytes_from_frontier(
            self.frontier_model_name,
            block_size=int(self.vllm_config_kwargs.get("block_size", manifest.get("block_size", 16))),
            tp=int(manifest.get("tp", self.vllm_config_kwargs.get("tp", 1))),
            dp=int(manifest.get("dp", self.vllm_config_kwargs.get("dp", 1))),
            ep=int(manifest.get("ep", 1)),
            device=str(manifest.get("device", "h200")),
            kv_cache_dtype=str(self.executor_config_kwargs.get("kv_cache_dtype", "auto")),
        )
        import gc
        gc.collect()
        gc.freeze()

        # Preload workload trace(s) and deterministic prompt token IDs in parent RAM.
        prefix_on = bool(self.vllm_config_kwargs.get("enable_prefix_caching", False))
        if self._raw_traces:
            for name, rlist in self._raw_traces.items():
                self._traces[name] = self._preload_prompt_tokens(rlist, unique_per_req=prefix_on)
            self._default_trace_name = next(iter(self._traces.keys()))
        elif self._raw_requests is not None:
            self._traces["default"] = self._preload_prompt_tokens(
                self._raw_requests, unique_per_req=prefix_on
            )
            self._default_trace_name = "default"
        elif self._trace_path is not None:
            loaded = load_frontier_trace(self._trace_path, **self._trace_loader_kwargs)
            self._traces["default"] = self._preload_prompt_tokens(loaded, unique_per_req=prefix_on)
            self._default_trace_name = "default"
        else:
            raise ValueError("Provide one of `trace_path`, `requests`, or `traces`")

        self.parent_threads = get_process_thread_count()
        if self.parent_threads != 1:
            raise RuntimeError(
                f"FrontierFlashForkServer requires a single-threaded parent (Threads: 1), "
                f"got Threads: {self.parent_threads}"
            )
        self.boot_time_s = time.perf_counter() - t0
        self._started = True
        return self

    def close(self) -> None:
        if self._lut is not None:
            self._lut.close()
            self._lut = None
        self._started = False

    def __enter__(self) -> "FrontierFlashForkServer":
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _run_candidate_in_child(
        self,
        spec: CandidateSpec,
        buf: mmap.mmap,
        slot_idx: int,
        t_fork_ns: int,
    ) -> None:
        spawn_ms = (time.perf_counter_ns() - t_fork_ns) * 1e-6
        try:
            # Ensure fresh CRN / LUT counters in child.
            assert self._lut is not None
            self._lut.reset_stats()

            # Step 1: Hot-reload mutated vllm/v1/core/ Python modules via importlib.
            if spec.patch_dir is not None or spec.module_overrides:
                try:
                    reload_vllm_core_modules(
                        patch_dir=spec.patch_dir,
                        module_overrides=spec.module_overrides,
                    )
                except BaseException as exc:
                    _pack_slot(
                        buf,
                        slot_idx,
                        status_code=STATUS_PATCH_ERROR,
                        spawn_ms=spawn_ms,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    return

            # Step 2: Build VllmConfig & GhostExecutorConfig (applying any candidate overrides).
            vkwargs = dict(self.vllm_config_kwargs)
            if spec.vllm_config_overrides:
                vkwargs.update(spec.vllm_config_overrides)

            ek = dict(self.executor_config_kwargs)
            if spec.executor_config_overrides:
                ek.update(spec.executor_config_overrides)

            sup_ov = dict(spec.supervisor_overrides or {})
            crn_seed = int(spec.crn_seed) if spec.crn_seed is not None else self.crn_seed
            oop_mode = ek.pop("oop_mode", self.oop_mode)
            oop_mult = ek.pop("oop_penalty_multiplier", self.oop_penalty_multiplier)
            max_oop = ek.pop("max_oop_fraction", self.max_oop_fraction)
            check_kv = ek.pop("check_kv_invariants", self.check_kv_invariants)
            stopping_cfg = ek.pop("stopping_config", self.stopping_config)
            spec_cfg = ek.pop("spec_decode_config", self.spec_decode_config)
            moe_cfg = ek.pop("moe_routing_config", self.moe_routing_config)
            kv_pricing = ek.pop("kv_transfer_pricing", self.kv_transfer_pricing)
            async_overlap = ek.pop("async_host_overlap", self.async_host_overlap)
            watchdog_ms = float(sup_ov.pop("watchdog_ms", self.watchdog_ms))
            charge_cpu = bool(sup_ov.pop("charge_host_cpu", self.charge_host_cpu))
            wave_fold = bool(sup_ov.pop("enable_wave_folding", self.enable_wave_folding))
            max_fold_k = int(sup_ov.pop("max_fold_k", self.max_fold_k))

            vcfg = build_vllm_config_for_ghost(self.frontier_model_name, **vkwargs)
            # Re-bind reloaded Scheduler class explicitly in case scheduler.py was overridden.
            sched_mod = sys.modules.get("vllm.v1.core.sched.scheduler")
            if sched_mod is not None and hasattr(sched_mod, "Scheduler"):
                vcfg.scheduler_config.scheduler_cls = sched_mod.Scheduler

            gcfg = GhostExecutorConfig(
                lut=self._lut,
                crn_seed=crn_seed,
                stopping_config=stopping_cfg,
                spec_decode_config=spec_cfg,
                moe_routing_config=moe_cfg,
                oop_mode=oop_mode,
                oop_penalty_multiplier=oop_mult,
                max_oop_fraction=max_oop,
                check_kv_invariants=check_kv,
                frontier_model_name=self.frontier_model_name,
                kv_transfer_pricing=kv_pricing,
                async_host_overlap=async_overlap,
                **ek,
            )

            trace_key = spec.trace_name or self._default_trace_name
            reqs = self._traces[trace_key]
            base_prefix = bool(self.vllm_config_kwargs.get("enable_prefix_caching", False))
            cand_prefix = bool(vkwargs.get("enable_prefix_caching", False))
            if cand_prefix != base_prefix:
                # Re-generate prompt tokens matching candidate's prefix-caching setting.
                reqs = [
                    WorkloadRequest(
                        request_id=r.request_id,
                        arrival_s=r.arrival_s,
                        prompt_tokens=r.prompt_tokens,
                        output_tokens=r.output_tokens,
                        prompt_token_ids=None,
                        ignore_eos=r.ignore_eos,
                        kv_transfer_params=r.kv_transfer_params,
                    )
                    for r in reqs
                ]

            with ghost_executor_context(gcfg):
                eng = self._engine_core_cls(vcfg, FrontierGhostExecutor, log_stats=False)

            host_timer = HostCPUTimer(
                watchdog_ms=watchdog_ms,
                charge_host_cpu=charge_cpu,
            )
            sup = VirtualClockSupervisor(
                {0: eng},
                host_timer=host_timer,
                crn_seed=crn_seed,
                async_host_overlap=async_overlap,
                enable_wave_folding=wave_fold,
                max_fold_k=max_fold_k,
                **sup_ov,
            )
            res: SimulationResult = sup.run(reqs)
            s = res.summary()
            _pack_slot(
                buf,
                slot_idx,
                status_code=STATUS_OK,
                ttft_p50=float(s.get("ttft_p50_ms", 0.0)),
                ttft_p99=float(s.get("ttft_p99_ms", 0.0)),
                tpot_p50=float(s.get("tpot_p50_ms", 0.0)),
                tpot_p99=float(s.get("tpot_p99_ms", 0.0)),
                throughput_rps=float(s.get("request_throughput_rps", 0.0)),
                token_throughput_tps=float(s.get("token_throughput_tps", 0.0)),
                e2e_mean_ms=float(s.get("e2e_mean_ms", 0.0)),
                e2e_p99_ms=float(s.get("e2e_p99_ms", 0.0)),
                host_cpu_ms=float(res.total_host_cpu_ms),
                oop_fraction=float(res.out_of_profile_step_fraction),
                sim_wallclock_s=float(res.sim_wallclock_s),
                spawn_ms=spawn_ms,
                kv_peak_blocks=int(res.kv_peak_blocks),
                total_steps=int(res.total_steps),
                total_folded_steps=int(res.total_folded_steps),
                error="",
            )
        except CPUWatchdogTimeoutError as exc:
            _pack_slot(
                buf, slot_idx, status_code=STATUS_WATCHDOG_TIMEOUT,
                spawn_ms=spawn_ms, error=str(exc),
            )
        except KVInvariantViolationError as exc:
            _pack_slot(
                buf, slot_idx, status_code=STATUS_KV_INVARIANT_VIOLATION,
                spawn_ms=spawn_ms, error=str(exc),
            )
        except OutOfProfileError as exc:
            _pack_slot(
                buf, slot_idx, status_code=STATUS_OUT_OF_PROFILE,
                spawn_ms=spawn_ms, error=str(exc),
            )
        except BaseException as exc:
            _pack_slot(
                buf, slot_idx, status_code=STATUS_RUNTIME_ERROR,
                spawn_ms=spawn_ms, error=f"{type(exc).__name__}: {exc}",
            )

    def evaluate_one(self, spec: CandidateSpec) -> CandidateResult:
        return self.evaluate_batch([spec], max_workers=1)[0]

    def evaluate_batch(
        self,
        specs: Sequence[CandidateSpec],
        *,
        max_workers: Optional[int] = None,
    ) -> List[CandidateResult]:
        """Evaluate a batch of RSI candidates in parallel via `os.fork()`."""
        if not self._started:
            self.start()
        n = len(specs)
        if n == 0:
            return []

        workers = max(1, min(n, int(max_workers or self.max_workers)))
        # Ensure parent has not spawned threads before forking.
        threads = get_process_thread_count()
        if threads != 1:
            raise RuntimeError(
                f"Cannot os.fork() safely: parent process has Threads={threads} (expected 1)"
            )

        slab_size = n * _SLOT_SIZE
        shm = mmap.mmap(
            -1,
            slab_size,
            flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        results: List[Optional[CandidateResult]] = [None] * n
        in_flight: Dict[int, Tuple[int, int, float, CandidateSpec]] = {}

        sys.stdout.flush()
        sys.stderr.flush()

        def _reap_one() -> None:
            while True:
                try:
                    pid, wait_status = os.waitpid(-1, 0)
                    break
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        continue
                    raise
            t_done_ns = time.perf_counter_ns()
            meta = in_flight.pop(pid, None)
            if meta is None:
                return
            idx, t_fork_ns, parent_fork_ms, sp = meta
            wall_ms = (t_done_ns - t_fork_ns) * 1e-6
            results[idx] = _unpack_slot(
                shm, idx, sp.candidate_id, wall_ms, wait_status, parent_fork_ms=parent_fork_ms
            )

        try:
            for idx, sp in enumerate(specs):
                while len(in_flight) >= workers:
                    _reap_one()
                t_fork_ns = time.perf_counter_ns()
                pid = os.fork()
                if pid == 0:
                    # Child process: silence INFO noise, run candidate, write slot, hard-exit.
                    try:
                        import logging as _logging
                        _logging.disable(_logging.INFO)
                        self._run_candidate_in_child(sp, shm, idx, t_fork_ns)
                    finally:
                        os._exit(0)
                parent_fork_ms = (time.perf_counter_ns() - t_fork_ns) * 1e-6
                in_flight[pid] = (idx, t_fork_ns, parent_fork_ms, sp)

            while in_flight:
                _reap_one()
        finally:
            shm.close()

        return [r for r in results if r is not None]

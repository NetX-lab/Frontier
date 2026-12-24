"""Out-of-tree vLLM Platform plugin for Frontier-Flash ghost execution.

Overrides CpuPlatform limitations (no forced block_size=16 on MLA, no forced
disable of chunked prefill or prefix caching, no error on sparse attention)
and routes EngineCore execution to FrontierGhostExecutor.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch

from vllm.platforms.interface import (
    CpuArchEnum,
    DeviceCapability,
    Platform,
    PlatformEnum,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig


class FrontierFlashPlatform(Platform):
    """Virtual GPU platform executed entirely on CPU via FrontierGhostExecutor."""

    _enum = PlatformEnum.OOT
    device_name: str = os.environ.get("FRONTIER_FLASH_DEVICE_NAME", "NVIDIA H200")
    device_type: str = "cpu"
    dispatch_key: str = "CPU"
    dist_backend: str = "gloo"
    simple_compile_backend: str = "eager"

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    def is_cpu(self) -> bool:
        return True

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        pass

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return os.environ.get("FRONTIER_FLASH_DEVICE_NAME", cls.device_name)

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        # H200 Hopper (sm90) default so FP8/MLA config checks pass identically
        return DeviceCapability(9, 0)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        gb = float(os.environ.get("FRONTIER_FLASH_DEVICE_MEMORY_GB", "141.0"))
        return int(gb * (1024 ** 3))

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        return 0.0

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        pass

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        pass

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def import_kernels(cls) -> None:
        pass

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    def supports_fp8(cls) -> bool:
        return True

    @classmethod
    def fp8_dtype(cls) -> torch.dtype:
        return torch.float8_e4m3fn

    @classmethod
    def is_fp8_fnuz(cls) -> bool:
        return False

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def supports_structured_output(cls) -> bool:
        return True

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm.distributed.device_communicators.cpu_communicator.CpuCommunicator"

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: Any,
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        # Never reject sparse or MLA attention — ghost executor prices kernels via .flut.
        return "vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend"

    @classmethod
    def get_cpu_architecture(cls) -> CpuArchEnum:
        return CpuArchEnum.X86

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Preserve user scheduling/KV settings while forcing zero-VRAM CPU mode."""
        from vllm.config import CompilationMode

        if vllm_config.model_config is not None:
            vllm_config.model_config.disable_cascade_attn = True

        # Preserve user-specified block_size, enable_chunked_prefill,
        # enable_prefix_caching, kv_cache_dtype, and cudagraph_capture_sizes!
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.compilation_config.mode = CompilationMode.NONE

        parallel_config = vllm_config.parallel_config
        if parallel_config.distributed_executor_backend in ("uni", "mp", "auto", None):
            parallel_config.distributed_executor_backend = (
                "frontier.flash.ghost_executor.FrontierGhostExecutor"
            )
        if parallel_config.enable_dbo:
            parallel_config.enable_dbo = False

        if hasattr(vllm_config, "profiler_config") and vllm_config.profiler_config is not None:
            vllm_config.profiler_config.torch_profiler_dump_cuda_time_total = False

        # Ensure CPU execution device type while keeping virtual GPU memory accounting
        if vllm_config.device_config is not None:
            vllm_config.device_config.device_type = "cpu"
            vllm_config.device_config.device = torch.device("cpu")


def register_platform() -> str | None:
    """vLLM ``vllm.platform_plugins`` entry point.

    Activates only when ``FRONTIER_FLASH_PLATFORM=1`` so installing
    ``frontier-flash`` never hijacks unrelated vLLM invocations.
    """
    if os.environ.get("FRONTIER_FLASH_PLATFORM", "0") == "1":
        return "frontier.flash.platform.FrontierFlashPlatform"
    return None


def activate_frontier_flash_platform() -> FrontierFlashPlatform:
    """Idempotently activate FrontierFlashPlatform in the current process."""
    import vllm.platforms as vp

    if isinstance(vp.current_platform, FrontierFlashPlatform):
        return vp.current_platform
    inst = FrontierFlashPlatform()
    vp.current_platform = inst
    return inst

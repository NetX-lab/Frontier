"""Custom normalization layers for profiling."""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from frontier.profiling.common.cuda_timer import CudaTimer
from frontier.profiling.vllm_adapters import (
    get_active_vllm_op_adapter,
    validate_supported_vllm_version,
)


class RMSNorm(nn.Module):
    """Root mean square normalization.

    Computes x -> w * x / sqrt(E[x^2] + eps) where w is the learned weight.
    Refer to https://arxiv.org/abs/1910.07467
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        norm_name: Optional[str] = None,
        layer_id: Optional[int] = None,
        vllm_version: Optional[str] = None,
    ) -> None:
        super().__init__()
        adapter = get_active_vllm_op_adapter(vllm_version)
        self._impl = None
        self._rms_norm_op = None
        self._fused_add_rms_norm_op = None
        if adapter.uses_custom_rms_norm_ops:
            self._rms_norm_op, self._fused_add_rms_norm_op = (
                adapter.load_custom_rms_norm_ops()
            )
            self._weight = nn.Parameter(torch.ones(hidden_size))
        else:
            vllm_rms_norm_cls = adapter.load_rms_norm_cls()
            with adapter.vllm_config_context():
                self._impl = vllm_rms_norm_cls(hidden_size, eps=eps)
            self.register_parameter("_weight", None)
        self.variance_epsilon = eps
        self._norm_timer = CudaTimer(norm_name, layer_id=layer_id)

    @property
    def weight(self) -> nn.Parameter:
        if self._impl is not None:
            return self._impl.weight
        return self._weight

    def forward(
        self, x: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass using vLLM's fused RMSNorm CUDA kernel."""
        with self._norm_timer:
            if self._impl is not None:
                return self._impl(x, residual)
            if residual is None:
                out = torch.empty_like(x)
                self._rms_norm_op(
                    out, x, self.weight.data, self.variance_epsilon
                )
                return out
            self._fused_add_rms_norm_op(
                x, residual, self.weight.data, self.variance_epsilon
            )
            return x, residual


class GemmaRMSNorm(nn.Module):
    """Gemma-style RMSNorm wrapper with profiling timer."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        norm_name: Optional[str] = None,
        layer_id: Optional[int] = None,
        vllm_version: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._norm_timer = CudaTimer(norm_name, layer_id=layer_id)
        adapter = get_active_vllm_op_adapter(vllm_version)
        vllm_gemma_rms_norm_cls = adapter.load_gemma_rms_norm_cls()
        with adapter.vllm_config_context():
            self._impl = vllm_gemma_rms_norm_cls(hidden_size, eps=eps)

    @property
    def weight(self) -> nn.Parameter:
        return self._impl.weight

    def forward(
        self, x: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        with self._norm_timer:
            return self._impl(x, residual)


class Step5RMSNorm(nn.Module):
    """Step's native mixed-dtype, zero-centered RMSNorm with scope timing."""

    native_backend = "vllm.models.step5.nvidia.layernorm.make_step5_rms_norm"

    def __init__(
        self,
        hidden_size: int,
        *,
        eps: float,
        zero_centered: bool,
        dtype: torch.dtype,
        fp32_residual_connection: bool,
        norm_name: Optional[str] = None,
        vllm_version: Optional[str] = None,
    ) -> None:
        super().__init__()
        if vllm_version is not None:
            validate_supported_vllm_version(
                vllm_version,
                ("step-5-preview",),
                component="Step5RMSNorm",
            )
        if not zero_centered:
            raise NotImplementedError("Step5 requires zero-centered RMSNorm weights")
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.zero_centered = zero_centered
        self.fp32_residual_connection = fp32_residual_connection
        self._weight_dtype = dtype
        self._vllm_version = vllm_version
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self._impl = None
        self._norm_timer = CudaTimer(norm_name)

    def _apply(self, fn, recurse=True):
        # The enclosing profiling model is converted to BF16. Norm weights
        # must retain the independently configured native norm_dtype.
        weight = self.weight

        def apply(tensor):
            if tensor is weight:
                device = fn(tensor.new_empty(0)).device
                return tensor.to(device=device, dtype=self._weight_dtype)
            return fn(tensor)

        return super()._apply(apply, recurse=recurse)

    def _native_impl(self):
        if self._impl is None:
            adapter = get_active_vllm_op_adapter(self._vllm_version)
            impl = adapter.make_step5_rms_norm(
                self.hidden_size,
                eps=self.variance_epsilon,
                zero_centered=self.zero_centered,
                dtype=self._weight_dtype,
                fp32_residual_connection=self.fp32_residual_connection,
            )
            impl.weight = self.weight
            self._impl = impl
        return self._impl

    def forward(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None):
        out_dtype = torch.bfloat16 if self.fp32_residual_connection else x.dtype
        if residual is not None and self.fp32_residual_connection:
            residual = residual.float()
        impl = self._native_impl() if x.is_cuda else None
        with self._norm_timer:
            if impl is not None:
                return impl(x, residual, out_dtype=out_dtype)
            summed = x if residual is None else x + residual
            compute = summed.float()
            variance = compute.square().mean(dim=-1, keepdim=True)
            normalized = compute * torch.rsqrt(variance + self.variance_epsilon)
            output = (normalized * (self.weight.float() + 1.0)).to(out_dtype)
            return output if residual is None else (output, summed)

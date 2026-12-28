"""Zero-copy mmap FrontierFlashLUT runtime evaluator.

STRICTLY avoids importing pandas, scikit-learn, torch, vllm, or Frontier entity
modules at import time so candidate loading stays < 5 ms and step pricing runs
in < 3 us with zero ExecutionTime object allocation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from frontier.flash.flut_format import (
    FLAG_HAS_DSV4,
    FlutArchive,
)
from frontier.flash._flut_eval import CompiledDSV4Evaluator, CompiledStandardEvaluator


class OutOfProfileError(ValueError):
    """Raised in strict mode when a query leaves calibrated .flut bounds."""


class FrontierFlashLUT:
    """Fast mmap-backed hardware cost model with epistemic outside_profile tracking."""

    def __init__(self, archive: FlutArchive, *, strict: bool = False) -> None:
        self._archive = archive
        self._strict = strict
        self._manifest = archive.manifest
        self._is_dsv4 = bool(archive.flags & FLAG_HAS_DSV4)
        self._model_family = str(self._manifest.get("model_family", "dense"))

        if self._is_dsv4:
            ev = CompiledDSV4Evaluator()
            ev.bind(archive)
            self._dsv4_eval: Optional[CompiledDSV4Evaluator] = ev
            self._std_eval: Optional[CompiledStandardEvaluator] = None
        else:
            ev_s = CompiledStandardEvaluator()
            ev_s.bind(archive)
            self._std_eval = ev_s
            self._dsv4_eval = None

        self.total_steps: int = 0
        self.out_of_profile_steps: int = 0
        self.last_out_of_profile: bool = False

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_provenance_sha256: Optional[bytes | str] = None,
        strict: bool = False,
    ) -> "FrontierFlashLUT":
        archive = FlutArchive.open(path, expected_provenance_sha256=expected_provenance_sha256)
        return cls(archive, strict=strict)

    @property
    def provenance_sha256(self) -> str:
        return self._archive.provenance_hex

    @property
    def manifest(self) -> Dict[str, Any]:
        return self._manifest

    @property
    def model_family(self) -> str:
        return self._model_family

    @property
    def out_of_profile_step_fraction(self) -> float:
        if self.total_steps == 0:
            return 0.0
        return self.out_of_profile_steps / self.total_steps

    def reset_stats(self) -> None:
        self.total_steps = 0
        self.out_of_profile_steps = 0
        self.last_out_of_profile = False

    def predict_standard_step(
        self,
        num_tokens: int,
        batch_size: int = 1,
        kv_cache_size: int = 0,
        *,
        is_prefill: bool = False,
        cuda_graph: bool = True,
        total_routed_tokens: float = 0.0,
        num_experts_per_device: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Return (gpu_step_ms, comm_ms, kv_transfer_ms) for dense/MoE models."""
        assert self._std_eval is not None, "Archive is not a standard dense/MoE .flut"
        gpu_ms, comm_ms, kv_ms, oop = self._std_eval.predict_step(
            num_tokens,
            batch_size,
            kv_cache_size,
            1 if is_prefill else 0,
            1 if cuda_graph else 0,
            total_routed_tokens,
            num_experts_per_device,
        )
        self.total_steps += 1
        self.last_out_of_profile = bool(oop)
        if oop:
            self.out_of_profile_steps += 1
            if self._strict:
                raise OutOfProfileError(
                    f"Query outside profiled bounds: num_tokens={num_tokens}, "
                    f"batch_size={batch_size}, kv_cache_size={kv_cache_size}"
                )
        return (gpu_ms, comm_ms, kv_ms)

    def predict_dsv4_step(
        self,
        padded_rows: int,
        num_seqs: int,
        num_q_tokens: int,
        max_context_len: int,
        *,
        phase: int = 0,
        mode: int = 0,
        plan: int = 1,
        selected_logits_rows: int = 0,
        cache_zero_blocks: int = 0,
        block_table_wc: int = 0,
        block_table_r: int = 0,
    ) -> Tuple[float, float, float]:
        """Return (gpu_step_ms, comm_ms, kv_transfer_ms) for DeepSeek-V4-Flash.

        phase: 0=decode, 1=first_tail, 2=prefill, 3=dummy
        mode:  0=FULL, 1=PIECEWISE, 2=NONE
        """
        assert self._dsv4_eval is not None, "Archive is not a DeepSeek-V4 .flut"
        gpu_ms, comm_ms, kv_ms, oop = self._dsv4_eval.predict_step(
            padded_rows,
            num_seqs,
            num_q_tokens,
            max_context_len,
            phase,
            mode,
            plan,
            selected_logits_rows,
            cache_zero_blocks,
            block_table_wc,
            block_table_r,
        )
        self.total_steps += 1
        self.last_out_of_profile = bool(oop)
        if oop:
            self.out_of_profile_steps += 1
            if self._strict:
                raise OutOfProfileError(
                    f"DSV4 query outside profiled bounds: padded_rows={padded_rows}, "
                    f"num_seqs={num_seqs}, max_context_len={max_context_len}, phase={phase}, mode={mode}"
                )
        return (gpu_ms, comm_ms, kv_ms)

    def predict_step_fast(
        self,
        num_tokens: int,
        batch_size: int = 1,
        max_context_len: int = 0,
        *,
        is_prefill: bool = False,
        cuda_graph: bool = True,
        total_routed_tokens: float = 0.0,
        num_experts_per_device: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Unified zero-bloat step query returning (gpu_step_ms, comm_ms, kv_transfer_ms)."""
        if self._is_dsv4:
            phase = 2 if is_prefill else 0
            mode = 0 if cuda_graph else 2
            return self.predict_dsv4_step(
                num_tokens,
                batch_size,
                num_tokens,
                max_context_len,
                phase=phase,
                mode=mode,
            )
        return self.predict_standard_step(
            num_tokens,
            batch_size,
            max_context_len,
            is_prefill=is_prefill,
            cuda_graph=cuda_graph,
            total_routed_tokens=total_routed_tokens,
            num_experts_per_device=num_experts_per_device,
        )

    def predict_dsv4_attention_phase(
        self,
        variant: int,
        mode: int,
        phase: int,
        plan: int,
        padded_rows: int,
        num_seqs: int,
        num_q_tokens: int,
        comp_writes: int,
        comp_pairs: int,
        swa_pairs: int,
        sel_pairs: int,
        indexer_short_ctx: int,
    ) -> Tuple[float, bool]:
        """Direct single-variant attention phase lookup for parity verification."""
        assert self._dsv4_eval is not None
        return self._dsv4_eval.predict_attention_only(
            variant, mode, phase, plan, padded_rows, num_seqs, num_q_tokens,
            comp_writes, comp_pairs, swa_pairs, sel_pairs, indexer_short_ctx,
        )

    def predict_step_diagnostic(self, **kwargs: Any) -> Dict[str, Any]:
        """Diagnostic wrapper returning metadata alongside fast step timing."""
        gpu_ms, comm_ms, kv_ms = self.predict_step_fast(**kwargs)
        return {
            "model_name": self._manifest.get("model_name"),
            "model_family": self._model_family,
            "layer_archetypes": self._manifest.get("layer_archetypes"),
            "gpu_step_ms": gpu_ms,
            "comm_ms": comm_ms,
            "kv_transfer_ms": kv_ms,
            "out_of_profile": self.last_out_of_profile,
            "out_of_profile_step_fraction": self.out_of_profile_step_fraction,
        }

    def close(self) -> None:
        self._archive.close()

    def __enter__(self) -> "FrontierFlashLUT":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

from math import ceil
import os
from typing import Any, List

import numpy as np
import torch

from frontier.attention.families import DENSE_ATTENTION_FAMILY
from frontier.attention.model_binding import bind_attention_family
from frontier.attention.ops import AttentionMemoryLayout, AttentionOperatorRole
from frontier.attention.profiling_mapping import get_profiling_metric_name_by_role
from frontier.config.vllm_versions import resolve_vllm_version, VLLM_VERSIONS, profiling_data_dir
from frontier.profiling.vllm_adapters import bind_vllm_op_adapter
from frontier.profiling.attention.standalone.backends.factory import (
    AttentionBackend,
    get_attention_wrapper,
    set_attention_backend,
)
from frontier.profiling.common.parallel_config import ParallelConfig

from frontier.profiling.attention.standalone.attention_input import AttentionInput
from frontier.profiling.attention.standalone.sequence_proxy import SequenceMetadataProxy
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.common.timer_stats_store import TimerStatsStore
from frontier.profiling.common.utils import (
    configure_quantization_manager_for_model_name,
    raise_if_fp8_requested,
)
from frontier.profiling.common.profile_method import ProfileMethod, normalize_profile_method
from frontier.profiling.common.trace.record_function_tracer import RecordFunctionTracer
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    resolve_ray_node_id,
)
from frontier.provenance.contract import DeclaredInstrumentation

WARMUP_STEPS = 3
ACTIVE_STEPS = 5
_ALLOW_ZERO_CUDA_OPS = {"attn_input_reshape", "attn_output_reshape"}


def _dense_profiling_op_name_by_role(role: AttentionOperatorRole) -> str:
    return get_profiling_metric_name_by_role(DENSE_ATTENTION_FAMILY, role)


class AttentionWrapper:
    def __init__(
        self,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        max_num_blocks: int,
        max_model_len: int,
        block_size: int,
        attention_backend: AttentionBackend,
        dtype: torch.dtype,
        profile_method: str = "record_function",
        output_dir: str | None = None,
        vllm_version: str | None = None,
    ):
        if vllm_version is not None:
            try:
                vllm_version = resolve_vllm_version(vllm_version)
            except ValueError as exc:
                raise ValueError(
                    f"Unknown vLLM version {vllm_version!r}; valid labels: {', '.join(VLLM_VERSIONS)}"
                ) from exc
            bind_vllm_op_adapter(vllm_version)
        if output_dir is None and vllm_version is None:
            raise ValueError("Either output_dir or vllm_version must be set")
        self.vllm_version = vllm_version
        self.profile_method = normalize_profile_method(profile_method)
        self.time_stats_store = TimerStatsStore(profile_method=self.profile_method)
        self.output_dir = output_dir if output_dir is not None else profiling_data_dir(vllm_version)
        os.makedirs(f"{self.output_dir}/profiler_traces/", exist_ok=True)
        self._worker_receipt = None

        self._model_config = model_config
        configure_quantization_manager_for_model_name(self._model_config.name)
        self._parallel_config = parallel_config
        self._dtype = dtype
        self._device = torch.device("cuda")
        self._attention_binding = bind_attention_family(self._model_config)
        self._attention_binding.require_enabled_for_execution()
        self._attention_family = self._attention_binding.family
        self._uses_latent_mla = (
            self._attention_family.memory_layout is AttentionMemoryLayout.LATENT_MLA
        )

        self._max_model_len = max_model_len
        self._n_worker_q_heads = self._model_config.get_num_q_heads(
            self._parallel_config
        )
        self._n_worker_kv_heads = self._model_config.get_num_kv_heads(
            self._parallel_config
        )
        self._head_dim = self._model_config.get_head_size()
        self._qk_head_dim = self._model_config.get_qk_head_dim()
        self._kv_lora_rank = getattr(self._model_config, "kv_lora_rank", None)
        self._qk_rope_head_dim = getattr(self._model_config, "qk_rope_head_dim", None)
        self._v_head_dim = getattr(self._model_config, "v_head_dim", None)
        scale_dim = self._qk_head_dim if self._uses_latent_mla else self._head_dim
        self._softmax_scale = 1.0 / (scale_dim**0.5)

        self._block_size = block_size

        self._attention_backend = attention_backend
        set_attention_backend(attention_backend)
        attention_backend_wrapper = get_attention_wrapper()
        if not attention_backend_wrapper.supports_attention_family(
            self._attention_family
        ):
            backend_name = (
                attention_backend.value
                if isinstance(attention_backend, AttentionBackend)
                else str(attention_backend)
            )
            raise NotImplementedError(
                f"Attention family {self._attention_family.family_id} is not "
                f"supported by backend {backend_name}. Add an explicit "
                "MLA-capable profiling backend before enabling this family."
            )
        backend_name = (
            attention_backend.value
            if isinstance(attention_backend, AttentionBackend)
            else str(attention_backend)
        )
        if backend_name.upper() == AttentionBackend.NO_OP.value:
            raise RuntimeError(
                "attention_backend='NO_OP' is banned for attention profiling."
            )
        attention_backend_wrapper.init(
            self._model_config,
            self._parallel_config,
            self._block_size,
            self._device,
        )
        self._max_blocks_per_sequence = ceil(max_model_len / self._block_size)
        # We create (big) KV tensors and reuse them
        self.max_num_blocks = max_num_blocks
        self.kv_cache = attention_backend_wrapper.get_cache_block(
            self.max_num_blocks, dtype=self._dtype, device=self._device
        )
        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            # The engine reads each layer's KV cold, while the traced call follows a
            # warmup call on the same KV. Reading twice the L2 size in between evicts it.
            l2_cache_bytes = torch.cuda.get_device_properties(self._device).L2_cache_size
            self._l2_flush_buffer = torch.empty(
                2 * l2_cache_bytes, dtype=torch.uint8, device=self._device
            )

    def _make_qkv_tensors(self, total_tokens: int):
        if self._uses_latent_mla:
            if self._kv_lora_rank is None or self._qk_rope_head_dim is None:
                raise ValueError(
                    "MLA profiling input tensors require kv_lora_rank and "
                    "qk_rope_head_dim"
                )
            query_width = self._n_worker_q_heads * self._qk_head_dim
            key_width = self._n_worker_kv_heads * self._kv_lora_rank
            # The value slot carries MLA k_pe for the existing backend interface,
            # not dense V. Real MLA V up-projection remains future profiling work.
            value_width = self._n_worker_kv_heads * self._qk_rope_head_dim
        else:
            query_width = self._n_worker_q_heads * self._head_dim
            key_width = self._n_worker_kv_heads * self._head_dim
            value_width = self._n_worker_kv_heads * self._head_dim

        query = torch.randn(
            total_tokens,
            query_width,
            dtype=self._dtype,
            device=self._device,
        )
        key = torch.randn(
            total_tokens,
            key_width,
            dtype=self._dtype,
            device=self._device,
        )
        value = torch.randn(
            total_tokens,
            value_width,
            dtype=self._dtype,
            device=self._device,
        )
        return query, key, value

    def _validate_precision(self) -> None:
        cache_write_op = _dense_profiling_op_name_by_role(
            AttentionOperatorRole.CACHE_WRITE
        )
        prefill_op = _dense_profiling_op_name_by_role(
            AttentionOperatorRole.PREFILL_KERNEL
        )
        decode_op = _dense_profiling_op_name_by_role(
            AttentionOperatorRole.DECODE_KERNEL
        )
        raise_if_fp8_requested(
            cache_write_op,
            f"FP8 KV cache save kernel is unavailable for {cache_write_op} profiling.",
        )
        raise_if_fp8_requested(
            prefill_op,
            f"FP8 attention prefill kernel is unavailable for {prefill_op} profiling.",
        )
        raise_if_fp8_requested(
            decode_op,
            f"FP8 attention decode kernel is unavailable for {decode_op} profiling.",
        )

    def _get_allow_zero_cuda_ops_for_current_forward(self) -> set[str]:
        allowed_ops = set(_ALLOW_ZERO_CUDA_OPS)
        attention_wrapper = get_attention_wrapper()
        if not getattr(attention_wrapper, "contains_prefill", True):
            allowed_ops.add(
                _dense_profiling_op_name_by_role(AttentionOperatorRole.PREFILL_KERNEL)
            )
        if not getattr(attention_wrapper, "contains_decode", True):
            allowed_ops.add(
                _dense_profiling_op_name_by_role(AttentionOperatorRole.DECODE_KERNEL)
            )
        return allowed_ops

    def _allocate_block_tables(self, total_lens: List[int]) -> List[List[int]]:
        """Give every sequence its own consecutive KV blocks, as the engine's paged cache does."""
        block_tables = []
        next_block_index = 0
        for total_len in total_lens:
            num_blocks = ceil(total_len / self._block_size)
            block_tables.append(list(range(next_block_index, next_block_index + num_blocks)))
            next_block_index += num_blocks
        if next_block_index > self.max_num_blocks:
            raise ValueError(
                "Requested block tables exceed max_num_blocks: "
                f"num_blocks={next_block_index} max_num_blocks={self.max_num_blocks}"
            )
        return block_tables

    def _flush_l2(self) -> None:
        self._l2_flush_buffer.sum()
        torch.cuda.synchronize()

    def _get_input_tensors(
        self,
        attention_input: AttentionInput,
    ):
        num_tokens_per_seq = (
            attention_input.prefill_chunk_size if attention_input.is_prefill else 1
        )
        batch_size = attention_input.batch_size
        total_tokens = batch_size * num_tokens_per_seq
        query, key, value = self._make_qkv_tensors(total_tokens)
        total_len = num_tokens_per_seq + attention_input.kv_cache_size
        seq_metadata_list = [
            SequenceMetadataProxy(
                is_prompt=attention_input.is_prefill,
                total_len=total_len,
                processed_len=attention_input.kv_cache_size,
                block_table=block_table,
            )
            for block_table in self._allocate_block_tables([total_len] * batch_size)
        ]
        return seq_metadata_list, query, key, value, self.kv_cache

    def _get_mixed_input_tensors(
        self,
        mixed_input: "MixedAttentionInput",
    ):
        """
        Generate input tensors for mixed-length batch profiling.
        
        Args:
            mixed_input: MixedAttentionInput specifying the batch configuration.
        
        Returns:
            Tuple of (seq_metadata_list, query, key, value, kv_cache).
        """
        seq_lens = mixed_input.seq_lens
        total_tokens = sum(seq_lens)
        query, key, value = self._make_qkv_tensors(total_tokens)

        total_lens = [seq_len + mixed_input.kv_cache_size for seq_len in seq_lens]
        seq_metadata_list = [
            SequenceMetadataProxy(
                is_prompt=True,  # All sequences are prefill
                total_len=total_len,
                processed_len=mixed_input.kv_cache_size,
                block_table=block_table,
            )
            for total_len, block_table in zip(
                total_lens, self._allocate_block_tables(total_lens)
            )
        ]
        return seq_metadata_list, query, key, value, self.kv_cache

    def _get_true_mixed_input_tensors(
        self,
        true_mixed_input: "TrueMixedBatchInput",
    ):
        """Generate input tensors for true mixed batches.

        A true mixed batch contains both prefill sequences and decode sequences.
        Prefill sequences contribute ``prefill_seq_len`` new tokens each, while
        decode sequences contribute exactly one new token each.
        """
        total_tokens = (
            true_mixed_input.total_prefill_tokens + true_mixed_input.total_decode_tokens
        )
        query, key, value = self._make_qkv_tensors(total_tokens)

        # sequence_total_lens lists the prefill sequences first, then the decodes.
        total_lens = true_mixed_input.sequence_total_lens
        processed_lens = (
            true_mixed_input.prefill_kv_cache_sizes
            + true_mixed_input.decode_kv_cache_sizes
        )
        is_prompt = (
            [True] * true_mixed_input.num_prefill_seqs
            + [False] * true_mixed_input.num_decode_seqs
        )
        seq_metadata_list = [
            SequenceMetadataProxy(
                is_prompt=seq_is_prompt,
                total_len=total_len,
                processed_len=processed_len,
                block_table=block_table,
            )
            for seq_is_prompt, total_len, processed_len, block_table in zip(
                is_prompt,
                total_lens,
                processed_lens,
                self._allocate_block_tables(total_lens),
            )
        ]
        return seq_metadata_list, query, key, value, self.kv_cache

    @torch.inference_mode()
    def profile(
        self,
        attention_input: AttentionInput,
    ):
        # batch size is always 1 for prefill and can be different for decode
        assert attention_input.is_valid(self._max_model_len)
        self._validate_precision()

        seq_metadata_list, query, key, value, kv_cache = self._get_input_tensors(
            attention_input,
        )
        get_attention_wrapper().begin_forward(seq_metadata_list)

        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            # Warmup
            get_attention_wrapper().forward(
                query, key, value, kv_cache, softmax_scale=self._softmax_scale
            )
            self._flush_l2()

            self.time_stats_store.clear_stats()

            record_function_tracer = RecordFunctionTracer(
                self.output_dir,
                allow_zero_cuda_ops=self._get_allow_zero_cuda_ops_for_current_forward(),
            )
            with record_function_tracer:
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )

            time_stats = record_function_tracer.get_operation_time_stats()
        else:
            for _ in range(WARMUP_STEPS):
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )
            torch.cuda.synchronize()

            self.time_stats_store.clear_stats()

            for _ in range(ACTIVE_STEPS):
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )
            torch.cuda.synchronize()

            time_stats = self.time_stats_store.get_stats()

        get_attention_wrapper().end_forward()

        # Derive per-sequence stats so merged CSVs keep mixed-related columns populated
        if attention_input.is_prefill:
            seq_lens = [attention_input.prefill_chunk_size] * attention_input.batch_size
        else:
            seq_lens = [1] * attention_input.batch_size  # decode path processes 1 token/seq

        total_tokens = sum(seq_lens)
        max_seq_len = max(seq_lens)
        min_seq_len = min(seq_lens)
        avg_seq_len = float(total_tokens) / len(seq_lens)
        equal_seq_len = int(np.sqrt(sum(x**2 for x in seq_lens)))
        seq_len_variance = float(np.var(seq_lens)) if len(seq_lens) > 1 else 0.0
        seq_len_std = float(np.sqrt(seq_len_variance))
        seq_len_cv = seq_len_std / avg_seq_len if avg_seq_len != 0 else 0.0

        return {
            "time_stats": time_stats,
            "n_embd": self._model_config.embedding_dim,
            "n_q_head": self._model_config.num_q_heads,
            "n_kv_head": self._model_config.num_kv_heads,
            "block_size": self._block_size,
            "num_tensor_parallel_workers": self._parallel_config.tensor_parallel_size,
            "max_model_len": self._max_model_len,
            "batch_size": attention_input.batch_size,
            "prefill_chunk_size": attention_input.prefill_chunk_size,
            "kv_cache_size": attention_input.kv_cache_size,
            "is_prefill": attention_input.is_prefill,
            "attention_backend": self._attention_backend,
            # Compatibility fields for mixed-batch profiling (even-length baseline)
            "is_mixed_batch": False,
            "mode": "even",
            "seq_lens": seq_lens,
            "total_tokens": total_tokens,
            "max_seq_len": max_seq_len,
            "min_seq_len": min_seq_len,
            "avg_seq_len": avg_seq_len,
            "equal_seq_len": equal_seq_len,
            "seq_len_variance": seq_len_variance,
            "seq_len_std": seq_len_std,
            "seq_len_cv": seq_len_cv,
        }

    @torch.inference_mode()
    def profile_mixed(
        self,
        mixed_input: "MixedAttentionInput",
    ):
        """
        Profile attention performance with mixed-length batch.
        
        This method profiles attention computation when a batch contains
        multiple sequences with potentially different lengths, which is
        common in real serving scenarios.
        
        Args:
            mixed_input: MixedAttentionInput specifying batch configuration.
        
        Returns:
            Dictionary containing profiling results and input metadata.
        """
        from frontier.profiling.attention.standalone.mixed_attention_input import MixedAttentionInput
        
        # Validate input
        if not mixed_input.is_valid(self._max_model_len, max_batch_size=128):
            raise ValueError(f"Invalid mixed input: {mixed_input}")
        self._validate_precision()
        
        # Generate input tensors
        seq_metadata_list, query, key, value, kv_cache = self._get_mixed_input_tensors(
            mixed_input,
        )
        
        # Begin forward pass
        get_attention_wrapper().begin_forward(seq_metadata_list)

        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            # Warmup
            get_attention_wrapper().forward(
                query, key, value, kv_cache, softmax_scale=self._softmax_scale
            )
            self._flush_l2()

            self.time_stats_store.clear_stats()

            record_function_tracer = RecordFunctionTracer(
                self.output_dir,
                allow_zero_cuda_ops=self._get_allow_zero_cuda_ops_for_current_forward(),
            )
            with record_function_tracer:
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )

            time_stats = record_function_tracer.get_operation_time_stats()
        else:
            # Warmup iterations
            for _ in range(WARMUP_STEPS):
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )
            torch.cuda.synchronize()

            # Clear statistics before active profiling
            self.time_stats_store.clear_stats()

            # Active profiling iterations
            for _ in range(ACTIVE_STEPS):
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )
            torch.cuda.synchronize()

            time_stats = self.time_stats_store.get_stats()
        
        # End forward pass
        get_attention_wrapper().end_forward()
        
        # Collect results
        result = {
            "time_stats": time_stats,
            # Model configuration
            "n_embd": self._model_config.embedding_dim,
            "n_q_head": self._model_config.num_q_heads,
            "n_kv_head": self._model_config.num_kv_heads,
            "block_size": self._block_size,
            "num_tensor_parallel_workers": self._parallel_config.tensor_parallel_size,
            "max_model_len": self._max_model_len,
            "attention_backend": self._attention_backend,
            # Standard fields (for compatibility)
            "is_prefill": True,
            "prefill_chunk_size": 0,  # Not applicable for mixed batch
        }
        
        # Add mixed-batch specific fields
        result.update(mixed_input.to_dict())
        
        return result

    @torch.inference_mode()
    def profile_true_mixed(
        self,
        true_mixed_input: "TrueMixedBatchInput",
    ):
        """Profile a batch containing both prefill and decode sequences."""
        if true_mixed_input.sweep_row_id is None and not true_mixed_input.is_valid(self._max_model_len, max_batch_size=128):
            raise ValueError(f"Invalid true mixed input: {true_mixed_input}")
        self._validate_precision()

        seq_metadata_list, query, key, value, kv_cache = (
            self._get_true_mixed_input_tensors(true_mixed_input)
        )
        get_attention_wrapper().begin_forward(seq_metadata_list)

        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            get_attention_wrapper().forward(
                query, key, value, kv_cache, softmax_scale=self._softmax_scale
            )
            self._flush_l2()

            self.time_stats_store.clear_stats()

            record_function_tracer = RecordFunctionTracer(
                self.output_dir,
                allow_zero_cuda_ops=self._get_allow_zero_cuda_ops_for_current_forward(),
            )
            with record_function_tracer:
                repeats = ACTIVE_STEPS if true_mixed_input.sweep_row_id is not None else 1
                for repeat in range(repeats):
                    if repeat:
                        self._flush_l2()
                    get_attention_wrapper().forward(
                        query, key, value, kv_cache, softmax_scale=self._softmax_scale
                    )

            time_stats = record_function_tracer.get_operation_time_stats()
        else:
            for _ in range(WARMUP_STEPS):
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )
            torch.cuda.synchronize()

            self.time_stats_store.clear_stats()

            for _ in range(ACTIVE_STEPS):
                get_attention_wrapper().forward(
                    query, key, value, kv_cache, softmax_scale=self._softmax_scale
                )
            torch.cuda.synchronize()

            time_stats = self.time_stats_store.get_stats()

        get_attention_wrapper().end_forward()

        result = {
            "time_stats": time_stats,
            "n_embd": self._model_config.embedding_dim,
            "n_q_head": self._model_config.num_q_heads,
            "n_kv_head": self._model_config.num_kv_heads,
            "block_size": self._block_size,
            "num_tensor_parallel_workers": self._parallel_config.tensor_parallel_size,
            "max_model_len": self._max_model_len,
            "attention_backend": self._attention_backend,
        }
        result.update(true_mixed_input.to_dict())
        return result

    def _resolve_provenance_contract(self) -> tuple[str, str]:
        backend_name = (
            self._attention_backend.value
            if isinstance(self._attention_backend, AttentionBackend)
            else str(self._attention_backend)
        )
        if backend_name == AttentionBackend.FLASHINFER.value:
            return "standalone_flashinfer", "standalone_flashinfer"
        if backend_name == AttentionBackend.VLLM_ROCM.value:
            return "standalone_vllm_rocm", "standalone_vllm_rocm"
        return backend_name, f"standalone_{backend_name.lower()}"

    def attest_runtime(
        self,
        *,
        worker_kind: str = "driver",
        global_rank: int | None = None,
        local_rank: int | None = None,
        node_rank: int | None = None,
        node_id: str | None = None,
        instance_id: str | None = None,
        vllm_version: str | None = None,
        require_timing_admissible: bool = True,
    ) -> dict[str, Any]:
        """Run Q1=B runtime attestation once per worker process outside timed spans."""
        if self._worker_receipt is not None:
            return self._worker_receipt.to_dict()
        version_label = vllm_version or self.vllm_version
        if not version_label:
            raise ValueError("vllm_version must be specified before runtime attestation")
        executed_provider, standalone_stamp = self._resolve_provenance_contract()
        hook_name = (
            "RecordFunctionTracer"
            if self.profile_method == ProfileMethod.RECORD_FUNCTION.value
            else "cuda_event"
        )
        declared = DeclaredInstrumentation(
            kind="cuda_event_hooks",
            hooks=(hook_name,),
        )
        resolved_node_id = (
            node_id
            if node_id is not None
            else (resolve_ray_node_id() if worker_kind == "ray_actor" else None)
        )
        receipt = attest_worker_runtime(
            vllm_version_label=version_label,
            op_family="attention",
            mode="standalone",
            executed_provider=executed_provider,
            declared_instrumentation=declared,
            standalone_stamp=standalone_stamp,
            worker_kind=worker_kind,
            global_rank=global_rank,
            local_rank=local_rank,
            node_rank=node_rank,
            node_id=resolved_node_id,
            instance_id=instance_id,
            torch_module=torch,
            require_timing_admissible=require_timing_admissible,
        )
        self._worker_receipt = receipt
        return receipt.to_dict()

    def get_worker_receipt(self) -> dict[str, Any] | None:
        return None if self._worker_receipt is None else self._worker_receipt.to_dict()

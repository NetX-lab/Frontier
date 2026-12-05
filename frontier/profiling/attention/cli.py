"""Arguments of the dense attention profiler."""

import argparse
from pathlib import Path

from frontier.config.precision_type import PrecisionType
from frontier.profiling.attention.standalone.backends.factory import AttentionBackend
from frontier.profiling.common.profile_method import EXPORTABLE_PROFILE_METHOD_CHOICES, normalize_profile_method
from frontier.profiling.common.offline_provenance import (
    add_parent_evidence_arguments,
    normalize_sha256_arg,
)
from frontier.profiling.common.version_args import add_vllm_version_argument, resolve_output_root


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Attention Profiling")
    add_vllm_version_argument(parser)
    parser.add_argument("--sweep_file", type=Path, help="Listed per-request attention batches (JSON)")
    parser.add_argument(
        "--disable_ray",
        action="store_true",
        help="Disable Ray",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=8,
        help="Number of GPUs to use for profiling",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Root output directory (default: selected vLLM profiling directory)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="unknown",
        help="Hardware SKU for output path (e.g., a100, h100, a800, rtx_pro_6000)",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "microsoft/phi-2",
            "internlm/internlm-20b",
            "Qwen/Qwen-72B",
            "meta-llama/Llama-2-7b-hf",
            "codellama/CodeLlama-34b-Instruct-hf",
            "meta-llama/Llama-2-70b-hf",
        ],
        help="Models to profile",
    )
    parser.add_argument(
        "--num_tensor_parallel_workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Number of tensor parallel workers to profile",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=4096,
        help="Maximum context length model can serve",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=4096,
        help="Maximum context length of input",
    )
    parser.add_argument(
        "--min_batch_size",
        type=int,
        default=1,
        help="Maximum decode batch size",
    )
    parser.add_argument(
        "--max_batch_size",
        type=int,
        default=128,
        help="Maximum decode batch size",
    )
    parser.add_argument(
        "--batch_size_list",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit batch sizes to profile. "
            "When provided, this overrides min/max batch size filtering."
        ),
    )
    parser.add_argument(
        "--decode_kv_cache_size_list",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit decode KV-cache sizes to profile. "
            "When provided, this overrides the default decode sequence-length grid "
            "and may exceed max_seq_len when each value is <= max_model_len - 1."
        ),
    )
    parser.add_argument(
        "--profile_only_decode",
        action="store_true",
        help="Only profile the decode",
    )
    parser.add_argument(
        "--profile_only_prefill",
        action="store_true",
        help="Only profile the prefill",
    )
    parser.add_argument(
        "--attention_backend",
        default=None,
        choices=[e.value for e in AttentionBackend] + ["FLASHINFER_MLA", "FLASH_ATTN"],
        help="The attention backend to profile (default: %(default)s)",
    )
    parser.add_argument(
        "--vllm_mla_cuda_op_log",
        type=Path,
        default=None,
        help=(
            "Import measured vLLM FlashInfer MLA CUDA op rows from cuda_ops.jsonl "
            "and write a Frontier-compatible attention profiling CSV. This is an "
            "explicit truth-source import path, not a replacement for native dense "
            "FlashInfer profiling."
        ),
    )
    parser.add_argument(
        "--model_architecture_profile",
        type=str,
        default=None,
        help=(
            "Explicit model architecture profile id for import-only profiling paths. "
            "Required when --vllm_mla_cuda_op_log is used with a model that cannot "
            "be resolved from data/config/models."
        ),
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=list(PrecisionType.__members__.keys()),
        help="Profiling precision type. Defaults to model config dtype when not set.",
    )
    parser.add_argument(
        "--dtype",
        dest="precision",
        type=str,
        choices=list(PrecisionType.__members__.keys()),
        help="Alias for --precision.",
    )
    parser.add_argument(
        "--use_fp8",
        action="store_true",
        default=None,
        help="Enable FP8 W8A8 quantization profiling. Defaults to model config when not set.",
    )
    parser.add_argument(
        "--block_shape",
        type=int,
        nargs=2,
        default=None,
        metavar=("HEIGHT", "WIDTH"),
        help="Block dimensions for block-wise quantization (e.g., --block_shape 128 128). "
             "Defaults to model config when FP8 is enabled.",
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=16,
        help="Block size for paged attention",
    )
    parser.add_argument(
        "--fixed_chunked_prefill_size",
        type=int,
        default=-1,
        help="Fixed chunk size for prefill profiling. Use -1 to match max_seq_len (no chunking).",
    )
    parser.add_argument(
        "--enable_chunked_prefill_grid_search",
        action="store_true",
        help="Enable chunked prefill size grid search (disabled by default when mixed prefill is off).",
    )
    # Mixed-length batch profiling arguments
    parser.add_argument(
        "--enable_mixed_prefill",
        action="store_true",
        help="Enable mixed-length batch prefill profiling",
    )
    parser.add_argument(
        "--mixed_mode",
        type=str,
        default="both",
        choices=["even", "random", "both"],
        help="Mixed prefill mode: even (same length), random (varied lengths), or both",
    )
    parser.add_argument(
        "--max_mixed_batch_size",
        type=int,
        default=8,
        help="Maximum batch size for mixed prefill profiling",
    )
    parser.add_argument(
        "--mixed_profile_strategy",
        type=str,
        default="default",
        choices=["default", "online_grid"],
        help=(
            "Mixed prefill profiling strategy: "
            "default (legacy even/random generator) or "
            "online_grid (deterministic full-grid online serving coverage)."
        ),
    )
    parser.add_argument(
        "--mixed_batch_size_min",
        type=int,
        default=2,
        help="Minimum batch size for online_grid mixed profiling.",
    )
    parser.add_argument(
        "--mixed_batch_size_max",
        type=int,
        default=32,
        help="Maximum batch size for online_grid mixed profiling.",
    )
    parser.add_argument(
        "--mixed_total_tokens_min",
        type=int,
        default=1025,
        help="Minimum total tokens per mixed batch point for online_grid strategy.",
    )
    parser.add_argument(
        "--mixed_total_tokens_max",
        type=int,
        default=1055,
        help="Maximum total tokens per mixed batch point for online_grid strategy.",
    )
    parser.add_argument(
        "--mixed_batch_size_list",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit batch sizes for online_grid mixed profiling. "
            "When provided, these values extend the configured batch-size range."
        ),
    )
    parser.add_argument(
        "--mixed_total_tokens_list",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit total-token values for online_grid mixed profiling. "
            "When provided, these values extend the configured total-token range."
        ),
    )
    parser.add_argument(
        "--mixed_shapes_per_point",
        type=int,
        default=2,
        help="Number of deterministic shapes per (batch_size,total_tokens) point in online_grid strategy.",
    )
    parser.add_argument(
        "--mixed_kv_cache_size_list",
        type=int,
        nargs="+",
        default=[0],
        help=(
            "Explicit KV cache sizes to profile for mixed prefill inputs. "
            "Defaults to 0 to preserve existing behavior. Values may exceed "
            "max_seq_len when the complete sequence fits max_model_len."
        ),
    )
    parser.add_argument(
        "--mixed_num_samples",
        type=int,
        default=3,
        help="Number of random samples per configuration in random mode (default: 3). "
             "Increase for more comprehensive coverage of mixed-length scenarios.",
    )
    parser.add_argument(
        "--enable_true_mixed",
        action="store_true",
        help="Enable true mixed-batch profiling (prefill + decode in one batch).",
    )
    parser.add_argument(
        "--true_mixed_prefill_batch_sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Prefill sequence counts for true mixed-batch profiling.",
    )
    parser.add_argument(
        "--true_mixed_prefill_chunk_sizes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit prefill chunk sizes for true mixed-batch profiling. "
            "When omitted, canonical anchors and the max_seq_len endpoint are "
            "derived automatically. Explicit values are checked only against "
            "max_model_len."
        ),
    )
    parser.add_argument(
        "--true_mixed_decode_batch_sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Decode sequence counts for true mixed-batch profiling.",
    )
    parser.add_argument(
        "--true_mixed_decode_kv_cache_sizes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit decode KV cache sizes for true mixed-batch profiling. "
            "When omitted, canonical anchors and the max_seq_len endpoint are "
            "derived automatically. Explicit values are checked only against "
            "max_model_len."
        ),
    )
    parser.add_argument(
        "--true_mixed_prefill_kv_cache_size",
        type=int,
        default=0,
        help="Prefill-side KV cache size for true mixed-batch profiling.",
    )
    parser.add_argument(
        "--max_pipeline_parallel_size",
        type=int,
        default=1,
        help="Maximum pipeline parallel size for memory calculation (must divide model layers evenly). "
             "Use 4 for models with 28 layers (e.g., Qwen2.5-7B), 8 for most others (32, 80 layers)",
    )
    parser.add_argument(
        "--yes", "-y",
        action="store_true",
        dest="skip_confirmation",
        help="Skip interactive confirmation and proceed directly with profiling",
    )
    parser.add_argument(
        "--disable_replicated",
        action="store_true",
        help="Reserved for future replicated ops support. Currently no-op for attention.",
    )
    parser.add_argument(
        "--profile_method",
        type=str,
        default="record_function",
        choices=EXPORTABLE_PROFILE_METHOD_CHOICES,
        help="Profiling method: cuda_event (wall-clock GPU time) or record_function (pure kernel time via profiler trace)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the profiling plan as JSON and exit without torch, vllm, or GPUs.",
    )
    add_parent_evidence_arguments(
        parser,
        include_input_sha256=True,
        include_expected_nodes=True,
        include_expected_cells=True,
    )
    parser.add_argument(
        "--source_revision",
        type=str,
        default=None,
        help="Optional git SHA/revision tag for offline imported evidence.",
    )
    args = parser.parse_args(argv)
    if args.parent_input_sha256 is not None:
        try:
            args.parent_input_sha256 = normalize_sha256_arg(args.parent_input_sha256)
        except ValueError as exc:
            parser.error(str(exc))
    if args.output_dir is not None or args.vllm_version is not None:
        resolve_output_root(args)
    if args.attention_backend is None:
        from frontier.profiling.attention.runners import default_attention_backend
        args.attention_backend = default_attention_backend(args.vllm_version)
    args.profile_method = normalize_profile_method(args.profile_method)

    return args

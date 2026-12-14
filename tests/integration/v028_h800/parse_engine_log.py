#!/usr/bin/env python3
"""Extract explicitly logged vLLM engine selections without deriving values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable


def first_match(patterns: tuple[str, ...], text: str, convert: Callable[[str], Any] = str) -> Any:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            try:
                return convert(match.group(1))
            except (TypeError, ValueError):
                continue
    return None


def parse_int(value: str) -> int:
    return int(value.replace("_", "").replace(",", ""))


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "enabled", "on"}:
        return True
    if normalized in {"false", "disabled", "off"}:
        return False
    raise ValueError(f"not a boolean: {value}")


def parse_list(value: str) -> list[int]:
    return [int(item) for item in re.findall(r"\d+", value)]


def parse_engine_log(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    engine_config_line = next(
        (line for line in lines if "Initializing a V1 LLM engine" in line and "with config" in line),
        None,
    )
    config_text = engine_config_line or ""

    attention_backend = first_match(
        (
            r"Using\s+([A-Za-z0-9_.+-]+)\s+attention backend",
            r"Using\s+([A-Za-z0-9_.+-]*(?:attention|attn|xformers)[A-Za-z0-9_.+-]*)\s+backend\.",
            r"attention backend\s*[:=]\s*([A-Za-z0-9_.+-]+)",
        ),
        text,
    )
    compilation_level = first_match(
        (
            r"compilation_config\s*=\s*CompilationConfig\([^\n]*?\blevel\s*=\s*(\d+)",
            r"compilation level\s*[:=]\s*(\d+)",
            r"\blevel\s*=\s*(\d+)",
        ),
        config_text or text,
        parse_int,
    )
    compilation_mode = first_match(
        (
            r"compilation_config\s*=\s*\{[^\n]*?['\"]mode['\"]\s*:\s*<CompilationMode\.([A-Za-z0-9_]+)",
            r"compilation_config\s*=\s*CompilationConfig\([^\n]*?\bmode\s*=\s*<[^>]*?\.([A-Za-z0-9_]+)",
            r"compilation_config\s*=\s*CompilationConfig\([^\n]*?\bmode\s*=\s*CompilationMode\.([A-Za-z0-9_]+)",
            r"compilation_config\s*=\s*CompilationConfig\([^\n]*?\bmode\s*=\s*['\"]([A-Za-z0-9_.+-]+)['\"]",
            r"compilation_config\s*=\s*CompilationConfig\([^\n]*?\bmode\s*=\s*([A-Za-z0-9_.+-]+)",
            r"compilation_mode\s*=\s*<[^>]*?\.([A-Za-z0-9_]+)",
            r"compilation_mode\s*=\s*['\"]([A-Za-z0-9_.+-]+)['\"]",
            r"compilation_mode\s*=\s*([A-Za-z0-9_.+-]+)",
            r"compilation mode\s*[:=]\s*([A-Za-z0-9_.+-]+)",
        ),
        config_text or text,
    )

    graph_mode = first_match(
        (
            r"['\"]cudagraph_mode['\"]\s*:\s*<CUDAGraphMode\.([A-Za-z0-9_]+)",
            r"cudagraph_mode\s*=\s*<[^>]*?\.([A-Za-z0-9_]+)",
            r"cudagraph_mode\s*=\s*CUDAGraphMode\.([A-Za-z0-9_]+)",
            r"cudagraph_mode\s*=\s*['\"]([A-Za-z0-9_.+-]+)['\"]",
            r"cudagraph_mode\s*=\s*([A-Za-z0-9_.+-]+)",
            r"CUDA graph mode\s*[:=]\s*([A-Za-z0-9_.+-]+)",
        ),
        config_text or text,
    )
    capture_sizes = first_match(
        (
            r"['\"]cudagraph_capture_sizes['\"]\s*:\s*(\[[^\]]*\])",
            r"cudagraph_capture_sizes\s*=\s*(\[[^\]]*\])",
            r"(?:cuda_graph_)?capture_sizes\s*=\s*(\[[^\]]*\])",
            r"CUDA graph capture sizes\s*[:=]\s*([^\n]+)",
        ),
        config_text or text,
        parse_list,
    )
    async_scheduling = first_match(
        (
            r"async_scheduling\s*=\s*(True|False)",
            r"async scheduling is\s+(enabled|disabled)",
            r"async scheduling\s*[:=]\s*(on|off)",
        ),
        text,
        parse_bool,
    )
    fuse_allreduce_rms = first_match(
        (r"\bfuse_allreduce_rms\s*=\s*(True|False)\b",
         r"['\"]fuse_allreduce_rms['\"]\s*:\s*(True|False)\b"),
        config_text,
        parse_bool,
    )
    kv_block_size = first_match(
        (
            r"kv_cache_config\s*=\s*[^\n]*?\bblock_size\s*=\s*(\d+)",
            r"KV cache block size\s*[:=]\s*(\d+)",
        ),
        config_text or text,
        parse_int,
    )
    kv_block_count = first_match(
        (
            r"#\s*GPU blocks\s*:\s*(\d+)",
            r"GPU KV cache blocks\s*[:=]\s*(\d+)",
            r"kv_cache_config\s*=\s*KVCacheConfig\([^\n]*?\bnum_blocks\s*=\s*(\d+)",
            r"\bnum_gpu_blocks\s*=\s*(\d+)",
        ),
        text,
        parse_int,
    )
    kv_cache_tokens = first_match(
        (
            r"GPU KV cache size\s*:\s*([\d_,]+)\s+tokens",
            r"KV cache tokens\s*[:=]\s*([\d_]+)",
        ),
        text,
        parse_int,
    )
    max_concurrency = first_match(
        (
            r"Maximum concurrency for [^\n:]+:\s*([0-9]+(?:\.[0-9]+)?)x",
            r"max concurrency\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)x?",
        ),
        text,
        float,
    )
    max_num_seqs = first_match(
        (r"\bmax_num_seqs\s*=\s*(\d+)",), text, parse_int
    )
    max_num_batched_tokens = first_match(
        (r"\bmax_num_batched_tokens\s*=\s*(\d+)",), text, parse_int
    )
    chunked_prefill = first_match(
        (
            r"\benable_chunked_prefill\s*=\s*(True|False)",
            r"chunked prefill is\s+(enabled|disabled)",
        ),
        text,
        parse_bool,
    )
    moe_backend = first_match(
        (
            r"(?:Using|Selected)\s+([A-Za-z0-9_.+-]+)\s+(?:MoE|Moe)\s+(?:kernel|backend)",
            r"(?:MoE|Moe)\s+(?:kernel|backend)\s*[:=]\s*([A-Za-z0-9_.+-]+)",
            r"Using\s+([A-Za-z0-9_.+-]+)\s+backend\s+for\s+(?:fused\s+)?MoE",
        ),
        text,
    )
    vocab_size = first_match(
        (
            r"\bvocab_size\s*[=:]\s*([\d_]+)",
            r"vocabulary size\s*[:=]\s*([\d_]+)",
        ),
        text,
        parse_int,
    )
    padded_lm_head_size = first_match(
        (
            r"(?:padded\s+)?LM[- ]head(?:\s+vocab(?:ulary)?)?\s+(?:size|dimension)\s*[:=]\s*([\d_]+)",
            r"padded_vocab_size\s*[=:]\s*([\d_]+)",
            r"Padding vocab(?:ulary)? size from [\d_]+ to ([\d_]+)",
        ),
        text,
        parse_int,
    )

    values = {
        "attention_backend": attention_backend,
        "compilation_mode": compilation_mode,
        "compilation_level": compilation_level,
        "cuda_graph_mode": graph_mode,
        "cuda_graph_capture_sizes": capture_sizes,
        "async_scheduling": async_scheduling,
        "fuse_allreduce_rms": fuse_allreduce_rms,
        "kv_cache_block_size": kv_block_size,
        "kv_cache_block_count": kv_block_count,
        "kv_cache_tokens": kv_cache_tokens,
        "max_concurrency": max_concurrency,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "chunked_prefill": chunked_prefill,
        "moe_kernel_or_backend": moe_backend,
        "vocab_size": vocab_size,
        "padded_lm_head_size": padded_lm_head_size,
        "engine_config_line": engine_config_line,
    }
    notes = {
        key: "No matching value was present in the captured log; value was not inferred."
        for key, value in values.items()
        if value is None
    }
    return {"values": values, "field_notes": notes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = parse_engine_log(args.log.read_text(errors="replace"))
        rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(rendered)
        else:
            sys.stdout.write(rendered)
    except OSError as exc:
        print(f"could not parse {args.log}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

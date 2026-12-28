"""CLI entrypoint: ``python -m frontier.flash.compile_lut``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from frontier.flash.lut_compiler import compile_dsv4_flut, compile_standard_flut


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compile Frontier profiling datasets into an immutable .flut binary LUT."
    )
    p.add_argument("--vllm_version", default="v0.28.0", help="Frontier profiling vLLM version")
    p.add_argument("--model", required=True, help="Model name")
    p.add_argument("--device", default="h200", help="Target GPU SKU")
    p.add_argument("--network_device", default="h200_dgx", help="Network SKU for measured collectives")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--dp", type=int, default=4)
    p.add_argument("--ep", type=int, default=32)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--max_num_batched_tokens", type=int, default=4096)
    p.add_argument("--n_estimators", type=int, default=32)
    p.add_argument("--max_depth", type=int, default=12)
    p.add_argument("--n_jobs", type=int, default=4)
    p.add_argument("--frontier_root", default=str(Path(__file__).resolve().parents[2]))
    p.add_argument("--output", required=True, help="Destination .flut path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.frontier_root).resolve()
    out = Path(args.output).resolve()

    if "deepseek-v4" in args.model.lower():
        summary = compile_dsv4_flut(
            frontier_root=root,
            output_path=out,
            vllm_version=args.vllm_version,
            model_name=args.model,
            device=args.device,
            network_device=args.network_device,
            tp=args.tp,
            dp=args.dp,
            ep=args.ep,
            pp=args.pp,
            block_size=args.block_size,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            n_jobs=args.n_jobs,
        )
    else:
        summary = compile_standard_flut(
            frontier_root=root,
            output_path=out,
            vllm_version=args.vllm_version,
            model_name=args.model,
            device=args.device,
            tp=args.tp,
            dp=args.dp,
            ep=args.ep,
            pp=args.pp,
            block_size=args.block_size,
            max_num_batched_tokens=args.max_num_batched_tokens,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            n_jobs=args.n_jobs,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

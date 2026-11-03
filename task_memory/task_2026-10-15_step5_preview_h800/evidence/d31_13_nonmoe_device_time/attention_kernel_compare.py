"""Diagnostic only (D31.13 follow-up 2): profiled Step-5 attention layer vs the native in-model layer.

Usage: attention_kernel_compare.py <step5_attention.csv> <trace root> <native blocks json>... --output <json>

For the FULL-graph DECODE rows at batch 8 and 16, prints per kernel the duration in the profile's
Kineto trace (one replay of the captured layer) next to the mean per layer in the native traces
(`native_block_attribution.py` output, blocks attention_swa and attention_dsa), and per row three
layer times: the Kineto replay span, the single-replay CUDA-event time and the amortized
back-to-back CUDA-event time that Frontier uses as `step5_layer_e2e`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import pandas as pd

NAME_CHARS = 90
BLOCK_BY_VARIANT = {"swa": ("attention_swa", 69), "sparse_gqa": ("attention_dsa", 23)}


def replay_kernels(path: Path) -> tuple[dict, float, int]:
    events = json.loads(path.read_text())["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    durations = defaultdict(float)
    for kernel in kernels:
        durations[kernel["name"][:NAME_CHARS]] += kernel["dur"]
    span = kernels[-1]["ts"] + kernels[-1]["dur"] - kernels[0]["ts"]
    return dict(durations), span, len(kernels)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attention_csv", type=Path)
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("native", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    native = {}
    for path in args.native:
        blocks = json.loads(path.read_text())["summary"]["blocks"]
        for variant, (block, layers) in BLOCK_BY_VARIANT.items():
            native[(path.stem, variant)] = {
                name: 1e3 * ms / layers for name, (ms, _) in blocks[block]["kernels_ms"].items()}
    table = pd.read_csv(args.attention_csv, low_memory=False)
    rows = table[(table.graph_mode == "full") & table.batch_size.isin([8, 16])
                 & table.physical_scope.str.startswith("native_atten")]
    result = []
    for _, row in rows.iterrows():
        trace = args.trace_root / Path(row.trace_path).name
        kernels, span, count = replay_kernels(trace)
        single = json.loads(row.boundary_single_replay_time_stats)["median"]
        entry = {"variant": row.attention_variant, "batch_size": int(row.batch_size),
                 "context_lens": str(row.context_lens)[:40], "trace": trace.name,
                 "kineto_span_us": span, "kineto_kernel_sum_us": sum(kernels.values()),
                 "kineto_kernels": count, "single_replay_cuda_event_us": 1e3 * single,
                 "amortized_layer_e2e_us": 1e3 * row["time_stats.step5_layer_e2e.median"],
                 "kernels_us": kernels}
        result.append(entry)
        print(f"\n{entry['variant']} bs{entry['batch_size']} ctx {entry['context_lens']} ({trace.name})")
        print(f"  Kineto span {span:.2f} us, kernel sum {entry['kineto_kernel_sum_us']:.2f} us ({count} kernels); "
              f"single-replay CUDA event {entry['single_replay_cuda_event_us']:.2f} us; "
              f"amortized layer_e2e {entry['amortized_layer_e2e_us']:.2f} us")
        stems = [stem for stem, variant in native if variant == entry["variant"]]
        names = sorted(set(kernels) | {n for stem in stems for n in native[(stem, entry["variant"])]},
                       key=lambda n: -max([kernels.get(n, 0.0)] + [native[(s, entry["variant"])].get(n, 0.0)
                                                                     for s in stems]))
        print(f"  {'profile':>8} " + " ".join(f"{stem[-12:]:>12}" for stem in stems) + "  kernel")
        for name in names:
            print(f"  {kernels.get(name, 0.0):8.2f} "
                  + " ".join(f"{native[(stem, entry['variant'])].get(name, 0.0):12.2f}" for stem in stems)
                  + f"  {name[:70]}")
        for stem in stems:
            print(f"  native {stem}: kernel sum per layer {sum(native[(stem, entry['variant'])].values()):.2f} us")
    args.output.write_text(json.dumps({"diagnostic_only": True, "rows": result,
                                       "native_us_per_layer": {f"{s}:{v}": k for (s, v), k in native.items()}},
                                      indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

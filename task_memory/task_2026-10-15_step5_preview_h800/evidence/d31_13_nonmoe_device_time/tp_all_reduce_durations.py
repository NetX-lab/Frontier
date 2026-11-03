"""Diagnostic only (D31.13 follow-up 2): native in-model TP all-reduce kernel durations.

Usage: tp_all_reduce_durations.py <compact export .json.gz> --output <json>

For the matched decode steps (same matching as native_block_attribution.py), every TP all-reduce
call of every engine is classified by its block (block_of) and three per-call durations are
collected over the 8 TP ranks: the last rank to enter (its kernel waits for no peer, as on the
native critical path), the mean over the ranks, and the first rank to enter (its kernel includes
the wait for the latest peer). Also reports the entry spread (last minus first start) and the
kernel names. Frontier prices each call with the measured graph-mode benchmark median.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics

from tests.integration.step5_pd import native_decode_critical_path as native

from native_block_attribution import MOE_LAYERS, PREFIX_BLOCKS, block_of


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-clock-offset-us", type=float, default=6000.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.path, "rt") as handle:
        exports = json.load(handle)
    ranks = {(item["dp"], item["tp"]): item["steps"] for item in exports}
    del exports
    groups, _ = native.match_steps(ranks, args.max_clock_offset_us, MOE_LAYERS)
    dp_size = 1 + max(dp for dp, _ in ranks)
    samples = defaultdict(lambda: defaultdict(list))
    names = Counter()
    for group, _ in groups:
        kinds = {rank: native.collective_indices(step["kernels"]) for rank, step in group.items()}
        for dp in range(dp_size):
            members = sorted(rank for rank in group if rank[0] == dp)
            calls = {rank: [i for i, kind in kinds[rank].items() if kind.startswith("tp_")] for rank in members}
            count = len(calls[members[0]])
            if count != len(PREFIX_BLOCKS) + 3 * MOE_LAYERS + 1:
                raise ValueError("Unexpected TP call count for the Step-5 decode layout")
            for ordinal in range(count):
                kernels = [group[rank]["kernels"][calls[rank][ordinal]] for rank in members]
                block = "tail_logits" if ordinal == count - 1 else block_of(ordinal)
                block = {"step_start": "embedding", "moe": "routed_expert"}.get(block, block)
                last = max(kernels, key=lambda kernel: kernel[0])
                first = min(kernels, key=lambda kernel: kernel[0])
                samples[block]["last_entry_us"].append(last[1])
                samples[block]["first_entry_us"].append(first[1])
                samples[block]["mean_over_ranks_us"].append(statistics.fmean(kernel[1] for kernel in kernels))
                samples[block]["entry_spread_us"].append(last[0] - first[0])
                names[last[2][:120]] += 1
    result = {"diagnostic_only": True, "path": str(args.path), "matched_steps": len(groups),
              "kernel_names": dict(names), "blocks": {}}
    for block, values in sorted(samples.items()):
        result["blocks"][block] = {"calls": len(values["last_entry_us"])} | {
            name: {"mean": statistics.fmean(v), "median": statistics.median(v)} for name, v in values.items()}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"matched_steps": len(groups), "kernel_names": dict(names)}, indent=1))
    print(f"{'block':16} {'calls':>6} " + " ".join(f"{n:>24}" for n in
          ("last_entry mean/med", "mean_over_ranks", "first_entry", "entry_spread")))
    for block, row in result["blocks"].items():
        cells = [f"{row[n]['mean']:10.2f}/{row[n]['median']:<10.2f}" for n in
                 ("last_entry_us", "mean_over_ranks_us", "first_entry_us", "entry_spread_us")]
        print(f"{block:16} {row['calls']:6d} " + " ".join(f"{c:>24}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

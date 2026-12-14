"""Attention and routed-expert sweep plans from the scheduler's limits alone.

No measured table, gate scenario or earlier run is read. The rows of an attention plan have a fixed count
per kind of call: one maximin selection over all kinds leaves the decode-only calls, whose work varies in
three counts only, with a few rows out of several hundred. Decode requests of equal context and of unequal
context are separate kinds, because a table with one of them cannot tell the summed context from the longest.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from frontier.operator_work.attention import ATTENTION_WORK_COUNTS
from tests.comparison.calibration.measurement_sweep import generate, tables as t

SEED = t.instrument.SPLIT_SEED
ATTENTION_ROWS = {"decode_equal": 64, "decode_unequal": 64, "single": 64, "multi_prefill": 64, "mixed": 224}
CANDIDATES_PER_ROW = 20
ROUTED_TOKEN_SIZES_PER_DOUBLING = 8
ROUTED_EXPERT_ROUTES = 160


def attention_plan(max_model_len, max_num_seqs, max_num_batched_tokens, rows=ATTENTION_ROWS):
    rng = np.random.default_rng(SEED)
    length, seqs, tokens = max_model_len, max_num_seqs, max_num_batched_tokens

    def log_draw(upper):
        return int(round(np.exp(rng.uniform(0, np.log(upper)))))

    def cached(query, i):
        return [log_draw(length - v + 1) - 1 if i % 3 else 0 for v in query]

    def equal_contexts(count):
        return [log_draw(length - 1)] * count

    def unequal_contexts(count, i):
        """One longest context; the others within a factor of two below it, or anywhere below it."""
        longest = 1 + log_draw(length - 2)
        if i % 2:
            return [longest, *(log_draw(longest - 1) for _ in range(count - 1))]
        return [longest, *map(int, rng.integers(max(1, longest // 2), longest, count - 1))]

    def decode_equal(_):
        return [], [], equal_contexts(log_draw(seqs))

    def decode_unequal(i):
        return [], [], unequal_contexts(1 + log_draw(seqs - 1), i)

    def single(i):
        query = [log_draw(min(length, tokens))]
        return query, cached(query, i), []

    def multi_prefill(i):
        count = 1 + log_draw(seqs - 1)
        query = [log_draw(min(length, tokens // count)) for _ in range(count)]
        return query, cached(query, i), []

    def mixed(i):
        count = log_draw(seqs - 1)
        decode = log_draw(seqs - count)
        query = [log_draw(min(length, (tokens - decode) // count)) for _ in range(count)]
        contexts = equal_contexts(decode) if i % 2 == 0 or decode == 1 else unequal_contexts(decode, i // 2)
        return query, cached(query, i), contexts

    full = tokens // length
    anchors = {
        "decode_equal": [([], [], [1]), ([], [], [length - 1] * seqs)],
        "decode_unequal": [([], [], [1, length - 1])],
        "single": [([1], [0], []), ([length], [0], []), ([1], [length - 1], [])],
        "multi_prefill": [
            ([1, 1], [0, 0], []),
            ([length] * full, [0] * full, []),
            ([tokens // seqs] * seqs, [length - tokens // seqs] * seqs, []),
        ],
        "mixed": [([1], [0], [1]), ([3, 1], [2, 5], [7, 1])],
    }
    draws = dict(
        decode_equal=decode_equal, decode_unequal=decode_unequal, single=single, multi_prefill=multi_prefill, mixed=mixed
    )
    seen = set()
    plan = []
    for kind, count in rows.items():
        layouts = {}
        for q, c, d in [*anchors[kind], *(draws[kind](i) for i in range(CANDIDATES_PER_ROW * count))]:
            row = t.attention_row(list(map(int, q)), list(map(int, c)), list(map(int, d)))
            if row["sweep_row_id"] not in seen:
                layouts.setdefault(row["sweep_row_id"], row)
        candidates = list(layouts.values())
        work = pd.DataFrame(map(t.attention_geometry, candidates))
        chosen = t.design_order(work, ATTENTION_WORK_COUNTS, count, range(len(anchors[kind])))
        plan.extend(candidates[i] for i in chosen)
        seen.update(candidates[i]["sweep_row_id"] for i in chosen)
    return plan


def routed_token_sizes(max_tokens):
    """Every size up to one doubling step, then a fixed number of sizes per doubling, and the limit."""
    step = ROUTED_TOKEN_SIZES_PER_DOUBLING
    sizes = set(range(1, step + 1)) | {max_tokens}
    scale = 1
    while step * scale < max_tokens:
        sizes.update(m * scale for m in range(step, 2 * step) if m * scale < max_tokens)
        scale *= 2
    return sorted(sizes)


def routed_expert_plan(num_experts, experts_per_token, max_routed_tokens, expert_parallel_size):
    routes = generate.moe_routes(
        num_experts, experts_per_token, routed_token_sizes(max_routed_tokens), ROUTED_EXPERT_ROUTES
    )
    return generate.with_profiled_ranks(routes, num_experts, experts_per_token, expert_parallel_size)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="sweep file to write")
    kinds = cli.add_subparsers(dest="kind", required=True)
    attention = kinds.add_parser("attention")
    for limit in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        attention.add_argument(f"--{limit}", type=int, required=True)
    routed = kinds.add_parser("routed_experts")
    for limit in ("num_experts", "experts_per_token", "max_routed_tokens", "expert_parallel_size"):
        routed.add_argument(f"--{limit}", type=int, required=True)
    args = cli.parse_args()
    if args.kind == "attention":
        plan = {"rows": attention_plan(args.max_model_len, args.max_num_seqs, args.max_num_batched_tokens)}
    else:
        plan = {
            "routes": routed_expert_plan(
                args.num_experts, args.experts_per_token, args.max_routed_tokens, args.expert_parallel_size
            )
        }
    generate.dump(args.output, plan)


if __name__ == "__main__":
    main()

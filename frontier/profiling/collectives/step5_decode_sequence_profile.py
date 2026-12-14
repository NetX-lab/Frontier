"""Pure per-layer P1/native rule comparisons on compact profiler exports.

The task analyzer supplies native_decode_critical_path.collective_indices and
uses its match_steps/engine_phases as the native reference. The benchmark can
also compute the same rule comparison on its one-replay aligned exports.
"""
from __future__ import annotations

from collections import defaultdict
import statistics
import re

from frontier.profiling.collectives.step5_decode_sequence import (
    COMBINE, COMBINE_OP, DISPATCH_OP, KERNEL_COUNTS, LOGITS_OP, TP_OP,
)


def collective_indices(kernels: list) -> dict:
    """Native names in the P1 profiler, retaining full kernel indices."""
    last_combine = max((i for i, k in enumerate(kernels) if "ReduceScatter" in k[2]), default=-1)
    result = {}
    for i, (_, _, name, category) in enumerate(kernels):
        if category == "kernel" and "allreduce_fusion_kernel_oneshot_lamport" in name:
            result[i] = "tp_all_reduce"
        elif "AllGather" in name:
            result[i] = "tp_all_gather" if i > last_combine else "dp_all_gather"
        elif "ReduceScatter" in name:
            result[i] = "dp_reduce_scatter"
    return result


def kernel_identity(exports: list) -> list[dict]:
    from frontier.profiling.collectives.vllm_collective_benchmark import COMMUNICATOR_KERNEL_MARKERS
    patterns = {marker: re.compile(r"(?<!\w)" + re.escape(marker) + r"(?!\w)") for marker in KERNEL_COUNTS}
    errors = []
    for rank in exports:
        for step_index, step in enumerate(rank["steps"]):
            counts = {marker: sum(bool(pattern.search(k[2])) and k[3] == "kernel" for k in step["kernels"])
                      for marker, pattern in patterns.items()}
            # Alternative communication kernels cannot hide next to the expected
            # set. The native collective classifier must also see 450 calls.
            unexpected = [k[2] for k in step["kernels"] if k[3] == "kernel"
                and any(marker in k[2].lower() for markers in COMMUNICATOR_KERNEL_MARKERS.values() for marker in markers)
                and not any(pattern.search(k[2]) for pattern in patterns.values())]
            if (counts != KERNEL_COUNTS or unexpected or
                    len(collective_indices(step["kernels"])) != sum(KERNEL_COUNTS.values())):
                errors.append(dict(dp=rank["dp"], tp=rank["tp"], step=step_index,
                                   counts=counts, unexpected_kernels=unexpected))
    return errors


def _clipped_dp(kernels: list, previous_index: int, tp_index: int,
                previous_end: float, kinds: dict) -> dict:
    """Same ordered union/clipping as native engine_phases (including compute).

    Non-DP kernels advance the accounted frontier too, so native compute/DP
    overlap remains excluded rather than silently charging the entire DP span.
    """
    front, limit = previous_end, kernels[tp_index][0]
    result = defaultdict(float)
    for index in range(previous_index + 1, tp_index):
        start, duration, _, _ = kernels[index]
        stop = min(start + duration, limit)
        start = max(start, previous_end)
        if stop <= start:
            continue
        advance = max(0., stop - max(start, front))
        kind = kinds.get(index)
        if kind and kind.startswith("dp_"):
            result[kind] += advance
        front = max(front, stop)
    return result


def profiled_group_statistics(group: dict, layer_dispatch: tuple[str, ...], *,
                              classify=collective_indices) -> dict:
    """Mean per call over its layers, then mean over TP groups for one replay.

    References are rank-local previous TP ends. The native selection uses the
    shared-clock TP start; clipping also uses the previous TP group endpoint.
    Both raw and overlap-free values are retained for each selected rank.
    """
    # The model planner validates the dense-prefix count. For native or
    # synthetic compact inputs, infer it from the first dispatch and require
    # every rank to have the identical complete layer skeleton.
    first_kinds = list(classify(next(iter(group.values()))["kernels"]).values())
    prefix = first_kinds.index("dp_all_gather")
    layer_ops = (DISPATCH_OP, COMBINE_OP, TP_OP, TP_OP, TP_OP)
    expected = [TP_OP] * prefix + [op for _ in layer_dispatch for op in layer_ops] + [LOGITS_OP]
    kind_to_op = {"tp_all_reduce": TP_OP, "dp_all_gather": DISPATCH_OP,
                  "dp_reduce_scatter": COMBINE_OP, "tp_all_gather": LOGITS_OP}
    indices, kinds = {}, {}
    for rank, step in group.items():
        kinds[rank] = classify(step["kernels"])
        indices[rank] = list(kinds[rank])
        if [kind_to_op[k] for k in kinds[rank].values()] != expected:
            raise ValueError("Profiled collective sequence differs from the planned native order")
    group_prices = {rule: {domain: defaultdict(list) for domain in ("raw", "clipped")}
                    for rule in ("p1", "native")}
    selections, reference_spreads, tp_durations, tp_calls = [], [], [], []
    for dp in sorted({rank[0] for rank in group}):
        members = sorted(rank for rank in group if rank[0] == dp)
        layer_values = {rule: {domain: defaultdict(list) for domain in ("raw", "clipped")}
                        for rule in group_prices}
        for layer, dispatch in enumerate(layer_dispatch):
            ordinal = prefix + len(layer_ops) * layer
            kernels = {r: group[r]["kernels"] for r in members}
            refs = {r: sum(kernels[r][indices[r][ordinal - 1]][:2]) for r in members}
            combines = {r: kernels[r][indices[r][ordinal + 1]] for r in members}
            tp_starts = {r: kernels[r][indices[r][ordinal + 2]][0] for r in members}
            selected = {"p1": max(members, key=lambda r: sum(combines[r][:2]) - refs[r]),
                        "native": max(members, key=lambda r: tp_starts[r])}
            reference_spreads.append(max(refs.values()) - min(refs.values()))
            selections.append(dict(dp=dp, layer=layer, p1_rank=selected["p1"][1],
                                   native_rank=selected["native"][1]))
            for rule, rank in selected.items():
                dispatch_kernel = kernels[rank][indices[rank][ordinal]]
                layer_values[rule]["raw"][dispatch].append(dispatch_kernel[1])
                layer_values[rule]["raw"][COMBINE].append(combines[rank][1])
                clipped = _clipped_dp(kernels[rank], indices[rank][ordinal - 1],
                    indices[rank][ordinal + 2], max(refs.values()), kinds[rank])
                layer_values[rule]["clipped"][dispatch].append(clipped["dp_all_gather"])
                layer_values[rule]["clipped"][COMBINE].append(clipped["dp_reduce_scatter"])
                if rule == "p1":
                    tp_durations.append(kernels[rank][indices[rank][ordinal + 2]][1])
            # All three TP reductions are diagnostic; no sequence TP point is
            # appended to a candidate table.
        for ordinal, kind in enumerate(kinds[members[0]].values()):
            if kind != "tp_all_reduce":
                continue
            selected = max(members, key=lambda r: group[r]["kernels"][indices[r][ordinal]][0])
            tp_calls.append(dict(dp=dp, position=ordinal, critical_rank=selected[1],
                                 duration_us=group[selected]["kernels"][indices[selected][ordinal]][1]))
        for rule, domains in layer_values.items():
            for domain, calls in domains.items():
                for call, values in calls.items():
                    group_prices[rule][domain][call].append(statistics.fmean(values))
    return {**{rule: {domain: {call: statistics.fmean(values) for call, values in calls.items()}
                      for domain, calls in domains.items()} for rule, domains in group_prices.items()},
            "critical_ranks": selections,
            "rule_disagreement_fraction": statistics.fmean(s["p1_rank"] != s["native_rank"] for s in selections),
            "reference_spread_p50_us": statistics.median(reference_spreads),
            "reference_spread_max_us": max(reference_spreads),
            "critical_tp_all_reduce_mean_us": statistics.fmean(tp_durations),
            "tp_all_reduce_critical_calls": tp_calls}


def profiled_replay_statistics(exports: list, layer_dispatch: tuple[str, ...]) -> dict:
    group = {(r["dp"], r["tp"]): r["steps"][0] for r in exports}
    if len(group) != len(exports) or any(len(r["steps"]) != 1 for r in exports):
        raise ValueError("Expected one step per rank in a profiled replay")
    return profiled_group_statistics(group, layer_dispatch)

"""Estimate the DECODE TPOT effect of switching Frontier from balanced to position_cyclic routing.

D31.12, CPU only, no Simulator run. The native per-token timestamps of the formal repetitions
give the set of decoding requests and their context lengths at each instant. For each sampled
instant this script computes the per-EP-rank expert counts with Frontier's own count functions
(position_cyclic_expert_counts, materialize_expert_token_counts, contiguous ownership) and prices
the slowest rank of every MoE layer from measured grouped-GEMM medians:

  routing-only: both routings priced by active local experts from the measured position_cyclic
                DECODE table (D31.11 inputs02), so only the routing differs;
  switch:       position_cyclic priced as above, balanced priced from the merged04 table at the
                padded gathered width, which is the data the current balanced profile fits.

Usage: estimate01.py <h200_64|h200_32> <output.json>
"""
import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from frontier.moe_ep_workload import build_contiguous_expert_ownership, materialize_expert_token_counts
from frontier.moe_routing_policy import TokenInterval, position_cyclic_expert_counts

CASES = {
    'h200_64': dict(dp=4, ep=32, stage='h200_64_sweep02'),
    'h200_32': dict(dp=2, ep=16, stage='h200_32_sweep03'),
}
EXPERTS, TOP_K, PROMPT = 352, 8, 6144
LAYER_GROUPS = {'3-87': 85, '88-90': 3}
CAPTURE_SIZES = [1, 2, 4] + list(range(8, 257, 8))
SAMPLE_S = 0.025
POSITION_TABLE = '/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/{case}/inputs02/decode/moe_kernel_only.csv.gz'
BALANCED_TABLE = '/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/moe_kernel_only.csv'
NATIVE = '/data/ycfeng/tmp/step5_d31_workload_20261027/{stage}/stage/evidence/replay/client_requests.jsonl'
NATIVE_METRICS = ('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/'
                  'evidence/d31_{stage}_native_metrics.json')
GEMM = 'time_stats.moe_grouped_gemm.median'


def position_price_table(case, local_experts):
    """Median grouped-GEMM microseconds by (layer group, active local experts), linearly filled."""
    table = pd.read_csv(POSITION_TABLE.format(case=case))
    table = table[table[GEMM].notna()].copy()
    table['active'] = [sum(1 for c in json.loads(v) if c) for v in table['expert_token_counts']]
    prices, observed = {}, {}
    for group in LAYER_GROUPS:
        rows = table[table['moe_layer_ids'] == group]
        medians = rows.groupby('active')[GEMM].median() * 1e3
        observed[group] = {int(k): round(float(v), 2) for k, v in medians.items()}
        prices[group] = np.interp(np.arange(local_experts + 1), medians.index.to_numpy(), medians.to_numpy())
    return prices, observed


def balanced_price_table(ep):
    """Median merged04 grouped-GEMM microseconds by gathered width for each layer group."""
    table = pd.read_csv(BALANCED_TABLE)
    table = table[(table['expert_parallel_size'] == ep) & (table['num_tokens'] <= 1024)]
    out = {}
    for group in LAYER_GROUPS:
        medians = table[table['moe_layer_ids'] == group].groupby('num_tokens')[GEMM].median() * 1e3
        out[group] = (medians.index.to_numpy(), medians.to_numpy())
    return out


def native_requests(stage, repeat):
    """Per-request cumulative-token timelines of one repetition (formal and warmup requests)."""
    requests, window = [], [math.inf, -math.inf]
    with open(NATIVE.format(stage=stage)) as source:
        for line in source:
            row = json.loads(line)
            if row['repeat'] != repeat or row['segment'] not in ('formal', 'warmup'):
                continue
            assert row['num_prefill_tokens'] == PROMPT and row['generated_token_count'] == 1024
            times = np.array([d['monotonic'] for d in row['token_id_deltas']])
            cumulative = np.cumsum([len(d['token_ids']) for d in row['token_id_deltas']])
            assert cumulative[-1] == 1024
            requests.append((times, cumulative))
            if row['segment'] == 'formal':
                window[0] = min(window[0], times[0])
                window[1] = max(window[1], times[-1])
    return requests, window


def padded_width(live, dp):
    lane = math.ceil(live / dp)
    return dp * CAPTURE_SIZES[bisect.bisect_left(CAPTURE_SIZES, lane)]


def per_rank_active(counts, ownership, ep):
    active = [0] * ep
    for expert, count in counts.items():
        if count:
            active[ownership[expert]] += 1
    return active


def main(case, output):
    spec = CASES[case]
    dp, ep = spec['dp'], spec['ep']
    local = EXPERTS // ep
    ownership = build_contiguous_expert_ownership(EXPERTS, ep)
    uniform = {expert: 1.0 for expert in range(EXPERTS)}
    position_prices, observed = position_price_table(case, local)
    balanced_widths = balanced_price_table(ep)
    balanced_by_width = {}
    samples = []
    for repeat in (1, 2, 3):
        requests, (start, stop) = native_requests(spec['stage'], repeat)
        for t in np.arange(start, stop, SAMPLE_S):
            contexts = []
            for times, cumulative in requests:
                if times[0] <= t < times[-1]:
                    generated = int(cumulative[np.searchsorted(times, t, side='right') - 1])
                    contexts.append(PROMPT + generated - 1)
            if not contexts:
                continue
            live = len(contexts)
            width = padded_width(live, dp)
            position = per_rank_active(position_cyclic_expert_counts(
                [TokenInterval(c, 1) for c in contexts], TOP_K, EXPERTS), ownership, ep)
            if width not in balanced_by_width:
                balanced_by_width[width] = per_rank_active(materialize_expert_token_counts(
                    routing_ratios=uniform, total_routed_assignments=width * TOP_K, total_expert_num=EXPERTS), ownership, ep)
            balanced = balanced_by_width[width]
            routing_only = switch = 0.0
            for group, layers in LAYER_GROUPS.items():
                price = position_prices[group]
                position_us = max(price[a] for a in position)
                routing_only += layers * (position_us - max(price[a] for a in balanced))
                switch += layers * (position_us - float(np.interp(width, *balanced_widths[group])))
            samples.append((live, width, max(position), max(balanced), routing_only, switch))
    data = np.array(samples)
    tpot_ms = json.loads(Path(NATIVE_METRICS.format(stage=spec['stage'])).read_text())['pooled_latencies']['tpot_ms']['mean']
    result = dict(
        case=case, dp=dp, ep=ep, local_experts=local, samples=len(data), sample_interval_s=SAMPLE_S,
        live_requests=dict(mean=float(data[:, 0].mean()), p50=float(np.median(data[:, 0])), max=int(data[:, 0].max())),
        padded_width=dict(mean=float(data[:, 1].mean()), max=int(data[:, 1].max())),
        max_rank_active_position=dict(mean=float(data[:, 2].mean()), min=int(data[:, 2].min()),
                                      share_full=float((data[:, 2] == local).mean())),
        max_rank_active_balanced=dict(mean=float(data[:, 3].mean()), min=int(data[:, 3].min())),
        routing_only_delta_ms_per_step=dict(mean=float(data[:, 4].mean() / 1e3), p05=float(np.percentile(data[:, 4], 5) / 1e3),
                                            p95=float(np.percentile(data[:, 4], 95) / 1e3)),
        switch_delta_ms_per_step=dict(mean=float(data[:, 5].mean() / 1e3), p05=float(np.percentile(data[:, 5], 5) / 1e3),
                                      p95=float(np.percentile(data[:, 5], 95) / 1e3)),
        native_tpot_mean_ms=tpot_ms,
        routing_only_delta_pct_of_native_tpot=float(data[:, 4].mean() / 1e3 / tpot_ms * 100),
        switch_delta_pct_of_native_tpot=float(data[:, 5].mean() / 1e3 / tpot_ms * 100),
        position_gemm_us_by_active=observed,
    )
    Path(output).write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

"""Pure decode sequence planning and rank-local statistics (D31.13 design v2).

CUDA execution lives in step5_decode_sequence_runner. No simulator configuration or
measured-backend contract is changed by this optional profiling mode.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import statistics

from frontier.profiling.collectives.vllm_forward_collectives import (
    CollectiveCall, ForwardScenario, ModelShape, ServingParallelism, call_bytes,
    forward_collectives,
)

# Design §3.2: complete control plan, with host sync excluded from the graph.
NATIVE_CALL_NAMES = (
    "embedding_all_reduce", "attention_all_reduce", "dense_down_proj_all_reduce",
    "shared_expert_down_proj_all_reduce", "moe_dispatch_all_gatherv_fp8",
    "moe_dispatch_all_gatherv_bf16", "moe_combine_reduce_scatterv",
    "routed_expert_all_reduce", "logits_all_gather", "dp_batch_sync_all_reduce",
)
FP8_DISPATCH, BF16_DISPATCH, COMBINE = NATIVE_CALL_NAMES[4:7]
EXPORTED_CALLS = (FP8_DISPATCH, BF16_DISPATCH, COMBINE)
TP_OP, DISPATCH_OP, COMBINE_OP, LOGITS_OP = (
    "tp_all_reduce", "dp_dispatch", "dp_combine", "tp_logits_all_gather")
# Design §§3.2, 3.6, 4: Step-5 P1 supported geometry and measurement coverage.
POSITION_COUNTS = {TP_OP: 273, DISPATCH_OP: 88, COMBINE_OP: 88, LOGITS_OP: 1}
CALL_COUNTS = {FP8_DISPATCH: 85, BF16_DISPATCH: 3, COMBINE: 88}
WIDTHS = (1, 2, 4, 8, 16, 24, 32)
TP_SIZE = 8
DP_SIZES = (2, 4)
WARMUP_REPLAYS, MEASURED_REPLAYS, PASSES, PROFILE_REPLAYS = 3, 30, 3, 5
CONTROL_CALLS_PER_REPEAT = 5
SENSITIVITY_SCALES = ((.5, 1.), (2., 1.), (1., .5), (1., 2.))
EVENT_NAMES = ("ref", "a0", "a1", "r0", "r1", "t1")
# Design §3.3 preflight. No fallback to another timing domain is permitted.
PREFLIGHT_SLEEP_US = 500.
PREFLIGHT_DELAYS_US = (200., 500., 1000., 2000., 4000.)
PREFLIGHT_RELATIVE_TOLERANCE = .01
PREFLIGHT_OFFSET_TOLERANCE_US = 5.
# Design §4 A1–A7, respectively.
CV_LIMIT, GRAPH_LIMIT, ATTRIBUTION_LIMIT, RULE_LIMIT, SENSITIVITY_LIMIT = (
    .05, .02, .03, .02, .05)
# Design §4 A3: exact native namespaces, permitting template/type suffixes.
KERNEL_COUNTS = {
    "ncclDevKernel_AllGather_RING_LL": 89,
    "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL": 88,
    "allreduce_fusion_kernel_oneshot_lamport": 273,
}


@dataclass(frozen=True)
class SequencePosition:
    op: str
    gap_before_us: float
    call: CollectiveCall
    layer: int | None = None


@dataclass(frozen=True)
class SequenceCase:
    scenario: ForwardScenario
    positions: tuple[SequencePosition, ...]
    layer_dispatch: tuple[str, ...]
    spin_scale: float = 1.
    expert_gap_scale: float = 1.

    @property
    def key(self) -> str:
        return f"{self.scenario.name}:spin={self.spin_scale:g}:expert={self.expert_gap_scale:g}"

    @property
    def baseline(self) -> bool:
        return self.spin_scale == self.expert_gap_scale == 1.

    def gap_us(self, position: SequencePosition) -> float:
        return (position.gap_before_us * self.spin_scale *
                (self.expert_gap_scale if position.op == COMBINE_OP else 1.))

    def describe(self) -> dict:
        counts = Counter(p.call.name for p in self.positions if p.op != TP_OP)
        counts[TP_OP] = sum(p.op == TP_OP for p in self.positions)
        return {"case": self.key, "scenario": self.scenario.name,
                "positions": len(self.positions), "position_counts_per_call": dict(counts),
                # fsum is exactly rounded on every Python version; the built-in
                # float sum changed in 3.12, and the CPU analyzer compares this
                # value with the plan recorded inside the GPU image.
                "gap_total_us": math.fsum(self.gap_us(p) for p in self.positions),
                "spin_scale": self.spin_scale, "expert_gap_scale": self.expert_gap_scale}


def map_sequence(template: dict, model: ModelShape, parallel: ServingParallelism,
                 scenario: ForwardScenario, calls: list[CollectiveCall], *,
                 spin_scale: float = 1., expert_gap_scale: float = 1.) -> SequenceCase:
    """Validate native skeleton and map its dispatch ordinals through model layers."""
    if (model.model_type != "step5" or parallel.tensor_parallel_size != TP_SIZE
            or parallel.data_parallel_size not in DP_SIZES):
        raise ValueError("P1 sequence requires Step5 TP8 and DP2 or DP4")
    scenario.validate(parallel)
    if not scenario.cuda_graph or len(set(scenario.tokens_per_dp_rank)) != 1:
        raise ValueError("Sequence requires a uniform-row CUDA graph scenario")
    if scenario.active_dp_rails not in (None, tuple(range(TP_SIZE))):
        raise ValueError("Every rank must participate in every sequence call (all 8 DP rails)")
    if any(not math.isfinite(s) or s <= 0 for s in (spin_scale, expert_gap_scale)):
        raise ValueError("Sequence gap scales must be finite and positive")
    by_name = {c.name: c for c in calls}
    if len(by_name) != len(calls) or set(by_name) != set(NATIVE_CALL_NAMES):
        raise ValueError("decode_sequence requires all ten native_call_names, including logits and host sync")
    device_calls = [c for c in calls if c.op != "cpu_all_reduce"]
    if any(len(c.shard_rows) != parallel.world_size or min(c.shard_rows) <= 0
           for c in device_calls):
        raise ValueError("Every rank must participate in every sequence call")
    if any(len(set(c.shard_rows)) != 1 for c in device_calls):
        raise ValueError("Every sequence call must have uniform rank rows")
    tp_calls = [c for c in calls if c.group == "tp" and c.op == "all_reduce"]
    geometries = {(c.dim, c.columns, c.dtypes,
                   tuple(call_bytes(c, parallel, r) for r in range(parallel.world_size)))
                  for c in tp_calls}
    if len(geometries) != 1:
        raise ValueError("Planned TP all-reduce calls must have identical bytes and layouts")
    planned = {TP_OP: sum(c.calls_per_forward for c in tp_calls),
               DISPATCH_OP: sum(by_name[n].calls_per_forward for n in EXPORTED_CALLS[:2]),
               COMBINE_OP: by_name[COMBINE].calls_per_forward,
               LOGITS_OP: by_name["logits_all_gather"].calls_per_forward}
    if planned != POSITION_COUNTS or any(by_name[n].calls_per_forward != count
                                        for n, count in CALL_COUNTS.items()):
        raise ValueError(f"Planned calls_per_forward differ from P1 counts: {planned}")
    entries = template.get("positions", [])
    if Counter(p["op"] for p in entries) != Counter(planned):
        raise ValueError("Template position counts differ from planned calls_per_forward")
    # Native dense prefix followed by one dispatch/combine and three TP calls
    # per backbone MoE layer; validate order as well as the aggregate counts.
    layers = model.moe_layer_ids()
    prefix = planned[TP_OP] - 3 * len(layers)
    expected_ops = ([TP_OP] * prefix +
                    [op for _ in layers for op in (DISPATCH_OP, COMBINE_OP, TP_OP, TP_OP, TP_OP)] +
                    [LOGITS_OP])
    if [p["op"] for p in entries] != expected_ops:
        raise ValueError("Native sequence order requires combine directly followed by TP all-reduce")
    gaps = [float(p["gap_before_us"]) for p in entries]
    if any(not math.isfinite(g) or g < 0 for g in gaps) or gaps[0] != 0:
        raise ValueError("Template gaps must be finite and nonnegative; first gap must be zero")
    dispatches = tuple(FP8_DISPATCH if layer in model.fp8_moe_layers else BF16_DISPATCH
                       for layer in layers)
    if Counter(dispatches) != Counter({n: CALL_COUNTS[n] for n in dispatches}):
        raise ValueError("Model FP8/BF16 layer counts differ from the dispatch plan")
    positions, ordinal = [], -1
    for entry, gap in zip(entries, gaps):
        op = entry["op"]
        if op == DISPATCH_OP:
            ordinal += 1
        name = (dispatches[ordinal] if op == DISPATCH_OP else COMBINE if op == COMBINE_OP
                else "logits_all_gather" if op == LOGITS_OP else tp_calls[0].name)
        # Logits is outside native model-forward capture but part of the design's
        # diagnostic whole sequence. Its original control remains eager.
        positions.append(SequencePosition(op, gap, replace(by_name[name], captured=True),
                                          ordinal if op in (DISPATCH_OP, COMBINE_OP) else None))
    return SequenceCase(scenario, tuple(positions), dispatches, spin_scale, expert_gap_scale)


def sequence_cases(config: dict, model: ModelShape, parallel: ServingParallelism,
                   scenarios: list[ForwardScenario], config_path: Path) -> list[SequenceCase]:
    section = config.get("decode_sequence")
    if section is None:
        return []
    expected_settings = dict(warmup_calls=WARMUP_REPLAYS, repeats=MEASURED_REPLAYS,
                             passes=PASSES, calls_per_repeat=CONTROL_CALLS_PER_REPEAT)
    if any(config.get(k) != v for k, v in expected_settings.items()):
        raise ValueError(f"P1 run settings (§3.6) require {expected_settings}")
    names = config["grid"].get("native_call_names", [])
    if isinstance(names, str) or len(names) != len(NATIVE_CALL_NAMES) or set(names) != set(NATIVE_CALL_NAMES):
        raise ValueError("decode_sequence requires all ten native_call_names")
    template_path = Path(section["template"])
    if not template_path.is_absolute():
        template_path = config_path.parent / template_path
    template = json.loads(template_path.read_text())
    by_name = {s.name: s for s in scenarios}
    if len(by_name) != len(scenarios):
        raise ValueError("Sequence scenarios must have distinct names")
    result = []
    for entry in section["cases"]:
        if entry["scenario"] not in by_name:
            raise ValueError(f"Unknown sequence scenario {entry['scenario']!r}")
        scenario = by_name[entry["scenario"]]
        result.append(map_sequence(template, model, parallel, scenario,
            forward_collectives(model, parallel, scenario, native_call_names=names),
            spin_scale=float(entry.get("spin_scale", 1.)),
            expert_gap_scale=float(entry.get("expert_gap_scale", 1.))))
    if not result or len({c.key for c in result}) != len(result):
        raise ValueError("Sequence cases must be nonempty and distinct")
    return result


def sample_statistics(values: list[float]) -> dict:
    if len(values) < 2 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Statistics require at least two finite nonnegative replays")
    ordered = sorted(values)
    mean, std = statistics.fmean(values), statistics.stdev(values)
    return dict(median_us=statistics.median(values), mean_us=mean, std_us=std,
                min_us=min(values), max_us=max(values),
                p10_us=ordered[int(.1 * len(ordered))], p90_us=ordered[int(.9 * len(ordered))],
                cv=std / mean if mean else float("inf"))


def replay_statistics(ranks: list[dict], layer_dispatch: tuple[str, ...], *,
                      tp_size: int, dp_size: int) -> dict:
    """Select largest r1−ref, using only intervals on each rank's own clock."""
    if len(ranks) != tp_size * dp_size:
        raise ValueError("Expected every DP/TP rank for one replay")
    by_rank = {r["rank"]: r for r in ranks}
    if set(by_rank) != set(range(tp_size * dp_size)):
        raise ValueError("Missing or duplicate replay rank")
    metrics, group_prices, selected = defaultdict(list), defaultdict(list), []
    for r in ranks:
        if len(r["layers"]) != len(layer_dispatch):
            raise ValueError("Missing MoE layer event offsets")
        for l in r["layers"]:
            offsets = [l[e] for e in EVENT_NAMES]
            if any(not math.isfinite(t) for t in offsets) or not (0 <= min(offsets) <= max(offsets) <= r["outer_us"]):
                raise ValueError("In-graph offsets must be finite and inside the outer window")
            if offsets != sorted(offsets):
                raise ValueError("Timed event offsets are not ordered")
    for dp in range(dp_size):
        members = [by_rank[dp * tp_size + tp] for tp in range(tp_size)]
        prices = defaultdict(list)
        for layer, dispatch_call in enumerate(layer_dispatch):
            critical_rank = max(members, key=lambda r: r["layers"][layer]["r1"] - r["layers"][layer]["ref"])
            l = critical_rank["layers"][layer]
            selected.append(dict(dp=dp, layer=layer, critical_rank=critical_rank["rank"]))
            prices[dispatch_call].append(l["a1"] - l["a0"])
            prices[COMBINE].append(l["r1"] - l["r0"])
            metrics["critical_tp_wait_us"].append(l["t1"] - l["r1"])
            for rank in members:
                offsets = rank["layers"][layer]
                for key, value in (
                    ("rank_mean_dispatch_us", offsets["a1"] - offsets["a0"]),
                    ("rank_mean_combine_us", offsets["r1"] - offsets["r0"]),
                    ("tp_wait_us", offsets["t1"] - offsets["r1"]),
                    ("dispatch_sleep_us", offsets["a0"] - offsets["ref"]),
                    ("expert_sleep_us", offsets["r0"] - offsets["a1"])):
                    metrics[key].append(value)
            if layer == 0:
                metrics["first_dispatch_us"].append(l["a1"] - l["a0"])
                metrics["first_combine_us"].append(l["r1"] - l["r0"])
        for name, values in prices.items():
            group_prices[name].append(statistics.fmean(values))
    return {"calls": {n: statistics.fmean(v) for n, v in group_prices.items()},
            "critical_ranks": selected,
            "diagnostics": {n: statistics.fmean(v) for n, v in metrics.items()}}


def sequence_summary(record: dict, values: list[float], case: SequenceCase, pass_index: int,
                     kernels: list[str]) -> dict:
    """Same identity/byte schema as summarize, with sample std and sequence domain."""
    from frontier.profiling.collectives.vllm_collective_benchmark import actual_communicator
    row = {k: v for k, v in record.items() if k != "shard_rows"}
    for field in ("tokens_per_dp_rank", "useful_tokens_per_dp_rank", "padded_tokens_per_dp_rank",
                  "columns", "participating_ranks"):
        row[field] = "/".join(map(str, row[field]))
    row["dtypes"] = ";".join(row["dtypes"])
    row["group_ranks"] = json.dumps(row["group_ranks"])
    return {**row, "pass": pass_index, "case": case.key, "cuda_graph": True,
            "timing_domain": "decode_sequence_critical_rail", "concurrent_dp_rails": TP_SIZE,
            "spin_scale": case.spin_scale, "expert_gap_scale": case.expert_gap_scale,
            "communicator": actual_communicator(record["op"], kernels),
            "kernels": ";".join(kernels), **sample_statistics(values)}


def validate_preflight(readings: list[dict]) -> dict:
    if len(readings) != len(PREFLIGHT_DELAYS_US):
        raise ValueError("Preflight requires every delayed replay")
    previous = None
    for row, delay in zip(readings, PREFLIGHT_DELAYS_US):
        if row["delay_us"] != delay:
            raise ValueError("Unexpected preflight delay")
        e0, e1, end = (row[k] for k in ("e0_us", "e1_us", "outer_us"))
        if not all(math.isfinite(t) for t in (e0, e1, end)) or not 0 <= e0 <= e1 <= end:
            raise ValueError("Preflight outer-relative offsets are not finite/ordered")
        if abs((e1 - e0) / PREFLIGHT_SLEEP_US - 1) > PREFLIGHT_RELATIVE_TOLERANCE:
            raise ValueError("Preflight captured sleep interval is outside 1%")
        if previous:
            delta = delay - previous["delay_us"]
            if abs((e0 - previous["e0_us"]) - delta) > (
                    PREFLIGHT_RELATIVE_TOLERANCE * delta + PREFLIGHT_OFFSET_TOLERANCE_US):
                raise ValueError("Preflight captured offsets did not refresh with the outer delay")
        previous = row
    return {"passed": True, "external_events": True, "readings": readings}


def step_delta_us(fp8_delta: float, bf16_delta: float, combine_delta: float) -> float:
    """Design §5.4: direct fixed-width component change, not workload TPOT."""
    return (CALL_COUNTS[FP8_DISPATCH] * fp8_delta + CALL_COUNTS[BF16_DISPATCH] * bf16_delta
            + CALL_COUNTS[COMBINE] * combine_delta)

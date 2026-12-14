"""Select measured MoE supplements from a completed balanced-source coverage run.

Exact source keys and empty launches are mandatory. Remaining ordered counts
are checked with the runtime count domain; an unsupported point adds an actual
recorded input, never a synthetic count observation. This is a measurement plan,
not admission of new observations or coverage of a position-priced schedule.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass, field, replace
import gzip
import hashlib
import json
from pathlib import Path

from frontier.config import ReplicaConfig
from frontier.execution_time_predictor.moe_operator_curves import MoECountDomain
from frontier.profiling.moe.inputs import SCHEMA_VERSION, read_routing_profile_inputs
from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
from frontier.types import MeasurementType
from tests.integration.step5_pd.frontier_workload import CASES, DEVICES, MODEL, REPO
from tests.integration.step5_pd.moe_curve_coverage import source_counts


@dataclass
class WidthDemands:
    """Missing launch keys and count directions in one physical partition."""

    source_keys: set = field(default_factory=set)
    empty_kinds: set = field(default_factory=set)
    required_counts: set = field(default_factory=set)
    supported_counts: dict = field(default_factory=lambda: defaultdict(set))
    input_counts: dict = field(default_factory=lambda: defaultdict(dict))
    forwards: dict = field(default_factory=dict)

    def previous_counts(self):
        parts = list(self.supported_counts.values())
        return set.intersection(*parts) if parts else set()


def source_launch_key(frame):
    return frame.physical_rows, frame.live_rows, frame.gating_runtime_context


def source_keys(item):
    return {source_launch_key(frame) for frame in item.source_frames}


def read_demands(path, items, role, method, replica):
    """Keep previous support separate from planned new count observations."""
    by_id = {item.moe_input_id: item for item in items}
    widths = defaultdict(WidthDemands)
    rows = 0
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["role"] != role or row["method"] != method.value:
                continue
            rows += 1
            item = by_id[row["moe_input_id"]]
            source = item.source_frames[row["source_lane"]]
            if (row["gathered_physical_rows"] != item.gathered_physical_rows
                    or (row["source_physical_rows"], row["source_live_rows"], row["gating_context"])
                        != source_launch_key(source)
                    or row["all_dummy"] != (not any(frame.live_rows for frame in item.source_frames))):
                raise ValueError("Coverage query differs from its recorded source input")
            if row["reason"] == "ambiguous_native_expert_partition":
                raise ValueError("Ambiguous native binding requires diagnosis before supplementation")
            demand = widths[item.gathered_physical_rows]
            demand.forwards[row["moe_input_id"], tuple(row["graph_modes"])] = row["forwards"]
            if row["scope"] == "source_local":
                if not row["supported"]:
                    demand.source_keys.add(source_launch_key(source))
                continue
            if row["scope"] != "dp_gathered":
                raise ValueError("Coverage query has an unknown MoE physical scope")
            counts = tuple(row["ordered_local_counts"])
            if len(counts) != replica.total_expert_num // replica.moe_expert_parallel_size:
                raise ValueError("Ordered counts differ from the selected expert ownership")
            rank = row["ep_rank"]
            known = demand.input_counts[item.moe_input_id].setdefault(rank, counts)
            if known != counts:
                raise ValueError("Layer/operator queries disagree on their source counts")
            part = row["moe_layer_ids"], row["routed_precision"], row["operator"]
            supported = demand.supported_counts[part]
            if row["supported"]:
                supported.add(counts)
            else:
                demand.required_counts.add(counts)
                if not any(counts):
                    demand.empty_kinds.add(row["all_dummy"])
    if not rows:
        raise ValueError("The requested role and measurement family have no recorded queries")
    experts = replica.total_expert_num // replica.moe_expert_parallel_size
    for demand in widths.values():
        for name, counts in demand.input_counts.items():
            if set(counts) != set(range(replica.moe_expert_parallel_size)):
                raise ValueError("Coverage must retain every EP rank of each recorded input")
            actual = source_counts(by_id[name], replica)
            if any(counts[rank] != tuple(actual[index] for index in range(rank*experts, (rank+1)*experts))
                    for rank in counts):
                raise ValueError("Coverage counts differ from actual source routing")
    return widths, rows


def select_training(items, demand):
    """Cover exact launches, then add source owners of unsupported joint counts."""
    candidates = {item.moe_input_id: item for item in items if item.moe_input_id in demand.input_counts}
    counts = {name: set(values.values()) for name, values in demand.input_counts.items()}
    frequency = {name: sum(value for (owner, mode), value in demand.forwards.items() if owner == name)
                 for name in candidates}
    order = {name: index for index, name in enumerate(candidates)}
    required = {("source", key) for key in demand.source_keys}
    required |= {("empty", kind) for kind in demand.empty_kinds}
    launches = {name: {("source", key) for key in source_keys(item)} | (
        {("empty", not any(frame.live_rows for frame in item.source_frames))}
        if any(not any(point) for point in counts[name]) else set()) for name, item in candidates.items()}
    selected, reasons = [], {}
    points = demand.previous_counts()
    def add(name, reason):
        if name not in reasons:
            selected.append(name)
            reasons[name] = reason
            points.update(counts[name])
    remaining = set(required)
    while remaining:
        name = max(candidates, key=lambda owner: (
            len(launches[owner] & remaining), frequency[owner], -order[owner]))
        covered = launches[name] & remaining
        if not covered:
            raise ValueError("A missing exact launch key has no recorded source owner")
        add(name, "exact_source_or_empty_launch")
        remaining -= covered
    # Coordinate extrema prioritize boundaries, but never grant joint support.
    queries = sorted(demand.required_counts)
    extrema = set()
    if queries:
        for index in range(len(queries[0])):
            extrema.add(min(queries, key=lambda point: (point[index], point)))
            extrema.add(max(queries, key=lambda point: (point[index], point)))
    domain = MoECountDomain(points) if points else None
    for query in sorted(extrema) + [point for point in queries if point not in extrema]:
        if domain is not None and domain.contains(query):
            continue
        owners = [name for name in candidates if query in counts[name]]
        if not owners:
            raise ValueError("An unsupported count vector has no recorded source owner")
        name = max(owners, key=lambda owner: (frequency[owner], -order[owner]))
        add(name, "ordered_count_domain")
        domain = MoECountDomain(points)
        if not domain.contains(query):
            raise ValueError("The selected source owner did not cover its actual count vector")
    if not selected:
        return [], dict(required_source_keys=0, required_empty_kinds=[], required_count_vectors=0,
                        previous_supported_count_vectors=len(points), new_training_count_vectors=0), None
    if not all(domain.contains(point) for point in demand.required_counts):
        raise ValueError("Planned training leaves an ordered-count support gap")
    new_points = set().union(*(counts[name] for name in selected))
    return [candidates[name] for name in selected], dict(
        required_source_keys=len(demand.source_keys), required_empty_kinds=sorted(demand.empty_kinds),
        required_count_vectors=len(demand.required_counts),
        previous_supported_count_vectors=len(demand.previous_counts()),
        new_training_count_vectors=len(new_points), planned_domain_count_vectors=len(points),
        selected_reasons=reasons, unresolved_launch_keys=0, unresolved_count_vectors=0), domain


def source_order_variant(item):
    """Return a distinct permutation when the source frame has one."""
    frames = tuple(replace(frame, query_lens=tuple(reversed(frame.query_lens)),
        context_lens=tuple(reversed(frame.context_lens))) for frame in item.source_frames)
    if frames != item.source_frames:
        return frames
    rotated = item.source_frames[1:] + item.source_frames[:1]
    frames = tuple(replace(frame, source_lane_id=index) for index, frame in enumerate(rotated))
    return frames if frames != item.source_frames else None


def heldout_inputs(items, training, demand, domain):
    """Keep absent non-exact/order evidence explicit instead of accepting a repeat."""
    selected = {item.moe_input_id for item in training}
    training_counts = set().union(*(set(demand.input_counts[name].values()) for name in selected))
    candidates = [item for item in items if item.moe_input_id in demand.input_counts]
    def unseen_active(item):
        return sum(any(point) for point in
            set(demand.input_counts[item.moe_input_id].values()) - training_counts)
    observed = [item for item in candidates if item.moe_input_id not in selected]
    interior = max(observed, key=lambda item: (unseen_active(item), item.moe_input_id)) if observed else None
    variants = {item.moe_input_id: source_order_variant(item) for item in candidates}
    seed = max(candidates, key=lambda item: (variants[item.moe_input_id] is not None,
        unseen_active(item), item.moe_input_id))
    frames = variants[seed.moe_input_id]
    left = replace(seed, moe_input_id=seed.moe_input_id + "_heldout_original")
    heldout, pairs = [left], []
    if frames is not None:
        right = replace(seed, moe_input_id=seed.moe_input_id + "_heldout_source_order", source_frames=frames)
        heldout.append(right)
        pairs.append([left.moe_input_id, right.moe_input_id])
    if interior is not None and unseen_active(interior) and interior.moe_input_id != seed.moe_input_id:
        heldout.append(replace(interior, moe_input_id=interior.moe_input_id + "_heldout_interior"))
    for item in (seed, *([] if interior is None else [interior])):
        if not all(domain.contains(point) for point in demand.input_counts[item.moe_input_id].values()):
            raise ValueError("Held-out observed input is outside planned count support")
    active = any(any(point) for point in demand.required_counts)
    nonexact = unseen_active(interior) if interior is not None else 0
    return heldout, pairs, dict(origin_input_id=seed.moe_input_id,
        original_also_in_training=seed.moe_input_id in selected,
        unseen_ordered_counts_in_new_training=nonexact, source_order_variant=frames is not None,
        nonexact_count_check="PENDING_NATIVE_LOOKUP_VALIDATION" if nonexact else
            "NOT_AVAILABLE_FROM_RECORDED_INPUTS" if active else "NOT_APPLICABLE_EXACT_LAUNCHES",
        source_order_check="PENDING_NATIVE_MEASUREMENT" if frames is not None else
            "NOT_AVAILABLE_SYMMETRIC_INPUTS",
        active_heldout_candidates_ready=not active or bool(nonexact and pairs),
        estimated_operator_accuracy_verified=False)


def select_supplement(items, widths, replica):
    train, heldout, pairs, partitions = [], [], [], []
    for width, demand in sorted(widths.items()):
        inputs = [item for item in items if item.gathered_physical_rows == width]
        selected, receipt, domain = select_training(inputs, demand)
        if not selected:
            continue
        evaluation, pair, provenance = heldout_inputs(inputs, selected, demand, domain)
        train.extend(selected); heldout.extend(evaluation); pairs.extend(pair)
        partitions.append(dict(gathered_physical_rows=width, **receipt,
            training_inputs=len(selected), heldout_inputs=len(evaluation), heldout=provenance))
        print(json.dumps(dict(gathered_physical_rows=width, training_inputs=len(selected),
            heldout_inputs=len(evaluation), required_count_vectors=len(demand.required_counts))), flush=True)
    return train, heldout, pairs, partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-dir", type=Path, required=True)
    parser.add_argument("--role", choices=("PREFILL", "DECODE"), required=True)
    parser.add_argument("--method", choices=(MeasurementType.CUDA_EVENT.value,
        MeasurementType.KERNEL_ONLY.value), required=True)
    parser.add_argument("--run-definition", type=Path, default=REPO / "tests/integration/step5_pd/canonical_run_h200.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary_path = args.coverage_dir / "coverage_summary.json"
    coverage = json.loads(summary_path.read_text())
    inventory_path = Path(coverage["input_inventory"]) / "inventory_summary.json"
    inventory = json.loads(inventory_path.read_text())
    if (coverage["analysis_state"] != "COMPLETE"
            or coverage["purpose"] != "BALANCED_SCHEDULE_SOURCE_SUPPORT_ONLY"
            or inventory["status"] != "PASS" or inventory["actual_pricing_policy"] != "balanced"
            or inventory["purpose"] != "SOURCE_INPUT_INVENTORY_ONLY"):
        raise ValueError("Selection requires the complete canonical balanced-source inventory")
    definition = json.loads(args.run_definition.read_text())
    trace = Path(inventory["trace"])
    expected_trace = REPO / definition["canonical_replay"]["workload"] / "trace.csv"
    if trace.read_bytes() != expected_trace.read_bytes():
        raise ValueError("Inventory trace differs from the frozen run definition")
    metrics = inventory["request_metrics"]
    with Path(inventory["trace"]).open() as stream:
        requests = list(csv.DictReader(stream))
    expected_tokens = sum(int(row["num_prefill_tokens"]) + int(row["num_decode_tokens"]) for row in requests)
    expected_output = sum(int(row["num_decode_tokens"]) for row in requests)
    if (metrics["formal_requests"] != len(requests) or metrics["total_tokens"] != expected_tokens
            or metrics["output_tokens"] != expected_output):
        raise ValueError("Selection requires the complete canonical balanced-source inventory")
    topology = CASES[coverage["case"]]
    engine = definition["engine"]
    tp = engine["tensor_parallel_size"]
    device, network_device = DEVICES[topology["gpu_type"]]
    replica = ReplicaConfig(model_name=MODEL, device=device, network_device=network_device,
        attn_tensor_parallel_size=tp, attn_dp=topology["data_parallel_size"],
        moe_tensor_parallel_size=1, moe_expert_parallel_size=tp*topology["data_parallel_size"],
        moe_routing_distribution_type="position_cyclic", moe_all2all_backend="allgather_reducescatter")
    input_path = args.coverage_dir / (args.role.lower() + "_inputs.json")
    items = read_routing_profile_inputs(input_path)
    if any(len(item.source_frames) != replica.attn_dp or item.moe_prediction_coverage != "operator_curves"
            for item in items):
        raise ValueError("Recorded inputs differ from the selected topology or coverage")
    method = MeasurementType(args.method)
    widths, rows = read_demands(args.coverage_dir / "queries.jsonl.gz", items, args.role, method, replica)
    expected = sum(part["supported"] + part["missing"] for part in coverage["partitions"]
        if part["role"] == args.role and part["method"] == args.method)
    if rows != expected:
        raise ValueError("Coverage query stream differs from its completed summary")
    train, heldout, pairs, partitions = select_supplement(items, widths, replica)
    output = args.output_dir.resolve()
    retained = (args.coverage_dir.resolve(), inventory_path.parent.resolve())
    if any(output == path or path in output.parents for path in retained):
        raise ValueError("Selection output must be outside retained coverage and inventory directories")
    output.mkdir(parents=True, exist_ok=False)
    for split, selected in (("train", train), ("heldout", heldout)):
        if selected:
            payload = dict(schema_version=SCHEMA_VERSION, routing_runtime_path="position_cyclic",
                purpose="PLANNED_OPERATOR_SUPPLEMENT_ONLY", inputs=[item.to_json() for item in selected])
            (output / f"{split}_inputs.json").write_text(json.dumps(payload, indent=2) + "\n")
    groups = len(resolve_routed_layer_groups(replica.model_config))
    cells = {split: len(selected)*groups*(replica.attn_dp+replica.moe_expert_parallel_size)
             for split, selected in (("train", train), ("heldout", heldout))}
    heldout_ready = all(part["heldout"]["active_heldout_candidates_ready"] for part in partitions)
    result = dict(status="PASS" if heldout_ready else "INSUFFICIENT_EVIDENCE",
        planning_status="PASS", active_heldout_candidates_ready=heldout_ready,
        purpose="PLANNED_OPERATOR_SUPPLEMENT_ONLY", case=coverage["case"],
        role=args.role, method=args.method, queries=rows, input_count=len(items),
        training_inputs=len(train), heldout_inputs=len(heldout), expected_cells=cells,
        heldout_pairs=pairs, partitions=partitions,
        input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (summary_path, inventory_path, input_path, args.coverage_dir / "queries.jsonl.gz",
                                   args.run_definition, Path(inventory["trace"]))},
        support_uses_previous_admitted_models=True, new_observations_admitted=False,
        canonical_position_schedule_coverage=False, price_publication=False,
        next_action="Measure selected inputs; recheck support using only admitted observations")
    (output / "selection_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("partitions", "input_sha256")}, indent=2))


if __name__ == "__main__":
    main()

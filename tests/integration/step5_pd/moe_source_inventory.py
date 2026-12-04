"""Record request-owner MoE source inputs while preserving measured simulation costs."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

from frontier.moe_routing_policy import build_wave_routing_source
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame, SCHEMA_VERSION
from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
from frontier.scheduler.cluster_scheduler.base_cluster_scheduler import BaseClusterScheduler
from tests.integration.step5_pd.frontier_workload import CASES, REPO, command, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--predictor-options", type=Path, required=True)
    parser.add_argument("--nixl-read-profile", type=Path,
                        help="Measured NIXL READ table (schema nixl_read_cost.v2); omit for the analytical NIXL link")
    parser.add_argument("--cache-source", type=Path)
    parser.add_argument("--trace", type=Path, default=REPO / "data/processed_traces/canonical_fixed_6144_1024_req128_qps1/trace.csv")
    parser.add_argument("--run-definition", type=Path, default=REPO / "tests/integration/step5_pd/canonical_run_h200.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO).strip():
        raise ValueError("Source inventory requires an immutable clean simulator checkout")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.cache_source:
        shutil.copytree(args.cache_source, output / "cache")
    engine = json.loads(args.run_definition.read_text())["engine"]
    options = json.loads(args.predictor_options.read_text())
    nixl_read_profile = args.nixl_read_profile and args.nixl_read_profile.resolve()
    argv = command(args.case, engine, args.trace.resolve(), output, options, True, nixl_read_profile)
    (output / "command.json").write_text(json.dumps(argv, indent=2) + "\n")
    original = BaseClusterScheduler._materialize_layer_ep_workload_for_batch
    seen = set()
    indices = {}
    inputs = {"PREFILL": [], "DECODE": []}
    widths = Counter()
    graph_modes = Counter()
    last_update = time.monotonic()
    started = last_update
    first_layer = None

    with gzip.open(output / "source_forwards.jsonl.gz", "xt") as stream:
        def record(scheduler, **kwargs):
            nonlocal last_update, first_layer
            model = scheduler._config.replica_config.model_config
            if first_layer is None:
                first_layer = resolve_routed_layer_groups(model)[0].layer_ids[0]
            if kwargs["global_layer_id"] == first_layer:
                role = scheduler._cluster_type.name
                batches = kwargs["source_batches"]
                sample = batches[0]
                group = sample.forward_start_descriptor.group_id
                key = (role, group)
                if key not in seen:
                    source_rows = kwargs.get("routing_token_count")
                    if source_rows is None:
                        source_rows = kwargs["batch"].get_effective_total_tokens_for_compute(scheduler._cluster_type)
                    routing = build_wave_routing_source(batches, policy_id="position_cyclic",
                        cluster_type=scheduler._cluster_type, gathered_physical_rows=source_rows,
                        model_config=model)
                    frames = tuple(MoESourceFrame(lane.lane_id,
                        tuple(interval.length for interval in lane.intervals),
                        tuple(interval.start for interval in lane.intervals), lane.physical_rows,
                        lane.gating_runtime_context) for lane in routing.source_lanes)
                    query_key = (role, routing.gathered_physical_rows, frames)
                    if query_key not in indices:
                        index = len(inputs[role])
                        item = MoERoutingProfileInput(f"{args.case}_{role.lower()}_{index:05d}",
                            frames, routing.gathered_physical_rows, "operator_curves")
                        inputs[role].append(item.to_json())
                        indices[query_key] = index
                    stream.write(json.dumps(dict(role=role, forward_group_id=group,
                        input_index=indices[query_key], graph_modes=[lane.graph_mode for lane in routing.source_lanes],
                        source_batch_ids=[lane.source_batch_id for lane in routing.source_lanes],
                        request_ids=[[request.id for request in batches[lane].requests] for lane in sorted(batches)]),
                        separators=(",", ":")) + "\n")
                    seen.add(key)
                    widths[role, tuple(lane.physical_rows for lane in routing.source_lanes)] += 1
                    graph_modes[role, tuple(lane.graph_mode for lane in routing.source_lanes)] += 1
                    if time.monotonic() - last_update >= 60:
                        stream.flush()
                        print("SOURCE_INVENTORY", json.dumps(dict(forwards=len(seen), unique_inputs=len(indices),
                            elapsed_s=time.monotonic() - started)), flush=True)
                        last_update = time.monotonic()
            return original(scheduler, **kwargs)

        BaseClusterScheduler._materialize_layer_ep_workload_for_batch = record
        sys.argv = argv[3:]
        try:
            runpy.run_module("frontier.main", run_name="__main__")
        finally:
            BaseClusterScheduler._materialize_layer_ep_workload_for_batch = original
    request_files = list((output / "metrics").rglob("request_metrics.csv"))
    if len(request_files) != 1:
        raise ValueError("Source inventory requires exactly one complete request-metric file")
    metrics = summarize(request_files[0].parent, args.trace.resolve())
    for role, items in inputs.items():
        if not items:
            raise ValueError(f"Source inventory did not observe {role} forwards")
        with gzip.open(output / f"{role.lower()}_inputs.json.gz", "xt") as stream:
            json.dump(dict(schema_version=SCHEMA_VERSION, routing_runtime_path="position_cyclic", inputs=items), stream)
    summary = dict(status="PASS", purpose="SOURCE_INPUT_INVENTORY_ONLY", case=args.case,
        simulator_source=source, recorder=str(Path(__file__).resolve()), elapsed_s=time.monotonic() - started,
        actual_pricing_policy="balanced", planned_source_count_policy="position_cyclic",
        trace=str(args.trace.resolve()), predictor_options=str(args.predictor_options.resolve()),
        nixl_read_profile=nixl_read_profile and str(nixl_read_profile),
        forwards=len(seen), unique_inputs={role: len(items) for role, items in inputs.items()},
        widths=[dict(role=role, source_physical_rows=list(shape), forwards=count)
                for (role, shape), count in sorted(widths.items())],
        graph_modes=[dict(role=role, modes=list(shape), forwards=count)
                     for (role, shape), count in sorted(graph_modes.items())],
        gating_contexts=sorted({frame["gating_runtime_context"] for items in inputs.values()
            for item in items for frame in item["source_frames"]}),
        request_metrics=metrics, canonical_position_schedule_coverage=False,
        limitation="Observed balanced schedule supplies profile demands; position pricing can change its schedule.")
    (output / "inventory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "request_metrics"}, indent=2))


if __name__ == "__main__":
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    main()

"""List measured MoE support gaps on recorded request-owner source inputs.

The recorder preserves balanced simulation prices. These inputs describe that
observed schedule only; even complete support here does not establish coverage
of a future position-priced schedule. This command does not publish prices.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig, global_vars
from frontier.execution_time_predictor.measurement_input_paths import resolve_measurement_input_paths, uses_two_stream_eager_pricing
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.execution_time_predictor.step5_cost import step5_layer_metadata, step5_operator_binding
from frontier.moe_gating_runtime import get_moe_gating_prediction_model_name
from frontier.moe_load_imbalance import moe_operator_curve_features, moe_source_local_features
from frontier.moe_routing_policy import TokenInterval, position_cyclic_expert_counts
from frontier.operators.families import get_moe_profiling_operators
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
from frontier.types import ClusterType, MeasurementType
from tests.integration.step5_pd.frontier_workload import CASES, DEVICES, MODEL, REPO, command


class CurveCoveragePredictor(SklearnMoEExecutionTimePredictor):
    """Reuse runtime selection without initializing prices or training models."""

    def __init__(self, replica, role, config, manager):
        self._replica_config = replica
        self._model_config = replica.model_config
        self._cluster_type = role
        self._model_manager = manager
        self._config = config
        self.requires_forward_start_agreement = True
        path = resolve_measurement_input_paths(config, self._event_measurement_type_for_replica(),
            device=replica.device, model=MODEL, network_device=replica.network_device, cluster_type=role)
        self._two_stream_eager_pricing = uses_two_stream_eager_pricing(
            config, path.cpu_overhead, sys_arch=global_vars.get_sys_arch(), replica_config=replica)

    def _get_grid_search_params(self):
        raise AssertionError("Coverage inspection must not train models")

    def _get_estimator(self):
        raise AssertionError("Coverage inspection must not train models")

    def method_for_modes(self, modes):
        if len(modes) != self._replica_config.attn_dp or len(set(modes)) != 1:
            raise ValueError("Source lanes must retain one admitted forward graph mode")
        batch = SimpleNamespace(get_decode_cuda_graph_runtime_mode=lambda: modes[0])
        method = self._select_measurement_type_for_batch(batch)
        if self._two_stream_eager_pricing and self._is_event_measurement_type(method):
            method = MeasurementType.KERNEL_ONLY
        return method


def load_models(analysis, cache_root, manager):
    """Register only the already admitted fitted models, retaining native identity."""
    receipts = []
    for part in analysis["partitions"]:
        if not part["fitted"]:
            continue
        method = MeasurementType(part["method"])
        path = cache_root / method.value / "cache" / f'{part["operator"]}_{part["model_hash"]}.pkl'
        with path.open("rb") as stream:
            model = pickle.load(stream)
        measured = PredictionModelRegistry._measurement_identity(model)
        binding = PredictionModelRegistry._native_measurement_binding(measured)
        selected = binding["selected_native_metadata"]
        if (model._frontier_model_hash != part["model_hash"]
                or measured["measurement_type"] != method.value
                or selected["gathered_physical_rows"] != part["gathered_physical_rows"]
                or selected["moe_layer_ids"] != part["moe_layer_ids"]
                or selected["moe_prediction_coverage"] != "operator_curves"):
            raise ValueError("Cached model differs from its completed admission partition")
        manager._active_measurement_type = method
        manager._store_model_precision(part["operator"], measured["operator_precision"], model)
        receipts.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            model_hash=model._frontier_model_hash, method=method.value, operator=part["operator"],
            selected_native_metadata=selected, layer_identity=model._frontier_layer_cache_identity))
    return receipts


def source_counts(item, replica):
    intervals = [TokenInterval(start, length) for source in item.source_frames
        for start, length in zip(source.context_lens, source.query_lens)]
    return position_cyclic_expert_counts(intervals, replica.router_topk, replica.total_expert_num)


def input_queries(predictor, item, method):
    """Check the same binding and support objects used by the public predictor."""
    replica = predictor._replica_config
    if len(item.source_frames) != replica.attn_dp or item.moe_prediction_coverage != "operator_curves":
        raise ValueError("Inventory input differs from the requested topology/coverage")
    counts = source_counts(item, replica)
    experts = replica.total_expert_num // replica.moe_expert_parallel_size
    if experts * replica.moe_expert_parallel_size != replica.total_expert_num:
        raise ValueError("Coverage requires the runtime's contiguous equal expert ownership")
    all_dummy = not any(source.live_rows for source in item.source_frames)
    family = predictor._measurement_family_name(method)
    for group in resolve_routed_layer_groups(replica.model_config):
        candidates = [(model, binding) for model, binding, coverage
            in predictor._step5_native_expert_models(family, group)
            if coverage.uses_count_domain and binding["selected_native_metadata"]["gathered_physical_rows"]
                == item.gathered_physical_rows]
        binding = candidates[0][1] if len(candidates) == 1 else None
        partition_error = None if binding is not None else (
            "missing_native_expert_partition" if not candidates else "ambiguous_native_expert_partition")
        metadata = step5_layer_metadata(predictor, group.layer_ids[0])
        scopes = [("source_local", source.source_lane_id, None) for source in item.source_frames]
        scopes += [("dp_gathered", rank // replica.attn_tensor_parallel_size, rank)
            for rank in range(replica.moe_expert_parallel_size)]
        for scope, lane, rank in scopes:
            source = item.source_frames[lane]
            local_counts = None if rank is None else tuple(counts[index]
                for index in range(rank * experts, (rank + 1) * experts))
            base = dict(moe_input_id=item.moe_input_id, method=method.value,
                role=predictor._cluster_type.name, moe_layer_ids=group.layer_range,
                routed_precision=group.precision.name, gathered_physical_rows=item.gathered_physical_rows,
                scope=scope, source_lane=lane, ep_rank=rank, source_physical_rows=source.physical_rows,
                source_live_rows=source.live_rows, gating_context=source.gating_runtime_context,
                ordered_local_counts=local_counts, all_dummy=all_dummy)
            if binding is None:
                yield dict(base, operator=None, supported=False, reason=partition_error)
                continue
            context = binding["native_context"]
            for op in get_moe_profiling_operators(context):
                if op.ep_agnostic != (rank is None):
                    continue
                name = (get_moe_gating_prediction_model_name(op.name,
                    requested_context=source.gating_runtime_context)
                    if op.precision_name() == "moe_gating" else op.name)
                precision, identity = step5_operator_binding(predictor, metadata, name, context=context)
                model = predictor._model_manager._get_family_model(family, name,
                    precision_key=precision.name, requested_identity=identity, native_binding=binding)
                result = dict(base, operator=op.name, supported=False, reason="missing_paired_source_operator",
                    native_binding=binding["selected_native_metadata"]["native_binding"])
                if model is not None:
                    features = (moe_source_local_features(op.name,
                        physical_rows=source.physical_rows, live_rows=source.live_rows)
                        if rank is None else moe_operator_curve_features(
                            physical_rows=item.gathered_physical_rows, expert_token_counts=local_counts,
                            hidden_dim=replica.model_config.embedding_dim,
                            expert_hidden_dim=model._frontier_moe_curve_support._dimensions["expert_hidden_dim"],
                            router_topk=replica.router_topk))
                    try:
                        model._frontier_moe_curve_support.validate(model, features,
                            gathered_width=item.gathered_physical_rows,
                            ordered_counts=local_counts, all_dummy=all_dummy)
                        result.update(supported=True, reason=None, model_hash=model._frontier_model_hash)
                    except ValueError as exc:
                        result["reason"] = str(exc)
                yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-dir", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--run-definition", type=Path, default=REPO / "tests/integration/step5_pd/canonical_run_h200.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads((args.inventory_dir / "inventory_summary.json").read_text())
    if inventory["status"] != "PASS" or inventory["actual_pricing_policy"] != "balanced":
        raise ValueError("Coverage requires a completed source inventory with unchanged balanced prices")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    engine = json.loads(args.run_definition.read_text())["engine"]
    options = json.loads(Path(inventory["predictor_options"]).read_text())
    stored_command = json.loads((args.inventory_dir / "command.json").read_text())
    nixl_read_profile = inventory["nixl_read_profile"] and Path(inventory["nixl_read_profile"])
    expected_command = command(inventory["case"], engine, Path(inventory["trace"]), args.inventory_dir, options, True,
                               nixl_read_profile)
    if stored_command[1:] != expected_command[1:]:
        raise ValueError("Inventory command differs from the requested run definition, predictor options "
                         "and NIXL READ table")
    topology = CASES[inventory["case"]]
    device, network_device = DEVICES[topology["gpu_type"]]
    replica = ReplicaConfig(model_name=MODEL, device=device, network_device=network_device,
        attn_tensor_parallel_size=engine["tensor_parallel_size"], attn_dp=topology["data_parallel_size"],
        moe_tensor_parallel_size=1, moe_expert_parallel_size=engine["tensor_parallel_size"] * topology["data_parallel_size"],
        moe_routing_distribution_type="position_cyclic", moe_all2all_backend="allgather_reducescatter")
    global_vars.SYS_ARCH = "pd-disaggregation"
    global_vars.DECODE_CUDA_GRAPH_MODE = engine["compilation_config"]["cudagraph_mode"].lower()
    global_vars.USE_CUDA_GRAPH = False
    config = RandomForrestExecutionTimePredictorConfig(**options)
    manager = ExecutionTimePredictionModelManager({}, MetricsConfig(
        cache_dir=str(args.output_dir / "registry"), output_dir=str(args.output_dir), write_metrics=False))
    model_receipts = load_models(json.loads((args.analysis_dir / "summary.json").read_text()), args.cache_root, manager)
    uses = Counter()
    with gzip.open(args.inventory_dir / "source_forwards.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            uses[row["role"], row["input_index"], tuple(row["graph_modes"])] += 1
    queries = Counter()
    missing = {}
    complete_inputs = 0
    with gzip.open(args.output_dir / "queries.jsonl.gz", "xt") as stream:
        for role in ("PREFILL", "DECODE"):
            path = args.output_dir / f"{role.lower()}_inputs.json"
            with gzip.open(args.inventory_dir / f"{role.lower()}_inputs.json.gz", "rt") as compressed:
                path.write_text(compressed.read())
            inputs = read_routing_profile_inputs(path)
            predictor = CurveCoveragePredictor(replica, ClusterType[role], config, manager)
            for index, item in enumerate(inputs):
                modes = [(mode, count) for (r, i, mode), count in uses.items() if r == role and i == index]
                if not modes:
                    raise ValueError("An inventory input has no recorded forward owner")
                for mode, count in modes:
                    method = predictor.method_for_modes(mode)
                    complete = True
                    for row in input_queries(predictor, item, method):
                        row.update(forwards=count, graph_modes=mode)
                        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                        key = (role, method.value, row["moe_layer_ids"], row["gathered_physical_rows"], row["scope"])
                        queries[key, row["supported"]] += 1
                        if not row["supported"]:
                            complete = False
                            demand = (key, row["operator"], row["source_physical_rows"], row["source_live_rows"],
                                row["gating_context"], row["ordered_local_counts"], row["all_dummy"])
                            missing.setdefault(demand, row)
                    complete_inputs += complete
    with gzip.open(args.output_dir / "missing_queries.jsonl.gz", "xt") as stream:
        for row in missing.values():
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    partitions = sorted({key for key, supported in queries})
    summary = dict(analysis_state="COMPLETE", status="PASS" if not missing else "INSUFFICIENT_EVIDENCE",
        purpose="BALANCED_SCHEDULE_SOURCE_SUPPORT_ONLY", case=inventory["case"],
        input_inventory=str(args.inventory_dir), admitted_models=model_receipts,
        queries=sum(queries.values()), supported_queries=sum(count for (key, ok), count in queries.items() if ok),
        missing_unique_queries=len(missing), complete_input_modes=complete_inputs,
        partitions=[dict(role=key[0], method=key[1], moe_layer_ids=key[2], gathered_physical_rows=key[3],
            scope=key[4], supported=queries[key, True], missing=queries[key, False]) for key in partitions],
        required_supplement_input_ids=sorted({row["moe_input_id"] for row in missing.values()}),
        canonical_position_schedule_coverage=False, dispatch_scope_validation=False, price_publication=False,
        next_action="Supplement missing measured operator partitions, then verify the position-priced schedule")
    (args.output_dir / "coverage_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items()
        if key not in ("admitted_models", "required_supplement_input_ids", "partitions")}, indent=2))


if __name__ == "__main__":
    main()

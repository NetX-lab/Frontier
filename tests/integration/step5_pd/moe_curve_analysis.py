"""Evaluate measured Step MoE cells without publishing prices or modifying inputs.

The frozen input files define the complete cell inventory. Only training rows
passing the declared sample/quality checks enter the existing shared-manager fit and
ordered-count support. Held-out rows remain evaluation-only, including unstable
observations, whose quality verdict is reported beside their prediction errors.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig
from frontier.execution_time_predictor.moe_dataset_training import (
    position_moe_operator_facts, select_moe_operator_features,
)
from frontier.execution_time_predictor.moe_operator_curves import validate_moe_curve_feature_counts
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_duration_statistic
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
from frontier.types import ClusterType, MeasurementType


CELL_COLUMNS = ("moe_input_id", "moe_layer_ids", "moe_frame_scope", "moe_source_lane_id", "moe_ep_rank")
METHOD_FILES = {MeasurementType.CUDA_EVENT: "moe.csv", MeasurementType.KERNEL_ONLY: "moe_kernel_only.csv"}
MAX_CV_CEILING = .05
SINGLE_KERNEL_MEDIAN_MS_CEILING = .010
SINGLE_KERNEL_MAX_STD_MS_CEILING = .001
DEVICE_ACTIVITY_SAMPLES = 20


def cell_keys(frame):
    return [tuple(None if pd.isna(value) else value for value in values)
            for values in frame[list(CELL_COLUMNS)].itertuples(index=False, name=None)]


def verify_inventory(frame, inputs, replica, method):
    expected = set()
    groups = resolve_routed_layer_groups(replica.model_config)
    for item in inputs:
        if len(item.source_frames) != replica.attn_dp or item.moe_prediction_coverage != "operator_curves":
            raise ValueError("Frozen input topology or coverage differs from the requested analysis")
        for group in groups:
            for source in item.source_frames:
                expected.add((item.moe_input_id, group.layer_range, "source_local", source.source_lane_id, None))
            for rank in range(replica.moe_expert_parallel_size):
                expected.add((item.moe_input_id, group.layer_range, "dp_gathered",
                              rank // replica.attn_tensor_parallel_size, rank))
    keys = cell_keys(frame)
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f"Physical cell inventory differs: actual={len(keys)}, expected={len(expected)}, "
                         f"missing={len(expected-set(keys))}, extra={len(set(keys)-expected)}")
    by_id = {item.moe_input_id: json.loads(json.dumps(item.to_json())) for item in inputs}
    for row in frame.itertuples():
        if json.loads(row.routing_input) != by_id[row.moe_input_id]:
            raise ValueError("Measured routing input differs from its frozen train/held-out input")
    if frame.measurement_type.ne(method.value).any():
        raise ValueError("CSV measurement family differs from the requested family")
    if frame.evidence_kind.ne("native_measurement").any():
        raise ValueError("Numerical admission requires native measurements")
    return keys


def pricing_declaration(operator, context):
    identity = context["measurement_identity"]
    return dict(duration_target=f"time_stats.{operator}.{identity.get('duration_statistic', 'median')}",
        source_duration_statistics=identity.get("source_duration_statistics", {}),
        feature_columns=list(context["operator_facts"]["feature_columns"]))


def _duration_quality(values, *, expected_samples, quality_policy):
    minimum, maximum, mean, median, std, count, kernels = map(float, values)
    reasons = []
    finite = bool(np.isfinite(values).all())
    cv = std / mean if np.isfinite(mean) and mean > 0 and np.isfinite(std) else None
    if not finite:
        reasons.append("nonfinite_statistic")
    if finite and not (0 < minimum <= mean <= maximum and minimum <= median <= maximum and std >= 0):
        reasons.append("invalid_duration_statistics")
    if count != expected_samples:
        reasons.append("sample_count")
    if not np.isfinite(kernels) or kernels <= 0 or kernels != np.floor(kernels):
        reasons.append("kernel_count")
    cv_admitted = cv is not None and np.isfinite(cv) and 0 <= cv <= quality_policy["max_cv"]
    single_kernel_admitted = (kernels == 1 and median < quality_policy["single_kernel_median_ms"]
                              and std <= quality_policy["single_kernel_max_std_ms"])
    if not cv_admitted and not single_kernel_admitted:
        reasons.append("cv")
    return dict(admitted=not reasons, reasons=reasons, cv=cv,
        admission=("cv" if cv_admitted else "single_kernel_std") if not reasons else None,
        actual_min_ms=minimum, actual_max_ms=maximum, actual_mean_ms=mean, actual_std_ms=std,
        actual_ms=median, actual_kernel_count=kernels, samples=count)


def observation_quality(frame, operator, *, expected_samples, quality_policy, context, measurement_type):
    """Keep raw verdicts separate from the row-specific statistics used for pricing."""
    prefix = f"time_stats.{operator}."
    names = ("min", "max", "mean", "median", "std", "count")
    statistics = frame.live_routing_token_count.map(lambda live: step5_moe_duration_statistic(
        context["cluster_type"], measurement_type, context["operator_facts"]["spec"], live))
    columns = {statistic: [prefix + statistic.removesuffix("median") + name for name in names]
               for statistic in statistics.unique()}
    missing = sorted({column for required in columns.values() for column in required if column not in frame})
    if missing:
        raise ValueError(f"Selected MoE duration statistics are missing: {missing}")
    if statistics.eq("device_activity_median").any() and expected_samples != DEVICE_ACTIVITY_SAMPLES:
        raise ValueError("Paired device activity requires exactly 20 expected samples")
    declaration = pricing_declaration(operator, context)
    result = []
    for (_, row), statistic in zip(frame.iterrows(), statistics):
        kernels = float(row[prefix + "kernel_count"])
        raw = _duration_quality([float(row[prefix + name]) for name in names] + [kernels],
            expected_samples=expected_samples, quality_policy=quality_policy)
        selected = _duration_quality([float(row[column]) for column in columns[statistic]] + [kernels],
            expected_samples=expected_samples, quality_policy=quality_policy)
        result.append(dict(**selected, **{f"raw_{name}": value for name, value in raw.items()},
            duration_statistic=statistic, raw_duration_statistic="median", **declaration))
        if "device_activity_receipt" in frame:
            result[-1]["device_activity_receipt"] = row.device_activity_receipt
    return result


def query_model(model, row, features):
    """Use the fitted support and exact/estimated lookup policy of operator curves."""
    counts = json.loads(row.expert_token_counts) if row.moe_frame_scope == "dp_gathered" else None
    all_dummy = not any(sum(source["query_lens"]) for source in json.loads(row.routing_input)["source_frames"])
    support = model._frontier_moe_curve_support
    support.validate(model, features, gathered_width=int(row.gathered_physical_rows),
                     ordered_counts=counts, all_dummy=all_dummy)
    if counts is not None and not any(counts):
        model = support.empty_query_model(model, all_dummy)
    key = tuple(float(features[name]) for name in model._frontier_feature_names)
    values = []
    for fitted in (model, model._frontier_kernel_count_model):
        if key in fitted._frontier_exact_lookup:
            value = fitted._frontier_exact_lookup[key]
        else:
            value = fitted.predict(pd.DataFrame([features], columns=fitted._frontier_feature_names))[0]
        values.append(float(value))
    duration, kernels = values
    if not np.isfinite(values).all() or duration <= 0 or kernels <= 0 or kernels != int(kernels):
        raise ValueError("Prediction has an invalid duration or nonintegral kernel count")
    return dict(predicted_ms=duration, predicted_kernel_count=kernels,
                exact_feature_lookup=key in model._frontier_exact_lookup,
                exact_ordered_counts=None if counts is None else tuple(counts) in support._domain.observations,
                launch_kind="source_local" if counts is None else "active" if any(counts)
                else "all_dummy" if all_dummy else "empty_local")


def errors(actual, predicted):
    absolute = abs(predicted - actual)
    return absolute, None if actual == 0 else absolute / abs(actual)


def analyze_family(frames, replica, method, config, output, *, expected_samples, quality_policy, role):
    train, heldout = frames["train"], frames["heldout"]
    manager = ExecutionTimePredictionModelManager({}, MetricsConfig(
        cache_dir=str(output / "cache"), output_dir=str(output), write_metrics=False))
    manager._active_measurement_type = method
    manager._all_dummy_mode = False
    observations, predictions, partitions = [], [], []
    train_facts = position_moe_operator_facts(train, replica)
    heldout_facts = position_moe_operator_facts(heldout, replica)
    def partition_key(facts):
        return json.dumps(facts["row_metadata"], sort_keys=True), facts["model_name"]
    expected = {partition_key(facts) for group in train_facts for facts in group.values()}
    actual = {partition_key(facts) for group in heldout_facts for facts in group.values()}
    if actual != expected:
        raise ValueError("Held-out native/physical partitions differ from training partitions")
    prepared = []
    for group in train_facts:
        for name, facts in group.items():
            selected, qualities, contexts = {}, {}, {}
            operator = facts["spec"].profiling_name()
            for split, frame in frames.items():
                selected[split] = filter_moe_operator_rows(frame, operator_facts=facts,
                    requested_runtime_path="position_cyclic", source_name=split)
                selected[split], contexts[split] = step5_operator_training_rows(name, selected[split], dict(
                    operator_facts=facts, cluster_type=str(role), input_file=split,
                    step5_generic_compute=replica.model_config), method)[0]
                selected[split], features = select_moe_operator_features(name, selected[split],
                    operator_facts=contexts[split]["operator_facts"])
                qualities[split] = observation_quality(selected[split], operator,
                    expected_samples=expected_samples, quality_policy=quality_policy,
                    context=contexts[split], measurement_type=method)
                for key, quality in zip(cell_keys(selected[split]), qualities[split]):
                    observations.append(dict(split=split, method=method.value, operator=operator,
                        **dict(zip(CELL_COLUMNS, key)), **quality))
            if contexts["train"]["measurement_identity"] != contexts["heldout"]["measurement_identity"]:
                raise ValueError("Held-out source/runtime identity differs from training")
            prepared.append((name, contexts["train"], selected, qualities, features))
    for name, bound, selected, qualities, features in prepared:
        facts = bound["operator_facts"]
        operator = facts["spec"].profiling_name()
        declaration = pricing_declaration(operator, bound)
        admitted = selected["train"].loc[[q["admitted"] for q in qualities["train"]]].copy()
        partition = dict(method=method.value, operator=operator, **facts["row_metadata"],
            train_rows=len(selected["train"]), admitted_train_rows=len(admitted),
            heldout_rows=len(selected["heldout"]), fitted=False, **declaration,
            measurement_identity=bound["measurement_identity"])
        partitions.append(partition)
        model = None
        try:
            if admitted.empty:
                raise ValueError("No training observations pass sample/quality admission")
            validate_moe_curve_feature_counts(admitted, facts)
            admitted_path = output / f"admitted_{len(partitions):02d}_{operator}.csv"
            admitted.to_csv(admitted_path, index=False)
            context = dict(bound, device=replica.device,
                model_name=replica.model_name, model_arch=replica.model_config.get_model_arch(),
                model_architecture_profile="step5", input_file=str(admitted_path),
                operator_facts=facts, step5_generic_compute=replica.model_config)
            model = manager._train_single_model(name, admitted, features,
                declaration["duration_target"], config, training_context=context,
                layer_contract=facts["layer_contract"])
            partition.update(fitted=True, model_hash=model._frontier_model_hash,
                measurement_identity=json.loads(model._frontier_measurement_identity),
                training_input_ids=sorted(admitted.moe_input_id.unique()))
        except ValueError as exc:
            partition["error"] = str(exc)
        for (_, row), quality in zip(selected["heldout"].iterrows(), qualities["heldout"]):
            result = dict(method=method.value, operator=operator,
                native_binding=facts["row_metadata"]["native_binding"],
                gathered_physical_rows=int(row.gathered_physical_rows),
                **dict(zip(CELL_COLUMNS, cell_keys(row.to_frame().T)[0])),
                **{key: value for key, value in quality.items() if key not in ("admitted", "cv", "admission", "reasons")},
                observation_admitted=quality["admitted"], observation_cv=quality["cv"],
                observation_admission=quality["admission"], observation_reasons=quality["reasons"],
                domain_membership="unavailable", prediction_error=partition.get("error"))
            if model is not None:
                try:
                    prediction = query_model(model, row, {f: float(row[f]) for f in features})
                    result.update(prediction, domain_membership="inside", prediction_error=None)
                    result["absolute_error_ms"], result["relative_error"] = errors(result["actual_ms"], prediction["predicted_ms"])
                    result["kernel_count_absolute_error"], result["kernel_count_relative_error"] = errors(
                        result["actual_kernel_count"], prediction["predicted_kernel_count"])
                except ValueError as exc:
                    result.update(domain_membership="rejected", prediction_error=str(exc))
            predictions.append(result)
        (output / "partitions.json").write_text(json.dumps(partitions, indent=2, allow_nan=False))
    return observations, predictions, partitions


def compare_heldout_pairs(predictions, pairs):
    """Compare declared order/source-allocation pairs without imposing a new gate."""
    frame = pd.DataFrame(predictions)
    keys = ["method", "operator", "native_binding", "gathered_physical_rows", *CELL_COLUMNS[1:]]
    comparisons = []
    for left_id, right_id in pairs:
        left = frame.loc[frame.moe_input_id.eq(left_id)]
        right = frame.loc[frame.moe_input_id.eq(right_id)]
        if left.empty or right.empty or left.duplicated(keys).any() or right.duplicated(keys).any():
            raise ValueError("Held-out pair must contain each native/physical lane/rank exactly once")
        joined = left.merge(right, on=keys, how="outer", suffixes=("_left", "_right"),
                            indicator=True, validate="one_to_one")
        if joined["_merge"].ne("both").any():
            raise ValueError("Held-out pair has missing or incompatible native/physical partitions")
        joined = joined.drop(columns="_merge")
        for quantity in ("actual_ms", "predicted_ms", "actual_kernel_count", "predicted_kernel_count"):
            if quantity + "_left" not in joined:
                continue
            first, second = joined[quantity + "_left"], joined[quantity + "_right"]
            joined[quantity + "_difference"] = second - first
            joined[quantity + "_absolute_difference"] = (second - first).abs()
            joined[quantity + "_relative_difference"] = (second-first).abs().div(first.abs().where(first.ne(0)))
        comparisons.extend(joined.to_dict("records"))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--train-inputs", type=Path, required=True)
    parser.add_argument("--heldout-inputs", type=Path, required=True)
    parser.add_argument("--heldout-pair", nargs=2, action="append", default=[], metavar=("LEFT", "RIGHT"),
        help="Collected source/order variants; an absent pair remains unverified in the report")
    parser.add_argument("--predictor-options", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--attention-tp", type=int, required=True)
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--role", choices=("PREFILL", "DECODE"), required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--max-cv", type=float, required=True)
    parser.add_argument("--single-kernel-median-ms", type=float, default=SINGLE_KERNEL_MEDIAN_MS_CEILING)
    parser.add_argument("--single-kernel-max-std-ms", type=float, default=SINGLE_KERNEL_MAX_STD_MS_CEILING)
    parser.add_argument("--training-jobs", type=int, default=1)
    parser.add_argument("--methods", nargs="+", choices=[method.value for method in METHOD_FILES],
        default=[method.value for method in METHOD_FILES],
        help="Measurement families collected by this supplement; every selected CSV is required")
    args = parser.parse_args()
    if args.expected_samples < 2 or not 0 < args.max_cv <= MAX_CV_CEILING:
        parser.error("Use repeated samples and the D31 CV ceiling of 0.05 or lower")
    if not np.isfinite(args.single_kernel_median_ms) or not 0 < args.single_kernel_median_ms <= SINGLE_KERNEL_MEDIAN_MS_CEILING:
        parser.error("single-kernel-median-ms must be finite, positive and at most 0.010")
    if not np.isfinite(args.single_kernel_max_std_ms) or not 0 < args.single_kernel_max_std_ms <= SINGLE_KERNEL_MAX_STD_MS_CEILING:
        parser.error("single-kernel-max-std-ms must be finite, positive and at most 0.001")
    quality_policy = dict(max_cv=args.max_cv, single_kernel_median_ms=args.single_kernel_median_ms,
                          single_kernel_max_std_ms=args.single_kernel_max_std_ms)
    methods = [MeasurementType(name) for name in args.methods]
    if len(methods) != len(set(methods)):
        parser.error("Each selected measurement family must occur once")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    replica = ReplicaConfig(model_name="stepfun-ai/Step-5-Preview", device=args.device,
        attn_tensor_parallel_size=args.attention_tp, attn_dp=args.dp_size,
        moe_tensor_parallel_size=1, moe_expert_parallel_size=args.attention_tp*args.dp_size,
        moe_routing_distribution_type="position_cyclic", moe_all2all_backend="allgather_reducescatter")
    inputs = {split: read_routing_profile_inputs(path) for split, path in
              (("train", args.train_inputs), ("heldout", args.heldout_inputs))}
    if {i.moe_input_id for i in inputs["train"]} & {i.moe_input_id for i in inputs["heldout"]}:
        raise ValueError("Training and held-out input IDs overlap")
    heldout_by_id = {item.moe_input_id: item for item in inputs["heldout"]}
    from collections import Counter
    def positions(item):
        return Counter(position for source in item.source_frames
                       for start, length in zip(source.context_lens, source.query_lens)
                       for position in range(start, start + length))
    for left, right in args.heldout_pair:
        if left == right or left not in heldout_by_id or right not in heldout_by_id:
            raise ValueError("Held-out pairs must name two different frozen held-out inputs")
        if positions(heldout_by_id[left]) != positions(heldout_by_id[right]):
            raise ValueError("Order/source-allocation pair must preserve global live positions")
    config = RandomForrestExecutionTimePredictorConfig(**json.loads(args.predictor_options.read_text()))
    config.num_training_job_threads = args.training_jobs
    (args.output_dir / "predictor_config.json").write_text(json.dumps(asdict(config), indent=2, default=str))
    observations, predictions, partitions, hashes, families = [], [], [], {}, {}
    for method in methods:
        filename = METHOD_FILES[method]
        frames = families[method] = {}
        for split in inputs:
            path = args.artifacts_root / split / "moe/compute" / args.device / replica.model_name / filename
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            frame = frames[split] = pd.read_csv(path, float_precision="round_trip")
            verify_inventory(frame, inputs[split], replica, method)
    # A paired-method count conflict invalidates the measurement before any fitting.
    mismatches = []
    paired_methods = len(methods) == len(METHOD_FILES)
    if paired_methods:
        for split in inputs:
            event, kernel = (families[method][split] for method in METHOD_FILES)
            event = event.copy(); kernel = kernel.copy()
            event.index = pd.Index(cell_keys(event), tupleize_cols=False)
            kernel.index = pd.Index(cell_keys(kernel), tupleize_cols=False)
            kernel = kernel.reindex(event.index)
            columns = [c for c in event if c.startswith("time_stats.") and c.endswith(".kernel_count")]
            if set(columns) != {c for c in kernel if c.startswith("time_stats.") and c.endswith(".kernel_count")}:
                raise ValueError("Paired CSVs have different measured kernel-count scopes")
            for column in columns:
                equal = event[column].eq(kernel[column]) | (event[column].isna() & kernel[column].isna())
                for key in event.index[~equal]:
                    mismatches.append(dict(split=split, cell=list(key), column=column,
                        cuda_event_count=float(event.loc[[key], column].iloc[0]),
                        kernel_only_count=float(kernel.loc[[key], column].iloc[0])))
    (args.output_dir / "paired_counts.json").write_text(json.dumps(mismatches, indent=2))
    if mismatches:
        raise ValueError(f"{len(mismatches)} paired-method kernel-count conflicts; no models fitted")
    for method, frames in families.items():
        directory = args.output_dir / method.value
        directory.mkdir()
        obs, pred, parts = analyze_family(frames, replica, method, config, directory,
            expected_samples=args.expected_samples, quality_policy=quality_policy, role=ClusterType[args.role])
        observations.extend(obs); predictions.extend(pred); partitions.extend(parts)
        pd.DataFrame(observations).to_csv(args.output_dir / "observations.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.output_dir / "heldout_predictions.csv", index=False)
    pair_rows = compare_heldout_pairs(predictions, args.heldout_pair)
    pd.DataFrame(pair_rows).to_csv(args.output_dir / "heldout_pairs.csv", index=False)
    count_mismatches = len(mismatches) if paired_methods else None
    report = dict(input_csv_sha256=hashes, physical_csv_rows=sum(len(v) for v in inputs.values())
        *len(resolve_routed_layer_groups(replica.model_config))*(args.dp_size+replica.moe_expert_parallel_size)*len(methods),
        observations=len(observations), admitted_observations=sum(r["admitted"] for r in observations),
        raw_admitted_observations=sum(r["raw_admitted"] for r in observations),
        duration_statistics=sorted({r["duration_statistic"] for r in observations}),
        measurement_methods=[method.value for method in methods], quality_policy=quality_policy,
        paired_count_check="COMPLETE" if paired_methods else "NOT_APPLICABLE_SINGLE_METHOD",
        paired_count_mismatches=count_mismatches, partitions=partitions,
        heldout_predictions=len(predictions), heldout_inside=sum(r["domain_membership"] == "inside" for r in predictions),
        heldout_pair_rows=len(pair_rows),
        heldout_pair_check="COMPLETE" if args.heldout_pair else "NOT_COLLECTED",
        heldout_nonexact_count_predictions=sum(row.get("exact_ordered_counts") is False for row in predictions),
        heldout_estimated_active_predictions=sum(row.get("launch_kind") == "active"
            and row.get("exact_feature_lookup") is False for row in predictions),
        canonical_coverage=False, price_publication=False)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in report.items() if k != "partitions"}, indent=2))


if __name__ == "__main__":
    main()

"""Verify saved candidate tables without importing Frontier or loading estimators."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys


TASK_ID = "D31.11a-native-admission-confirm02"
EVIDENCE = Path(__file__).resolve().parent.parent
QUALIFICATION = Path("/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02")
POLICY = {"max_cv": 0.05, "single_kernel_median_ms": 0.01,
          "single_kernel_max_std_ms": 0.001}
SOURCE = "604385e0447c5d8bbe177ca941439f8b5b8b9a93"
CELL = ("moe_input_id", "moe_layer_ids", "moe_frame_scope", "moe_source_lane_id", "moe_ep_rank")
FIELDS = ("min", "max", "mean", "std", "median", "count")
ACTUAL = ("actual_min_ms", "actual_max_ms", "actual_mean_ms", "actual_std_ms", "actual_ms", "samples")
csv.field_size_limit(16 * 1024 * 1024)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def table(path):
    path = Path(path)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def cell(row):
    return tuple(row[name] for name in CELL)


def quality(row, prefix=""):
    minimum, maximum, mean, std, median, samples = (float(row[prefix + name]) for name in ACTUAL)
    kernels = float(row[prefix + "actual_kernel_count"])
    assert all(math.isfinite(v) for v in (minimum, maximum, mean, std, median, samples, kernels))
    assert 0 < minimum <= mean <= maximum and minimum <= median <= maximum and std >= 0
    assert samples == 20 and kernels > 0 and kernels.is_integer()
    cv = std / mean
    assert math.isclose(cv, float(row[prefix + "cv"]), rel_tol=1e-12)
    branch = "cv" if cv <= POLICY["max_cv"] else (
        "single_kernel_std" if kernels == 1 and median < POLICY["single_kernel_median_ms"]
        and std <= POLICY["single_kernel_max_std_ms"] else "")
    assert (row[prefix + "admitted"] == "True") == bool(branch)
    assert row[prefix + "admission"] == branch
    return branch


def verify_case(case, width, train_cells, held_cells, train_observations, held_observations, qualified):
    evidence = EVIDENCE / case
    root = QUALIFICATION / case
    summary = load(evidence / "candidate02/summary.json")
    receipt = load(summary["input_receipt"])
    assert summary["quality_policy"] == receipt["quality_policy"] == POLICY
    assert summary["status"] == "COMPLETE" and summary["role"] == "PREFILL"
    assert summary["method"] == "CUDA_EVENT"
    assert summary["original_actual_fields_preserved"] and summary["original_quality_verdicts_reused"]
    assert summary["heldout_rows_promoted"] == 0 and not summary["price_publication"]
    assert not summary["canonical_position_schedule_coverage"]
    assert sha(receipt["target"]) == receipt["target_sha256"] == summary["input_sha256"]
    assert sha(receipt["raw_source"]["path"]) == receipt["raw_source"]["sha256"]
    raw_header, raw_train = table(receipt["raw_source"]["path"])
    target_header, exported = table(receipt["target"])
    assert len(raw_header) == 123 and raw_header == target_header and raw_train == exported
    assert len(exported) == train_cells == receipt["retained_rows"] and receipt["rejected_rows"] == 0
    collected = Path("/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/collected02")
    _, raw_held = table(collected / case / "heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv")
    raw = {(split, cell(row)): row for split, rows in (("train", raw_train), ("heldout", raw_held)) for row in rows}
    assert len(raw) == train_cells + held_cells
    _, observations = table(root / "analysis02/observations.csv")
    assert sha(root / "analysis02/observations.csv") == receipt["observation_sha256"]
    assert Counter(row["split"] for row in observations) == {"train": train_observations, "heldout": held_observations}
    branches = defaultdict(Counter)
    frames = defaultdict(list)
    measured_source_keys = set()
    for row in observations:
        native = raw[(row["split"], cell(row))]
        source_owned = row["moe_frame_scope"] == "source_local" and row["operator"] != "moe_grouped_gemm"
        selected = "device_activity_median" if source_owned and float(native["live_routing_token_count"]) == 0 else "median"
        assert row["duration_statistic"] == selected and row["method"] == "CUDA_EVENT"
        assert int(native["gathered_physical_rows"]) == width and native["evidence_kind"] == "native_measurement"
        assert native["source_revision"] == SOURCE
        prefix = "time_stats." + row["operator"] + "."
        for name, actual in zip(FIELDS, ACTUAL):
            selected_column = prefix + ("device_activity_" if selected == "device_activity_median" else "") + name
            assert float(row[actual]) == float(native[selected_column])
            assert float(row["raw_" + actual]) == float(native[prefix + name])
        branch = quality(row)
        raw_branch = quality(row, "raw_")
        branches[row["split"]][branch or "rejected"] += 1
        branches[row["split"]]["raw_admitted"] += bool(raw_branch)
        frames[(row["split"], cell(row))].append(bool(branch))
        if source_owned:
            measured_source_keys.add((float(native["num_tokens"]), float(native["live_routing_token_count"])))
    assert measured_source_keys == {(1.0, 0.0), (6128.0, 6128.0)}
    joint = {split: sum(all(v) for (s, _), v in frames.items() if s == split) for split in ("train", "heldout")}
    assert joint == {"train": train_cells, "heldout": held_cells - (held_observations - qualified)}
    _, predictions = table(root / "candidate02/heldout_predictions.csv")
    _, original = table(root / "analysis02/heldout_predictions.csv")
    assert predictions == original and len(predictions) == held_observations
    assert sum(r["observation_admitted"] == "True" for r in predictions) == qualified
    assert all(r["domain_membership"] == "inside" and not r["prediction_error"] for r in predictions)
    held_ids = {r["moe_input_id"] for r in predictions}
    train_ids = {r["moe_input_id"] for r in exported}
    assert not held_ids & train_ids
    worst = {}
    rejected = []
    for row in predictions:
        actual, predicted = float(row["actual_ms"]), float(row["predicted_ms"])
        absolute = abs(predicted - actual)
        relative = absolute / abs(actual)
        assert math.isclose(absolute, float(row["absolute_error_ms"]), rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(relative, float(row["relative_error"]), rel_tol=1e-12, abs_tol=1e-15)
        assert float(row["actual_kernel_count"]) == float(row["predicted_kernel_count"])
        values = dict(operator=row["operator"], cell=cell(row), actual_ms=actual, predicted_ms=predicted,
                      absolute_error_ms=absolute, relative_error=relative)
        if row["observation_admitted"] == "True":
            assert relative <= 0.10
            if row["operator"] not in worst or relative > worst[row["operator"]]["relative_error"]:
                worst[row["operator"]] = values
        else:
            rejected.append({**values, "cv": float(row["observation_cv"]),
                             "std_ms": float(row["actual_std_ms"]), "kernels": float(row["actual_kernel_count"]),
                             "domain_membership": row["domain_membership"], "qualified": False})
    partitions = summary["partitions"]
    assert len(partitions) == 7
    for partition in partitions:
        identity = partition["measurement_identity"]
        assert partition["fitted"] and partition["reused_exact_cache"]
        assert partition["training_input_ids"] == sorted(train_ids)
        assert partition["gathered_physical_rows"] == width
        assert identity["source_revision"] == SOURCE and identity["evidence_kind"] == "native_measurement"
        assert identity["measurement_type"] == "CUDA_EVENT"
        expected_statistic = "median" if partition["operator"] == "moe_grouped_gemm" else "source_pricing_median"
        assert identity.get("duration_statistic", "median") == expected_statistic
        assert partition["duration_target"] == f"time_stats.{partition['operator']}.{expected_statistic}"
        if expected_statistic == "source_pricing_median":
            assert identity["feature_columns"] == partition["feature_columns"]
            assert partition["feature_columns"] == ["num_tokens", "live_routing_token_count"]
            assert identity["source_duration_statistics"] == {"idle": "device_activity_median", "live": "median"}
        else:
            assert len(partition["feature_columns"]) == 15
    cache_files = list((root / "candidate02/CUDA_EVENT/cache").glob("*.pkl"))
    assert len(cache_files) == 14 and sum("_kernel_count_" in p.name for p in cache_files) == 7
    assert math.isclose(max(v["relative_error"] for v in worst.values()), summary["maximum_qualified_relative_error"], rel_tol=1e-12)
    return dict(verdict="CONFIRM", target_sha256=receipt["target_sha256"], branches=dict(branches), joint_frames=joint,
                heldout_retained=held_observations, heldout_supported=held_observations, heldout_qualified=qualified,
                partitions=7, duration_count_files=14, heldout_training_rows=0, worst_qualified_by_operator=worst,
                rejected_heldout_rows=rejected, measured_source_keys=sorted(measured_source_keys),
                candidate_file_sha256={p.name: sha(p) for p in sorted(cache_files)})


def main():
    started = datetime.now(timezone.utc).isoformat()
    protected = [p for case in ("h200_32", "h200_64") for p in (EVIDENCE / case).rglob("*") if p.is_file()]
    before = {str(p): sha(p) for p in protected}
    native = load(EVIDENCE.parent / "gpu_ops02/native_receipt_verification02.json")
    assert native["status"] == "PASS" and native["physical_cells"] == 324 and native["paired_samples"] == 6480
    assert native["raw_traces_retained_in_cloud"] and len(native["records"]) == 324
    assert all(r["samples"] == 20 and r["skipped_uncorrelated_activity_count"] == 0 for r in native["records"])
    results = {"h200_32": verify_case("h200_32", 6129, 36, 72, 42, 84, 84),
               "h200_64": verify_case("h200_64", 6131, 72, 144, 84, 168, 167)}
    assert before == {str(p): sha(p) for p in protected}
    print(json.dumps(dict(task_id=TASK_ID, status="PASS", combined_verdict="CONFIRM", cases=results,
        protected_author_files=len(protected), protected_author_files_unchanged=True,
        python=sys.version, started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        evidence_tier="Saved raw/export/observation/prediction tables and completed audit receipts; no estimator execution",
        runtime_publication=False, routing_acceptance=False, clean_ge_acceptance=False), indent=2))


if __name__ == "__main__":
    main()

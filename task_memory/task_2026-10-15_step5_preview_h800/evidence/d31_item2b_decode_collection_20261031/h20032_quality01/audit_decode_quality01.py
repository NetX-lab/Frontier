"""Report original sample quality while the sole collector continues fitting."""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--observations", type=Path)
args = parser.parse_args()
entry = args.run.parents[1] / "moe_curve_analysis01.py"
spec = importlib.util.spec_from_file_location("original_analysis", entry)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
receipt = json.loads((args.run / "collection.json").read_text())
assert receipt["status"] in {"ANALYZING", "ANALYSIS_COMPLETE"}
assert len(receipt["files"]) == 2
assert hashlib.sha256(entry.read_bytes()).hexdigest() == receipt["source_entry_sha256"]
args.output.mkdir(exist_ok=args.observations is not None)
metadata = ["moe_input_id", "moe_layer_ids", "moe_frame_scope", "moe_source_lane_id",
            "moe_ep_rank", "gathered_physical_rows", "num_tokens",
            "live_routing_token_count", "gating_runtime_context"]
if args.observations is not None:
    result = pd.read_csv(args.observations, float_precision="round_trip",
                         converters={"reasons": ast.literal_eval})
    physical_counts = {"heldout" if "heldout" in Path(row["path"]).parts else "train": row["rows"]
                       for row in receipt["files"]}
else:
    observations = []
    physical_counts = {}
    for source in receipt["files"]:
        path = Path(source["path"])
        assert path.stat().st_size == source["bytes"]
        split = "heldout" if "heldout" in path.parts else "train"
        frame = pd.read_csv(path, float_precision="round_trip",
            usecols=lambda column: column in metadata or column.startswith("time_stats."))
        assert len(frame) == source["rows"] == source["expected_rows"]
        physical_counts[split] = len(frame)
        operators = sorted({column.split(".")[1] for column in frame
                            if column.startswith("time_stats.")})
        for operator in operators:
            selected = frame.loc[frame[f"time_stats.{operator}.count"].notna()]
            values = analysis.observation_quality(selected, operator,
                                                  expected_samples=20, max_cv=0.05)
            for row, quality in zip(selected[metadata].to_dict("records"), values):
                observations.append(dict(split=split, method=source["method"],
                                         operator=operator, **row, **quality))
    result = pd.DataFrame(observations)
    result.to_csv(args.output / "observations.csv", index=False)
partitions = []
for key, frame in result.groupby(["split", "moe_layer_ids", "gathered_physical_rows", "operator"]):
    partitions.append(dict(zip(("split", "moe_layer_ids", "gathered_physical_rows", "operator"), key),
        observations=len(frame), admitted=int(frame.admitted.sum()),
        max_cv=float(frame.cv.max()), min_cv=float(frame.cv.min()),
        reasons=dict(Counter(reason for reasons in frame.reasons for reason in reasons))))
source_keys = []
source_rows = result.loc[result.moe_frame_scope.eq("source_local") & result.split.eq("train")]
for key, frame in source_rows.groupby(["moe_layer_ids", "gathered_physical_rows", "operator",
                                      "num_tokens", "live_routing_token_count", "gating_runtime_context"]):
    source_keys.append(dict(zip(("moe_layer_ids", "gathered_physical_rows", "operator", "physical_rows",
                                "live_rows", "gating_runtime_context"), key),
        observations=len(frame), admitted=int(frame.admitted.sum()),
        min_cv=float(frame.cv.min()), max_cv=float(frame.cv.max())))
summary = dict(run_id=receipt["run_id"], generated_at_utc=datetime.now(timezone.utc).isoformat(),
    collector_receipt=str(args.run / "collection.json"), original_source_sha256=receipt["source_entry_sha256"],
    input_csvs=receipt["files"], physical_rows=physical_counts,
    by_split={split: dict(observations=len(frame), admitted=int(frame.admitted.sum()),
        reasons=dict(Counter(reason for reasons in frame.reasons for reason in reasons)))
        for split, frame in result.groupby("split")},
    partitions=partitions, source_keys_without_qualified_training=[row for row in source_keys if row["admitted"] == 0],
    prices_published=False, models_refitted=False, prediction_support_checked=False,
    full_hashes_reused_from_original_collector=True)
(args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False, default=lambda value: value.item()) + "\n")
print(json.dumps({key: value for key, value in summary.items()
                  if key not in {"partitions", "input_csvs"}}, indent=2, default=lambda value: value.item()))

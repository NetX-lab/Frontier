"""Client output-token endpoints for supported canonical native artifact formats."""

import json
import math
from pathlib import Path

import pandas as pd

from tests.comparison.calibration.e2e_metrics_gap import require_written_after
from tests.comparison.calibration.pd_metrics import read_jsonl
from tests.comparison.calibration.pd_replay import drain_servers, canonical_trace_warmup, warmup_class_coverage
from tests.comparison.dp_placement_pp.vllm_replay import adapter_record

TTFT_SEMANTIC = "request_issue_to_first_output_token"
NATIVE_CLIENT_FORMATS = {
    "vllm028": dict(directory="run", summary="replay_summary.json", repetitions="canonical_repetitions",
                    status=0, stream="stream_done", output="output_token_count", adapter="0.28.0",
                    provenance="git"),
    "step5": dict(directory="replay", summary="canonical_summary.json", repetitions=None,
                  status="CLIENT_WORKLOAD_VERIFIED", stream="stream_completed", output="generated_token_count",
                  adapter="step5", provenance="image"),
}


def endpoint_row(identity, arrival, first, last, prompt, output, **diagnostics):
    if (not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (arrival, first, last))
            or not 0 <= arrival <= first <= last or first == 0 or output <= 1):
        raise ValueError(f"Missing or invalid client output-token endpoints: {identity}")
    return dict(request_id=identity, arrival_s=arrival, completion_s=last,
                ttft_ms=(first - arrival) * 1000, tpot_ms=(last - first) * 1000 / (output - 1),
                request_e2e_time_ms=(last - arrival) * 1000,
                request_num_prefill_tokens=prompt, request_num_decode_tokens=output,
                ttft_semantic=TTFT_SEMANTIC, **diagnostics)


def native_client_rows(run_dir: Path, workload: tuple, request_ids: dict, source_format="vllm028") -> dict:
    """Keep repeat-qualified transport IDs, joining only by the stable template ID."""
    workload, formal_rows, warmup_rows = workload
    trace_schema = workload.get("schema") == "frontier.canonical_trace_workload.v1"
    drain = drain_servers(workload)
    template_by_id = {row["request_id"]: row for row in formal_rows + warmup_rows}
    if trace_schema:
        trace_rows = {row["request_id"]: row for row in request_ids["rows"]}
        phase_offset = workload["arrivals"]["formal_phase_offset_s"]
        if (len(trace_rows) != len(request_ids["rows"])
                or request_ids["formal_request_ids"] != [row["request_id"] for row in formal_rows]
                or request_ids["warmup_request_ids"] != [row["request_id"] for row in warmup_rows]
                or set(trace_rows) != set(template_by_id)):
            raise ValueError("Pinned canonical trace identity mismatch")
        for identity, template in template_by_id.items():
            trace_row = trace_rows[identity]
            phase = template["role"]
            offset = phase_offset if phase == "formal" else 0.0
            if (trace_row["role"] != phase
                    or trace_row["phase_arrived_at"] != template["arrived_at"]
                    or template["arrived_at"] != trace_row["arrived_at"] - offset
                    or trace_row["num_prefill_tokens"] != template["num_prefill_tokens"]
                    or trace_row["num_decode_tokens"] != template["num_decode_tokens"]):
                raise ValueError(f"Pinned canonical trace row mismatch: {identity}")
    elif request_ids["rows"] != formal_rows:
        raise ValueError("Pinned canonical formal identity/arrival mismatch")
    source = NATIVE_CLIENT_FORMATS[source_format]
    run = run_dir / source["directory"]
    manifest = run_dir / "run_manifest.json"
    colocation = False
    if source["provenance"] == "git":
        metadata = json.loads(manifest.read_text())
        colocation = metadata.get("schema") == "frontier.native_colocation_run.v1"
        if colocation:
            if (not trace_schema or metadata.get("mode") != "clean"
                    or not metadata.get("harness_commit")
                    or metadata.get("harness_tree_dirty_paths") != []
                    or metadata.get("resources", {}).get("image") !=
                    adapter_record(source["adapter"])["native_reference"]["image"]):
                raise ValueError("Client metrics require clean co-location harness and pinned image provenance")
        elif (metadata.get("mode") != "clean" or metadata.get("groundtruth_tree_dirty") is not False
                or not metadata.get("groundtruth_commit")):
            raise ValueError("Client metrics require recorded clean source provenance")
        for name in ("client_requests.jsonl", source["summary"]):
            require_written_after(run / name, manifest)
    if ((drain and not colocation) or
            (colocation and metadata.get("collection_policy") != workload.get("collection_policy"))):
        raise ValueError("Native collection policy differs from the prepared trace")
    summary = json.loads((run / source["summary"]).read_text())
    if colocation and summary.get("engine_config", {}).get("native_reference", {}).get("image") != metadata["resources"]["image"]:
        raise ValueError("Co-location engine image differs from recorded provenance")
    repetitions = summary[source["repetitions"]] if source["repetitions"] else summary
    if (source["provenance"] == "git" and (
            summary.get("vllm_version") != source["adapter"] or summary.get("mode") != "clean")
            or summary.get("status") != source["status"] or not repetitions.get("client_workload_verified")
            or repetitions.get("observation_errors")):
        raise ValueError("Incomplete or unstable native client repetitions")
    if source["provenance"] == "image" and summary.get("clock") != (
            "prefill-head Linux monotonic; proxy and client on the same host"):
        raise ValueError("Unbound native client clock")
    records = read_jsonl(run / "client_requests.jsonl")
    repeats = workload["repetitions"]["repeat_indices"]
    if [r["repeat"] for r in repetitions["repetitions"]] != repeats:
        raise ValueError("Native repetition population mismatch")
    if source["provenance"] == "image" and not all(
            r.get("client_workload_verified") is True for r in repetitions["repetitions"]):
        raise ValueError("Unverified individual native repetition")
    formal = {r["request_id"]: r for r in request_ids["rows"] if r["role"] == "formal"}
    rule = workload["repetitions"]["runtime_request_id_rule"]
    if len({r["request_id"] for r in records}) != len(records):
        raise ValueError("Duplicate native transport IDs")
    # A Step length sweep only prepares the engines before the first repetition; its records
    # are counted, never measured.
    sweep = repetitions.get("length_sweep") if source["provenance"] == "image" else None
    swept = [r for r in records if r["segment"] == "length_sweep"]
    if len(swept) != (sweep["recorded_requests"] if sweep else 0):
        raise ValueError("Native length-sweep population mismatch")
    records = [r for r in records if r["segment"] != "length_sweep"]
    boundaries = repetitions["idle_boundaries"]
    # A trace repeat sends its warm-up and formal rows as one continuous stream, as Frontier
    # replays the trace, so only whole repeats end at an idle boundary.
    idle_after_phases = ("formal",) if trace_schema and not drain else ("warmup", "formal")
    expected_boundaries = ["before_repeat01_warmup"] + (["after_length_sweep"] if sweep else []) + [
        f"after_repeat{repeat:02d}_{phase}" for repeat in repeats for phase in idle_after_phases]
    if source["provenance"] == "image" and "startup_observation" in repetitions:
        if repetitions["startup_observation"].get("diagnostic_only") is not True:
            raise ValueError("Step startup observation must be explicitly diagnostic")
        expected_boundaries = expected_boundaries[1:]
    if ([b["boundary"] for b in boundaries] != expected_boundaries
            or not all(b["verified"] for b in boundaries)):
        raise ValueError("Missing independently warmed idle boundaries")
    if drain:
        from tests.comparison.calibration.colocation_replay import drain_sample
        services = [f"server{i:02d}" for i in range(drain)]
        if summary["replica_count"] != drain:
            raise ValueError("Native server count differs from collection plan")
        boundaries_by_name = {b["boundary"]: b for b in boundaries}
        baseline = boundaries[0]
        counts = drain_sample(baseline, services, None)
        observed_until = baseline["observed_until"]
    result, previous_end, segment_end = {}, -math.inf, -math.inf
    for repeat in repeats:
        selected = [r for r in records if r["repeat"] == repeat]
        rows = []
        repetition = next(item for item in repetitions["repetitions"] if item["repeat"] == repeat)
        if trace_schema and not drain:
            origin = repetition.get("origin_monotonic")
            if type(origin) not in (int, float) or not math.isfinite(origin):
                raise ValueError("Missing or invalid native trace repeat origin")
        for phase, templates in (("warmup", warmup_rows), ("formal", formal_rows)):
            arrivals = {r["request_id"]: r["arrived_at"] for r in templates}
            phase_rows = [r for r in selected if r["segment"] == phase and r["role"] == phase]
            if len(phase_rows) != len(templates):
                raise ValueError("Native warmup/formal population mismatch")
            if trace_schema and {r.get("template_request_id") for r in phase_rows} != set(arrivals):
                raise ValueError("Native request IDs do not match the canonical trace")
            if drain:
                origin = repetition["phases"][phase]["origin_monotonic"]
                if not math.isfinite(origin) or origin < observed_until:
                    raise ValueError("Native phase origin precedes verified idle")
                boundary = boundaries_by_name[f"after_repeat{repeat:02d}_{phase}"]
                expected = counts.copy()
                for r in phase_rows:
                    ordinal = trace_rows[r["template_request_id"]]["frontier_request_id"]
                    index = ordinal % drain
                    if (ordinal != template_by_id[r["template_request_id"]]["frontier_request_id"]
                            or r["frontier_request_id"] != ordinal or r["server_index"] != index
                            or r["server_endpoint"] != summary["instances"][str(index)]["endpoint"]):
                        raise ValueError("Native drain placement differs from prepared ordinal")
                    expected[services[index]] += 1
                    response = r["response_monotonic"]
                    if not r["last_token_monotonic"] <= response <= boundary["observations"][0]["monotonic"]:
                        raise ValueError("Native HTTP response not complete before drain scrape")
                counts = drain_sample(boundary, services, expected)
                observed_until = boundary["observed_until"]
                if phase == "warmup":
                    classes, _ = canonical_trace_warmup(workload["generator"])
                    coverage = warmup_class_coverage(phase_rows, classes, drain)
                    if repetition["warmup_class_coverage"] != coverage or any(
                            0 in server["class_counts"] for server in coverage):
                        raise ValueError("Incomplete native warm-up class coverage")
            phase_clock = None
            if source["provenance"] == "image":
                phase_clock = next(item for item in repetitions["repetitions"] if item["repeat"] == repeat)["phases"][phase]
                if (phase_clock.get("planned_requests") != len(templates)
                        or phase_clock.get("recorded_requests") != len(templates)
                        or phase_clock.get("failed_request_ids") != []):
                    raise ValueError("Native phase summary population mismatch")
            for r in phase_rows:
                template = r["template_request_id"]
                expected = (workload["lengths"] if not trace_schema else template_by_id.get(template))
                expected_prompt = (expected["prompt_tokens_per_request"] if not trace_schema
                                   else expected["num_prefill_tokens"] if expected else None)
                expected_output = (expected["output_tokens_per_request"] if not trace_schema
                                   else expected["num_decode_tokens"] if expected else None)
                if (r["request_id"] != rule.format(request_id=template, repeat=repeat)
                        or template not in arrivals or r.get("arrived_at") != arrivals[template]
                        or r["status"] != "completed" or r["http_status"] != 200
                        or r.get("error") or r.get("stream_error") or r["validation_errors"]
                        or not r.get(source["stream"])
                        or r["finish_reason"] != "length"
                        or r["num_prefill_tokens"] != expected_prompt
                        or r["num_decode_tokens"] != expected_output
                        or r.get(source["output"]) != r["num_decode_tokens"]
                        or any(r["usage"].get(key) != value for key, value in dict(
                            prompt_tokens=r["num_prefill_tokens"], completion_tokens=r["num_decode_tokens"],
                            total_tokens=r["num_prefill_tokens"] + r["num_decode_tokens"]).items())):
                    raise ValueError(f"Invalid native client identity, scheduled arrival or tokens: {r['request_id']}")
                row = endpoint_row(template, r["dispatch_monotonic"], r.get("first_token_monotonic"),
                                   r.get("last_token_monotonic"), r["usage"]["prompt_tokens"],
                                   r[source["output"]], transport_request_id=r["request_id"], repeat=repeat)
                if trace_schema:
                    arrival = trace_rows[template]["arrived_at"]
                    dispatch = r["dispatch_monotonic"]
                    offset = arrivals[template] if drain else arrival
                    if (r.get("trace_arrived_at") != arrival or dispatch < origin + offset):
                        raise ValueError("Native trace dispatch precedes or disagrees with scheduled arrival")
                    for name, expected in (("dispatch_offset_s", dispatch - origin),
                                           ("send_lateness_s", dispatch - (origin + offset))):
                        value = r.get(name)
                        if (type(value) not in (int, float) or not math.isfinite(value)
                                or not math.isclose(value * 1000, expected * 1000,
                                                    abs_tol=1e-3, rel_tol=0)):
                            raise ValueError(f"Native trace dispatch field disagrees with repeat clock: {name}")
                if source["provenance"] == "image":
                    origin = phase_clock["origin_monotonic"]
                    response = r.get("response_monotonic")
                    if (not isinstance(origin, (int, float)) or not math.isfinite(origin)
                            or r["dispatch_monotonic"] < origin + r["arrived_at"]
                            or not isinstance(response, (int, float)) or not math.isfinite(response)
                            or response < r["last_token_monotonic"]
                            or r.get("accepted_prompt_token_count") != r["num_prefill_tokens"]
                            or not r.get("prompt_sha256")
                            or r.get("accepted_prompt_sha256") != r["prompt_sha256"]):
                        raise ValueError("Step prompt identity, phase clock or response timestamp mismatch")
                for metric_source, target in (("ttft_ms", "ttft_ms"), ("tpot_ms", "tpot_ms"),
                                       ("e2e_ms", "request_e2e_time_ms")):
                    if not math.isclose(r[metric_source], row[target], abs_tol=1e-3, rel_tol=0):
                        raise ValueError("Client metric provenance disagrees with token timestamps")
                if phase == "formal":
                    rows.append(row)
            start = min(r["dispatch_monotonic"] for r in phase_rows)
            end = max(r["last_token_monotonic"] for r in phase_rows)
            if start <= previous_end:
                raise ValueError("Overlapping native warmup/formal windows")
            segment_end = max(segment_end, end)
            if phase in idle_after_phases:
                previous_end, segment_end = segment_end, -math.inf
        if {r["request_id"] for r in rows} != set(formal):
            raise ValueError("Native formal template identity mismatch")
        result[f"repeat{repeat:02d}"] = pd.DataFrame(rows)
    if len(records) != len(repeats) * (len(formal) + workload["warmup"]["num_requests_per_repetition"]):
        raise ValueError("Unclassified native records")
    return result


def frontier_client_rows(run_dir: Path, trace_rows: pd.DataFrame) -> pd.DataFrame:
    [path] = (run_dir / "metrics").rglob("metrics_ground_truth.jsonl")
    require_written_after(path, path.with_name("config.json"))
    templates = trace_rows.to_dict("records")
    mapping = {str(r["frontier_request_id"]): r for r in templates}
    rows = []
    for r in read_jsonl(path):
        if r["event_type"] != "request_completion":
            continue
        template = mapping.get(str(r["request_id"]))
        identity = template["request_id"] if template else f"unmapped:{r['request_id']}"
        if template is None or r["arrived_at"] != template["arrived_at"]:
            raise ValueError(f"Simulator arrival disagrees with pinned trace: {identity}")
        if ("phase_arrived_at" in template
                and (r["num_prefill_tokens"] != template["num_prefill_tokens"]
                     or r["num_decode_tokens"] != template["num_decode_tokens"])):
            raise ValueError(f"Simulator token counts disagree with pinned trace: {identity}")
        row = endpoint_row(identity, r["arrived_at"], r.get("first_decode_token_completed_at"),
                           r["completed_at"], r["num_prefill_tokens"], r["num_decode_tokens"],
                           internal_ttft_ms=r["ttft_ms"])
        # The simulator records client TTFT only for P/D runs; elsewhere the endpoints give it.
        if "client_ttft_ms" in r:
            row["ttft_ms"] = r["client_ttft_ms"]
        rows.append(row)
    if not rows:
        raise ValueError("No completed simulator client records")
    return pd.DataFrame(rows)

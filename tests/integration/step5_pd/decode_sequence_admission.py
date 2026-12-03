"""CPU admission, native comparison and candidate builder for D31.13 P1.

Analyze both geometry jobs together; all A1–A7 must pass before any candidate
is written. Item 5 runtime references and platform image receipts are explicit
inputs, since a Python collector cannot prove its launched container digest.
Run ``--help`` or either subcommand's ``--help`` for the file interfaces.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re
import statistics

from frontier.logger import set_log_level
from frontier.profiling.collectives.step5_decode_sequence import (
    ATTRIBUTION_LIMIT, CALL_COUNTS, COMBINE, CV_LIMIT, DP_SIZES, EXPORTED_CALLS,
    GRAPH_LIMIT, MEASURED_REPLAYS, PASSES, PROFILE_REPLAYS, RULE_LIMIT,
    SENSITIVITY_LIMIT, SENSITIVITY_SCALES, TP_SIZE, WIDTHS, replay_statistics,
    sequence_cases, step_delta_us, validate_preflight,
)
from frontier.profiling.collectives.step5_decode_sequence_profile import (
    kernel_identity, profiled_group_statistics,
)
from frontier.profiling.collectives.vllm_collective_benchmark import write_csv
from frontier.profiling.collectives.vllm_forward_collectives import (
    ModelShape, ServingParallelism, call_bytes, scenarios_from_grid,
)
from tests.integration.step5_pd import native_decode_critical_path as native

# Item 5 used this explicit matching bound; callers can select another bound
# when analyzing another native window. No offsets are applied to rank clocks.
NATIVE_MATCHING_TOLERANCE_US = 6000.


def load_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def iter_jsonl(path: Path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_csv(path: Path) -> list:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def relative_error(value: float, reference: float) -> float:
    if not math.isfinite(value) or not math.isfinite(reference) or reference <= 0:
        return float("inf")
    return abs(value / reference - 1)


def _number(row: dict, key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key}")
    return value


def _boolean(value) -> bool:
    return value is True or value == "True"


def candidate_point(row: dict) -> tuple:
    """The measured backend's uniform graph DP key plus its payload size."""
    op = row["op"]
    if op == "reduce_scatterv_into_output":
        op = "reduce_scatterv"
    tokens = tuple(map(int, row["tokens_per_dp_rank"].split("/")))
    size = int(row["max_input_bytes"])
    gather = op == "all_gatherv"
    if row["group"] != "dp" or op not in ("all_gatherv", "reduce_scatterv"):
        return ()
    row_bytes, remainder = divmod(size, max(tokens) if gather else sum(tokens))
    if (remainder or min(tokens) <= 0 or len(tokens) != int(row["group_size"])
            or row_bytes <= 0 or int(row["max_output_bytes"]) != row_bytes * (sum(tokens) if gather else max(tokens))):
        raise ValueError("Inconsistent DP row geometry")
    unequal = min(tokens) != max(tokens)
    if unequal:
        size = (sum(tokens) if gather else sum(tokens) - min(tokens)) * row_bytes
    return (op, row["group"], len(tokens), row_bytes, _boolean(row["cuda_graph"]), unequal, size)


def build_candidate(base_rows: list[dict], sequence_rows: list[dict]) -> tuple[list, dict]:
    """Drop all pooled rows at replaced points, including padded idle rows."""
    replacements = []
    for row in sequence_rows:
        if (row["call"] not in EXPORTED_CALLS or float(row["spin_scale"]) != 1
                or float(row["expert_gap_scale"]) != 1):
            continue
        point = candidate_point(row)
        if not point or not point[4] or point[5] or int(row["concurrent_dp_rails"]) != TP_SIZE:
            raise ValueError("Candidate rows must be graph-mode uniform DP on all 8 rails")
        if not math.isfinite(float(row["median_us"])) or float(row["median_us"]) <= 0:
            raise ValueError("Invalid candidate price")
        replacement = dict(row)
        # A sequence row has one price; the measured backend reads it from this column.
        replacement["last_entry_median_us"] = replacement["median_us"]
        if replacement["op"] == "reduce_scatterv_into_output":
            replacement["source"] = (str(replacement.get("source", "")) +
                                     "; entrypoint=reduce_scatterv_into_output").lstrip("; ")
            replacement["op"] = "reduce_scatterv"
        replacements.append(replacement)
    if not replacements:
        raise ValueError("No baseline sequence rows to replace")
    points = {candidate_point(r) for r in replacements}
    dropped = [r for r in base_rows if candidate_point(r) in points]
    retained = [r for r in base_rows if candidate_point(r) not in points]
    return retained + replacements, dict(dropped_rows=len(dropped), appended_rows=len(replacements),
        dropped_scenarios=dict(Counter(r["scenario"] for r in dropped)),
        replaced_points=[list(p) for p in sorted(points)])


def candidate_backend_checks(base: Path, candidate: Path, rows: list[dict], geometry: str) -> dict:
    """Load actual candidates, verify exact lookups and unchanged other curves."""
    from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig
    from frontier.types import ClusterType
    dp_size = int(geometry[2:])
    def load(path):
        # The lookup is compared with the measured rows, so no collective is scaled.
        return MeasuredCCBackend(MeasuredCCBackendConfig(summary_csv_path=str(path),
                                                         collective_scaling_factors={}),
                                 ClusterType.DECODE, "h200", "h200_dgx", dp_size * TP_SIZE)
    original, measured = load(base), load(candidate)
    if original._curves != measured._curves:
        raise ValueError("Candidate changed TP curves")
    unaffected = lambda backend: {key: curve for key, curve in backend._dp_curves.items()
                                   if not key[4] or key[5]}
    if unaffected(original) != unaffected(measured):
        raise ValueError("Candidate changed eager or unequal-row DP curves")
    grouped = defaultdict(list)
    for row in rows:
        if float(row["spin_scale"]) != 1 or float(row["expert_gap_scale"]) != 1:
            continue
        grouped[candidate_point(row)].append(row)
    checked = []
    deltas = {}
    dominant_width = 16 if dp_size == 4 else 32
    for point, samples in sorted(grouped.items()):
        tokens = tuple(map(int, samples[0]["tokens_per_dp_rank"].split("/")))
        operation = "allgather" if point[0] == "all_gatherv" else "reduce_scatter"
        value = measured.predict_dp_rows(operation, tokens, point[3], True, "ATTN_DP") * 1000
        expected = statistics.median(float(row["median_us"]) for row in samples)
        if not math.isclose(value, expected, rel_tol=1e-12):
            raise ValueError("Candidate failed exact replaced-point lookup")
        checked.append(dict(point=list(point), measured_us=value))
        if tokens[0] == dominant_width:
            old = original.predict_dp_rows(operation, tokens, point[3], True, "ATTN_DP") * 1000
            deltas[samples[0]["call"]] = dict(old_us=old, new_us=value, delta_us=value - old)
    warnings = [dict(key=list(key), lower_bytes=curve.sizes[i-1], upper_bytes=curve.sizes[i],
                     lower_us=curve.times_us[i-1], upper_us=curve.times_us[i])
                for curves in (measured._curves, measured._dp_curves) for key, curve in curves.items()
                for i in range(1, len(curve.sizes)) if curve.times_us[i] < curve.times_us[i-1]]
    return dict(passed=True, exact_lookups=checked, tp_eager_unequal_curves_unchanged=True,
        describe_curves=measured.describe_curves(), non_monotone_points=warnings,
        fixed_width_delta=dict(width=dominant_width, calls=deltas,
            component_delta_us=step_delta_us(*(deltas[call]["delta_us"] for call in EXPORTED_CALLS))))


def compare_profiles(exports: list, layer_dispatch: tuple[str, ...], *, dp_size: int,
                     tp_size: int, max_offset_us: float) -> dict:
    """Reuse native matching and attribution without changing their behavior."""
    ranks = {(r["dp"], r["tp"]): r["steps"] for r in exports}
    expected = {(dp, tp) for dp in range(dp_size) for tp in range(tp_size)}
    if len(ranks) != len(exports) or set(ranks) != expected:
        raise ValueError("Expected exactly one trace for every configured DP/TP rank")
    groups, matching = native.match_steps(ranks, max_offset_us, len(layer_dispatch))
    records, native_phases = [], []
    for ordinal, (group, offsets) in enumerate(groups):
        record = profiled_group_statistics(group, layer_dispatch, classify=native.collective_indices)
        record.update(matched_step=ordinal, max_matching_offset_us=max(map(abs, offsets.values())))
        records.append(record)
        for dp in range(dp_size):
            phases = native.engine_phases(group, dp)
            phases.update(matched_step=ordinal)
            native_phases.append(phases)
    return dict(matched_groups=len(groups), matching=matching, steps=records,
                native_phases=native_phases)


def admission_gates(rows: list[dict], totals: list[dict], profiles: list[dict], checks: dict,
                    cases: list[dict], *, runtime_reference: dict,
                    image_receipts: dict, timed_prices: dict | None = None,
                    plain_totals: dict | None = None) -> dict:
    """A1–A7 over validated job outputs; missing/duplicate evidence fails closed.

    cases include geometry, key, width, spin_scale and expert_gap_scale.
    profiles include raw per-replay rule statistics and kernel identity errors.
    timed_prices optionally supplies medians over all 90 raw timed replays;
    standalone fixtures use medians of the three pass medians.
    """
    gates = {f"A{i}": {"passed": True, "errors": [], "comparisons": []} for i in range(1, 8)}
    def fail(gate, error):
        gates[gate]["passed"] = False
        gates[gate]["errors"].append(error)
    def compare(gate, identity, value, reference, limit):
        error = relative_error(value, reference)
        gates[gate]["comparisons"].append(dict(identity=identity, value=value,
            reference=reference, absolute_relative_error=error if math.isfinite(error) else None, limit=limit))
        if error > limit:
            fail(gate, f"{identity}: relative error {error:.8g} > {limit:g}")
    by_case = {(c["geometry"], c["case"]): c for c in cases}
    baseline = {k: c for k, c in by_case.items()
                if c["spin_scale"] == c["expert_gap_scale"] == 1.}
    expected_rows = {(g, k, p, name) for g, k in by_case for p in range(PASSES) for name in EXPORTED_CALLS}
    seen, row_groups = Counter(), defaultdict(list)
    for row in rows:
        identity = (row["geometry"], row["case"], int(row["pass"]), row["call"])
        seen[identity] += 1
        row_groups[identity[0], identity[1], identity[3]].append(row)
        if identity not in expected_rows:
            fail("A1", f"Unexpected exported row {identity}")
        if _number(row, "median_us") <= 0:
            fail("A1", f"Nonpositive exported price {identity}")
        if identity[:2] in baseline:
            cv, mean, std = (_number(row, field) for field in ("cv", "mean_us", "std_us"))
            if mean <= 0 or std < 0 or not math.isclose(cv, std / mean, rel_tol=1e-9, abs_tol=1e-12) or cv > CV_LIMIT:
                fail("A1", f"{identity}: invalid CV or CV {cv:g} > {CV_LIMIT:g}")
        if (not _boolean(row["cuda_graph"]) or int(row["concurrent_dp_rails"]) != TP_SIZE
                or row["timing_domain"] != "decode_sequence_critical_rail"):
            fail("A1", f"Invalid row domain/rails {identity}")
    for identity in expected_rows:
        if seen[identity] != 1:
            fail("A1", f"Expected exactly one row {identity}, found {seen[identity]}")
    prices = timed_prices or {k: statistics.median(_number(r, "median_us") for r in values)
                              for k, values in row_groups.items()}
    total_groups, case_totals = Counter(), defaultdict(list)
    for row in totals:
        key = row["geometry"], row["case"]
        identity = (*key, int(row["pass"]))
        total_groups[identity] += 1
        compare("A2", str(identity) + " timed/plain", _number(row, "timed_us"), _number(row, "plain_us"), GRAPH_LIMIT)
        if key in baseline:
            case_totals[key].append(row)
    expected_totals = {(*key, p) for key in by_case for p in range(PASSES)}
    if set(total_groups) != expected_totals or any(n != 1 for n in total_groups.values()):
        fail("A2", "Missing, duplicate or unexpected per-pass totals")
    for key, values in case_totals.items():
        profiled_values = [_number(r, "profiled_plain_us") for r in values]
        if len(set(profiled_values)) != 1:
            fail("A2", f"{key}: per-case profiled total differs across pass rows")
        profiled = statistics.median(profiled_values)
        plain = (plain_totals[key] if plain_totals and key in plain_totals else
                 statistics.median(_number(r, "plain_us") for r in values))
        compare("A2", str(key) + " profiled/plain", profiled, plain, GRAPH_LIMIT)
    profile_groups = defaultdict(list)
    for profile in profiles:
        key = profile["geometry"], profile["case"]
        profile_groups[key].append(profile)
        if key not in baseline or profile.get("kernel_errors"):
            fail("A3", f"{key}: unexpected profile or native kernel identity mismatch")
        if profile.get("timestamp_domain") != "absolute_kineto_ns_to_us":
            fail("A3", f"{key}: profiler timestamps are not absolute Kineto timestamps")
    for key in baseline:
        evidence = profile_groups[key]
        if len(evidence) != PROFILE_REPLAYS or {p["replay"] for p in evidence} != set(range(PROFILE_REPLAYS)):
            fail("A3", f"{key}: expected {PROFILE_REPLAYS} distinct profiled replays")
            continue
        for name in EXPORTED_CALLS:
            p1 = statistics.median(p["statistics"]["p1"]["raw"][name] for p in evidence)
            native_price = statistics.median(p["statistics"]["native"]["raw"][name] for p in evidence)
            if (*key, name) not in prices:
                fail("A5", f"Missing timed price {key} {name}")
            else:
                compare("A5", f"{key} {name} timed/profiled P1", prices[(*key, name)], p1, ATTRIBUTION_LIMIT)
            compare("A6", f"{key} {name} P1/native", p1, native_price, RULE_LIMIT)
    geometries = {c["geometry"] for c in cases}
    if geometries != {"dp2", "dp4"}:
        fail("A4", "Admission requires both DP2 and DP4 jobs")
    for geometry in geometries:
        check = checks.get(geometry, {})
        expected_runtime = runtime_reference.get(geometry, {})
        image = image_receipts.get(geometry, {}).get("image")
        if (not isinstance(image, str) or not re.fullmatch(r".+@sha256:[0-9a-f]{64}", image)
                or image != expected_runtime.get("image")):
            fail("A4", f"{geometry}: platform image receipt differs from Item 5 digest")
        observed = check.get("runtime", {}).get("communicator_selection")
        if not observed or observed != expected_runtime.get("communicator_selection"):
            fail("A4", f"{geometry}: observed communicator selection differs from Item 5")
        preflight = check.get("preflight", {})
        if not preflight.get("passed") or len(preflight.get("per_rank", [])) != int(geometry[2:]) * TP_SIZE:
            fail("A4", f"{geometry}: preflight missing or failed")
        else:
            for rank in preflight["per_rank"]:
                try:
                    validate_preflight(rank["readings"])
                    if rank.get("passed") is not True or rank.get("external_events") is not True:
                        raise ValueError("external-event preflight failed")
                except (ValueError, KeyError) as error:
                    fail("A4", f"{geometry}: {error}")
        numerical = check.get("numerical", {})
        for g, key in by_case:
            if g != geometry:
                continue
            n = numerical.get(key, {})
            if (n.get("passed") is not True or len(n.get("per_rank", [])) != int(geometry[2:]) * TP_SIZE
                    or any(r.get("passed") is not True or
                           set(r.get("calls", {})) != {*EXPORTED_CALLS, "embedding_all_reduce", "logits_all_gather"}
                           or not all(r["calls"].values()) for r in n.get("per_rank", []))):
                fail("A4", f"{geometry} {key}: numerical check missing or failed")
    # A7 includes every variant on the two predeclared dominant widths. It
    # never admits a partial width range when schedule sensitivity is >5%.
    sensitivity = []
    for geometry, width in (("dp4", 16), ("dp2", 32)):
        native_cases = [c for c in baseline.values() if c["geometry"] == geometry and c["width"] == width]
        if len(native_cases) != 1:
            fail("A7", f"Missing baseline dominant case {geometry} b{width}")
            continue
        base = native_cases[0]
        for scales in SENSITIVITY_SCALES:
            variants = [c for c in cases if c["geometry"] == geometry and c["width"] == width
                        and (c["spin_scale"], c["expert_gap_scale"]) == scales]
            if len(variants) != 1:
                fail("A7", f"Expected one sensitivity case {geometry} b{width} {scales}")
                continue
            for name in EXPORTED_CALLS:
                a, b = (geometry, variants[0]["case"], name), (geometry, base["case"], name)
                if a not in prices or b not in prices:
                    fail("A7", f"Missing sensitivity prices {a} or {b}")
                else:
                    sensitivity.append(relative_error(prices[a], prices[b]))
                    compare("A7", str(a), prices[a], prices[b], SENSITIVITY_LIMIT)
    for geometry in geometries:
        widths = [c["width"] for c in baseline.values() if c["geometry"] == geometry]
        if sorted(widths) != list(WIDTHS):
            fail("A1", f"{geometry}: missing, duplicate or unexpected baseline widths {widths}")
    return dict(admitted=all(g["passed"] for g in gates.values()), gates=gates,
                sensitivity=max(sensitivity) if sensitivity and all(map(math.isfinite, sensitivity)) else None,
                disposition="candidate permitted" if all(g["passed"] for g in gates.values()) else
                            "no candidate; failed gates require evidence or a new schedule decision")


def analyze_jobs(jobs: dict, runtime_reference: dict, image_receipts: dict, *,
                 model_config: Path | None = None, template: Path | None = None) -> tuple[dict, dict, list]:
    rows, totals, profiles, cases, checks, prices, plain_totals = [], [], [], [], {}, {}, {}
    job_rows = {}
    for geometry, directory in jobs.items():
        plan = load_json(directory / "plan.json")
        from copy import deepcopy
        from hashlib import sha256
        config = deepcopy(plan["config"])
        if model_config is not None:
            config["model_config"] = str(model_config)
        if template is not None:
            config["decode_sequence"]["template"] = str(template.resolve())
        template_path = Path(config["decode_sequence"]["template"])
        if not template_path.is_absolute():
            template_path = directory / template_path
        model_path = Path(config["model_config"])
        inputs = plan["decode_sequence_inputs"]
        if (sha256(model_path.read_bytes()).hexdigest() != inputs["model_config_sha256"]
                or sha256(template_path.read_bytes()).hexdigest() != inputs["template_sha256"]):
            raise ValueError("Analyzer model/template differs from measured sequence input hashes")
        parallel = ServingParallelism.from_engine(config["engine"])
        if geometry != f"dp{parallel.data_parallel_size}" or parallel.tensor_parallel_size != TP_SIZE:
            raise ValueError("Job label/geometry differs from benchmark plan")
        model = ModelShape.from_hf_config(load_json(Path(config["model_config"])))
        sequences = sequence_cases(config, model, parallel, scenarios_from_grid(parallel, config["grid"]), directory / "benchmark.json")
        if [c.describe() for c in sequences] != inputs["cases"]:
            raise ValueError("Analyzer sequence cases differ from measured plan")
        by_case = {c.key: c for c in sequences}
        cases.extend(dict(geometry=geometry, case=c.key, width=c.scenario.tokens_per_dp_rank[0],
                          spin_scale=c.spin_scale, expert_gap_scale=c.expert_gap_scale) for c in sequences)
        job_rows[geometry] = read_csv(directory / "sequence_summary.csv")
        for row in job_rows[geometry]:
            case = by_case[row["case"]]
            calls = {p.call.name: p.call for p in case.positions}
            call = calls[row["call"]]
            expected_bytes = call_bytes(call, parallel, 0)
            expected_tokens = "/".join(map(str, case.scenario.tokens_per_dp_rank))
            if (row["call"] not in EXPORTED_CALLS or row["op"] != call.op or row["group"] != call.group
                    or int(row["group_size"]) != parallel.data_parallel_size
                    or int(row["calls_per_forward"]) != call.calls_per_forward
                    or row["tokens_per_dp_rank"] != expected_tokens
                    or (int(row["max_input_bytes"]), int(row["max_output_bytes"])) != expected_bytes
                    or float(row["spin_scale"]) != case.spin_scale
                    or float(row["expert_gap_scale"]) != case.expert_gap_scale):
                raise ValueError("Sequence summary identity/bytes differ from the model plan")
        rows.extend(dict(r, geometry=geometry) for r in job_rows[geometry])
        job_totals = read_csv(directory / "sequence_totals.csv")
        totals.extend(dict(r, geometry=geometry) for r in job_totals)
        checks[geometry] = load_json(directory / "sequence_checks.json")
        grouped, call_values, pass_values = defaultdict(list), defaultdict(list), defaultdict(list)
        diagnostic_values, dp_totals = defaultdict(list), defaultdict(list)
        for record in iter_jsonl(directory / "sequence_measurements.jsonl"):
            if record["case"] not in by_case or record["variant"] not in ("timed", "plain", "spin_only"):
                raise ValueError("Unexpected raw sequence measurement")
            key = record["case"], record["pass"], record["variant"]
            ranks = record["ranks"]
            if len(ranks) != parallel.world_size or {r["rank"] for r in ranks} != set(range(parallel.world_size)):
                raise ValueError("Missing raw measurement ranks")
            if any(r["queue_held"] is not True or _number(r, "outer_us") <= 0 for r in ranks):
                raise ValueError("Raw replay not queued or has invalid total")
            grouped[key].append((record["replay"], max(r["outer_us"] for r in ranks)))
            if record["variant"] == "timed":
                stats = replay_statistics(ranks, by_case[record["case"]].layer_dispatch,
                    tp_size=TP_SIZE, dp_size=parallel.data_parallel_size)
                dp_totals[record["case"], record["pass"]].append(sum(
                    CALL_COUNTS[call] * stats["calls"][call] for call in EXPORTED_CALLS))
                for metric, value in stats["diagnostics"].items():
                    diagnostic_values[record["case"], record["pass"], metric].append(value)
                for call in EXPORTED_CALLS:
                    call_values[record["case"], call].append(stats["calls"][call])
                    pass_values[record["case"], record["pass"], call].append(stats["calls"][call])
        expected = {(c.key, p, v) for c in sequences for p in range(PASSES) for v in ("timed", "plain", "spin_only")}
        if set(grouped) != expected or any(len(v) != MEASURED_REPLAYS or
                {r[0] for r in v} != set(range(MEASURED_REPLAYS)) for v in grouped.values()):
            raise ValueError("Missing/duplicate raw replays, variants or passes")
        for row in job_totals:
            for variant in ("timed", "plain", "spin_only"):
                values = grouped[row["case"], int(row["pass"]), variant]
                median = statistics.median(value for _, value in values)
                if not math.isclose(float(row[variant + "_us"]), median, rel_tol=1e-9):
                    raise ValueError("Sequence totals do not agree with raw measurements")
            if not math.isclose(float(row["event_attributed_dp_us"]),
                    statistics.median(dp_totals[row["case"], int(row["pass"])]), rel_tol=1e-9):
                raise ValueError("Attributed DP total does not agree with raw measurements")
        from frontier.profiling.collectives.step5_decode_sequence import sample_statistics
        for row in job_rows[geometry]:
            stats = sample_statistics(pass_values[row["case"], int(row["pass"]), row["call"]])
            if any(not math.isclose(float(row[k]), value, rel_tol=1e-9, abs_tol=1e-12) for k, value in stats.items()):
                raise ValueError("Sequence summary does not agree with raw rank-local statistics")
        prices.update({(geometry, case, call): statistics.median(v) for (case, call), v in call_values.items()})
        plain_totals.update({(geometry, c.key): statistics.median(value
            for p in range(PASSES) for _, value in grouped[c.key, p, "plain"]) for c in sequences})
        profiled_totals = defaultdict(list)
        for profile in iter_jsonl(directory / "sequence_profiled.jsonl"):
            case = by_case[profile["case"]]
            comparison = compare_profiles(profile["exports"], case.layer_dispatch,
                dp_size=parallel.data_parallel_size, tp_size=TP_SIZE,
                max_offset_us=NATIVE_MATCHING_TOLERANCE_US)
            if comparison["matched_groups"] != 1 or comparison["matching"]["rejected_reference_steps"]:
                raise ValueError("Profiled replay did not match every rank to one complete decode step")
            profiled_totals[case.key].append(max(
                max(k[0] + k[1] for k in rank["steps"][0]["kernels"]) -
                min(k[0] for k in rank["steps"][0]["kernels"]) for rank in profile["exports"]))
            profiles.append(dict(profile, geometry=geometry,
                kernel_errors=kernel_identity(profile["exports"]), statistics=comparison["steps"][0],
                native_phases=comparison["native_phases"]))
        for row in job_totals:
            if by_case[row["case"]].baseline:
                values = profiled_totals[row["case"]]
                if not values or not math.isclose(float(row["profiled_plain_us"]), statistics.median(values), rel_tol=1e-9):
                    raise ValueError("Profiled totals do not agree with absolute kernel exports")
        checks[geometry]["programmed_sleeps"] = [dict(case=c.key,
            dispatch_sleep_mean_us=statistics.fmean(c.gap_us(p) for p in c.positions if p.op == "dp_dispatch"),
            expert_sleep_mean_us=statistics.fmean(c.gap_us(p) for p in c.positions if p.op == "dp_combine"),
            total_gap_us=c.describe()["gap_total_us"]) for c in sequences]
        checks[geometry]["diagnostics"] = [dict(case=case, **{"pass": p}, metric=metric,
            median_us=statistics.median(values)) for (case, p, metric), values in diagnostic_values.items()]
    admission = admission_gates(rows, totals, profiles, checks, cases,
        runtime_reference=runtime_reference, image_receipts=image_receipts,
        timed_prices=prices, plain_totals=plain_totals)
    admission["diagnostics"] = {geometry: dict(measured=check["diagnostics"], programmed=check["programmed_sleeps"])
                                for geometry, check in checks.items()}
    admission["same_allocation_control"] = []
    for geometry, directory in jobs.items():
        controls = read_csv(directory / "summary.csv")
        for case in cases:
            if case["geometry"] != geometry or case["spin_scale"] != 1 or case["expert_gap_scale"] != 1:
                continue
            scenario = case["case"].split(":", 1)[0]
            for call in EXPORTED_CALLS:
                values = [float(r["median_us"]) for r in controls if r["scenario"] == scenario and r["call"] == call]
                admission["same_allocation_control"].append(dict(geometry=geometry, case=case["case"], call=call,
                    control_us=statistics.median(values) if values else None,
                    sequence_us=prices[geometry, case["case"], call]))
    admission["reconciliation"] = [dict(geometry=row["geometry"], case=row["case"], **{"pass": int(row["pass"])},
        event_free_collective_us=float(row["plain_us"]) - float(row["spin_only_us"]),
        event_attributed_dp_us=float(row["event_attributed_dp_us"]),
        remaining_collective_us=float(row["plain_us"]) - float(row["spin_only_us"]) - float(row["event_attributed_dp_us"])) for row in totals]
    return admission, job_rows, profiles


def summarize_native(comparison: dict) -> dict:
    """Native counterpart: layer means keep a replay's per-call sums intact."""
    rows = comparison["steps"]
    if not rows:
        raise ValueError("No complete native decode groups")
    calls = {}
    for rule in ("p1", "native"):
        calls[rule] = {domain: {call: dict(
            mean_us=statistics.fmean(row[rule][domain][call] for row in rows),
            median_us=statistics.median(row[rule][domain][call] for row in rows))
            for call in EXPORTED_CALLS} for domain in ("raw", "clipped")}
    return dict(matched_groups=len(rows), calls=calls,
        rule_disagreement_fraction=statistics.fmean(r["rule_disagreement_fraction"] for r in rows),
        native_phase_closure_max_abs_us=max(abs(r["closure_error_us"]) for r in comparison["native_phases"]),
        native_phase_dp_per_call_mean_us={COMBINE: statistics.fmean(
            (r["phases_ms"].get("dp_reduce_scatter", 0) + r["phases_ms"].get("dp_reduce_scatter_wait_estimate", 0))
            * 1000 / CALL_COUNTS[COMBINE] for r in comparison["native_phases"])})


def _assignments(values: list[str]) -> dict:
    result = {}
    for value in values:
        label, path = value.split("=", 1)
        if label in result:
            raise ValueError(f"Duplicate geometry {label}")
        result[label] = Path(path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze", help="Apply A1–A7 and write admitted candidate tables")
    analyze.add_argument("--job", action="append", required=True, metavar="dpN=DIR")
    analyze.add_argument("--runtime-reference", type=Path, required=True,
        help="Item 5 JSON: {dp2/dp4: {image: immutable digest, communicator_selection: rank policies}}")
    analyze.add_argument("--image-receipt", action="append", required=True, metavar="dpN=JSON",
        help="Platform receipt for each measured job, with its actual image field")
    analyze.add_argument("--base-summary", action="append", required=True, metavar="dpN=CSV")
    analyze.add_argument("--output-dir", type=Path, required=True)
    analyze.add_argument("--model-config", type=Path,
        help="Local copy of the staged model config; must match plan.json SHA-256")
    analyze.add_argument("--template", type=Path,
        help="Local copy of the staged template; must match plan.json SHA-256")
    counterpart = sub.add_parser("native", help="Evaluate both rules on native compact exports")
    counterpart.add_argument("kernels", nargs="+", type=Path)
    counterpart.add_argument("--model-config", type=Path, required=True)
    counterpart.add_argument("--dp-size", type=int, default=4)
    counterpart.add_argument("--tp-size", type=int, default=TP_SIZE)
    counterpart.add_argument("--max-clock-offset-us", type=float, default=NATIVE_MATCHING_TOLERANCE_US)
    counterpart.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "native":
        model = ModelShape.from_hf_config(load_json(args.model_config))
        dispatches = tuple(EXPORTED_CALLS[0] if layer in model.fp8_moe_layers else EXPORTED_CALLS[1]
                           for layer in model.moe_layer_ids())
        # Consecutive windows are identified by one complete set of DP/TP
        # ranks. Load/finish each window separately to bound large gzip inputs.
        exports, windows, paths = [], [], []
        for path in args.kernels:
            data = load_json(path)
            exports.extend(data)
            paths.append(str(path))
            del data
            if len(exports) == args.dp_size * args.tp_size:
                comparison = compare_profiles(exports, dispatches, dp_size=args.dp_size,
                    tp_size=args.tp_size, max_offset_us=args.max_clock_offset_us)
                windows.append(dict(paths=paths, matching=comparison["matching"], **summarize_native(comparison)))
                exports, paths = [], []
                del comparison
            elif len(exports) > args.dp_size * args.tp_size:
                raise ValueError("Native input files do not partition into complete windows")
        if exports:
            raise ValueError("Incomplete native rank window")
        result = dict(diagnostic_only=True, windows=windows,
            rule="P1 largest combine_end - previous rank-local TP end; native latest TP start",
            aggregation="layer mean per call; mean over TP groups per replay; mean and median over matched replays",
            limitations=["Raw DP spans include native host skew and expert imbalance.",
                          "Native rule clipped values use the native analyzer's ordered overlap-free union."])
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    jobs, bases = _assignments(args.job), _assignments(args.base_summary)
    try:
        if set(jobs) != {"dp2", "dp4"} or set(bases) != set(jobs):
            raise ValueError("Both DP2/DP4 jobs and base summaries are required")
        receipts = {g: load_json(p) for g, p in _assignments(args.image_receipt).items()}
        result, rows, profiles = analyze_jobs(jobs, load_json(args.runtime_reference), receipts,
            model_config=args.model_config, template=args.template)
        candidates = {}
        if result["admitted"]:
            for geometry, base in bases.items():
                candidate, changes = build_candidate(read_csv(base), rows[geometry])
                candidates[geometry] = candidate
                result.setdefault("candidates", {})[geometry] = dict(path=str(output / geometry / "summary.csv"), **changes)
        # Compute every candidate before writing any: a failed gate or malformed
        # second base must not produce an apparently complete first candidate.
        from tempfile import TemporaryDirectory
        from tests.helpers.provenance_fixtures import stage_existing_test_files
        with TemporaryDirectory(prefix="candidate_checks_", dir=output) as staging:
            for geometry, candidate in candidates.items():
                staged_dir = Path(staging) / geometry
                staged_dir.mkdir(parents=True, exist_ok=True)
                staged = staged_dir / "summary.csv"
                write_csv(staged, candidate)
                stage_existing_test_files(
                    [staged],
                    producer_family="step5_decode_sequence",
                    measurement_family="CUDA_EVENT",
                    vllm_version_label="step-5-preview",
                    device_sku="h200",
                )
                result["candidates"][geometry]["backend_checks"] = candidate_backend_checks(
                    bases[geometry], staged, rows[geometry], geometry)
            for geometry, candidate in candidates.items():
                (output / geometry).mkdir(exist_ok=True)
                out_csv = output / geometry / "summary.csv"
                write_csv(out_csv, candidate)
                stage_existing_test_files(
                    [out_csv],
                    producer_family="step5_decode_sequence",
                    measurement_family="CUDA_EVENT",
                    vllm_version_label="step-5-preview",
                    device_sku="h200",
                )
                # The backend checks loaded the staged file; report the durable
                # candidate path in describe_curves after the same rows publish.
                for curve in result["candidates"][geometry]["backend_checks"]["describe_curves"]:
                    curve["source_files"] = (str(output / geometry / "summary.csv"),)
        with (output / "sequence_profiled_analysis.jsonl").open("w") as handle:
            for profile in profiles:
                handle.write(json.dumps(profile) + "\n")
    except (ValueError, KeyError, OSError) as error:
        result = dict(admitted=False, input_error=str(error), disposition="no candidate; repair incomplete or invalid evidence")
    (output / "admission.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["admitted"] else 1


if __name__ == "__main__":
    set_log_level("error")  # Frontier logs INFO and WARNING to stdout, which carries the result.
    raise SystemExit(main())

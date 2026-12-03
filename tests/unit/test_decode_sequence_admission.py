"""Admission counterexamples and existing measured-backend candidate integration."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig
from frontier.profiling.collectives import step5_decode_sequence as sequence
from tests.helpers.provenance_fixtures import stage_existing_test_files
from frontier.profiling.collectives.vllm_collective_benchmark import write_csv
from frontier.profiling.collectives.vllm_forward_collectives import call_bytes, step5_dispatch_row
from frontier.types import ClusterType
from tests.integration.step5_pd import decode_sequence_admission as admission
from tests.unit.test_decode_sequence import config, make_case, preflight_readings, ROOT

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "integration/step5_pd"
FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures/vllm_versions/step-5-preview/decode_sequence"

STEP_H200 = ROOT / "data/profiling/vllm/step-5-preview/network/h200_dgx/summary.csv"


def job_summary(directory, dp):
    """Write the TP8 DP<dp> job's lines of the pooled H200 summary without the job column.

    The pooled summary keeps each job's source lines byte for byte behind its job value,
    so this is the summary that job measured.
    """
    receipt = json.loads(STEP_H200.with_name("summary_provenance.json").read_text())
    [job] = [source["job"] for source in receipt["sources"] if source["topology"] == f"TP8 DP{dp} EP{8 * dp}"]
    header, *lines = STEP_H200.read_bytes().splitlines(keepends=True)
    prefix = f"{job},".encode()
    sub = directory / f"dp{dp}"
    sub.mkdir(parents=True, exist_ok=True)
    path = sub / f"summary_dp{dp}.csv"
    path.write_bytes(header.removeprefix(b"job,") + b"".join(
        line.removeprefix(prefix) for line in lines if line.startswith(prefix)))
    stage_existing_test_files(
        [path],
        producer_family="collectives",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
        device_sku="h200",
    )
    return path


def gate_fixture():
    cases, rows, totals, profiles, checks, reference, receipts = [], [], [], [], {}, {}, {}
    for dp in (2, 4):
        geometry = f"dp{dp}"
        cfg = config(dp)
        for entry in cfg["decode_sequence"]["cases"]:
            width = int(entry["scenario"].partition("_b")[2])
            case, _, _, calls = make_case(dp, width, (entry["spin_scale"], entry["expert_gap_scale"]))
            cases.append(dict(geometry=geometry, case=case.key, width=width,
                              spin_scale=case.spin_scale, expert_gap_scale=case.expert_gap_scale))
            for p in range(3):
                for name, price in zip(sequence.EXPORTED_CALLS, (200., 300., 150.)):
                    rows.append(dict(geometry=geometry, case=case.key, **{"pass": p}, call=name,
                        spin_scale=case.spin_scale, expert_gap_scale=case.expert_gap_scale,
                        cuda_graph=True, concurrent_dp_rails=8, timing_domain="decode_sequence_critical_rail",
                        median_us=price, mean_us=price, std_us=0., cv=0.))
                totals.append(dict(geometry=geometry, case=case.key, **{"pass": p},
                                   timed_us=50000., plain_us=50000., profiled_plain_us=50000., spin_only_us=20000.))
            if case.baseline:
                prices = dict(zip(sequence.EXPORTED_CALLS, (200., 300., 150.)))
                for replay in range(5):
                    profiles.append(dict(geometry=geometry, case=case.key, replay=replay, kernel_errors=[],
                        timestamp_domain="absolute_kineto_ns_to_us",
                        statistics={"p1": {"raw": prices}, "native": {"raw": prices}}))
        policies = [{"tp": "flashinfer_trtllm", "dp": "nccl"}] * (dp * 8)
        digest = "registry/step5@sha256:" + "a" * 64
        reference[geometry] = dict(image=digest, communicator_selection=policies)
        receipts[geometry] = dict(image=digest)
        numerical = {c["case"]: dict(passed=True, per_rank=[dict(passed=True, calls={name: True for name in (*sequence.EXPORTED_CALLS, "embedding_all_reduce", "logits_all_gather")})] * (dp * 8))
                     for c in cases if c["geometry"] == geometry}
        checks[geometry] = dict(preflight=dict(passed=True, per_rank=[sequence.validate_preflight(preflight_readings())] * (dp * 8)),
                                numerical=numerical, runtime=dict(communicator_selection=policies))
    return dict(rows=rows, totals=totals, profiles=profiles, checks=checks, cases=cases,
                runtime_reference=reference, image_receipts=receipts)


def test_all_gates_accept_complete_stable_evidence():
    result = admission.admission_gates(**gate_fixture())
    assert result["admitted"]
    assert set(result["gates"]) == {f"A{i}" for i in range(1, 8)}
    assert result["sensitivity"] == 0


def test_a5_rejects_equal_total_changed_bf16_dispatch_counterexample():
    fixture = gate_fixture()
    target = next(c for c in fixture["cases"] if c["geometry"] == "dp4" and c["width"] == 16
                  and c["spin_scale"] == c["expert_gap_scale"] == 1)
    # Review F001: each of 3 BF16 intervals gains 100 us; TP waiting loses
    # 300 us; 50-ms timed/plain totals and CV remain exactly unchanged.
    for row in fixture["rows"]:
        if row["geometry"] == "dp4" and row["case"].startswith("graph_decode_b16:") and row["call"] == sequence.BF16_DISPATCH:
            row["median_us"] = row["mean_us"] = 400.
    result = admission.admission_gates(**fixture)
    assert not result["admitted"]
    assert not result["gates"]["A5"]["passed"]
    assert result["gates"]["A1"]["passed"]
    assert result["gates"]["A2"]["passed"]
    assert result["gates"]["A6"]["passed"]
    assert result["gates"]["A7"]["passed"]


def test_a7_rejects_low_cv_rows_with_schedule_sensitivity():
    fixture = gate_fixture()
    for row in fixture["rows"]:
        if row["geometry"] == "dp2" and row["spin_scale"] == 2 and row["call"] == sequence.COMBINE:
            row["median_us"] = row["mean_us"] = 195.
    result = admission.admission_gates(**fixture)
    assert not result["admitted"]
    assert result["gates"]["A1"]["passed"]
    assert not result["gates"]["A7"]["passed"]
    assert result["sensitivity"] == pytest.approx(.3)


@pytest.mark.parametrize("gate,mutation", [
    ("A1", "cv"), ("A1", "missing_pass"), ("A1", "duplicate_row"),
    ("A2", "whole_graph"), ("A2", "profile_perturbation"),
    ("A3", "kernel_identity"), ("A3", "missing_profile"), ("A3", "relative_clock"),
    ("A4", "image"), ("A4", "communicator"), ("A4", "stale_events"), ("A4", "numerical"),
    ("A6", "rule_bound"), ("A7", "missing_variant"),
])
def test_missing_or_out_of_budget_evidence_fails_its_gate(gate, mutation):
    fixture = gate_fixture()
    if mutation == "cv":
        fixture["rows"][0].update(cv=.06, std_us=12.)
    elif mutation == "missing_pass":
        fixture["rows"].pop(0)
    elif mutation == "duplicate_row":
        fixture["rows"].append(deepcopy(fixture["rows"][0]))
    elif mutation == "whole_graph":
        fixture["totals"][0]["timed_us"] = 52000.
    elif mutation == "profile_perturbation":
        fixture["totals"][0]["profiled_plain_us"] = 52000.
    elif mutation == "kernel_identity":
        fixture["profiles"][0]["kernel_errors"] = [dict(counts={})]
    elif mutation == "missing_profile":
        fixture["profiles"].pop(0)
    elif mutation == "relative_clock":
        fixture["profiles"][0]["timestamp_domain"] = "rank_local"
    elif mutation == "image":
        fixture["image_receipts"]["dp4"]["image"] = "registry/step5@sha256:" + "b" * 64
    elif mutation == "communicator":
        fixture["runtime_reference"]["dp4"]["communicator_selection"] = []
    elif mutation == "stale_events":
        fixture["checks"]["dp4"]["preflight"]["per_rank"][0]["readings"][1].update(e0_us=203., e1_us=703.)
    elif mutation == "numerical":
        fixture["checks"]["dp4"]["numerical"][fixture["cases"][11]["case"]]["passed"] = False
    elif mutation == "rule_bound":
        p = fixture["profiles"][0]
        p["statistics"]["native"] = {"raw": {**p["statistics"]["native"]["raw"], sequence.COMBINE: 130.}}
        for row in fixture["profiles"]:
            if row["case"] == p["case"] and row["geometry"] == p["geometry"]:
                row["statistics"]["native"] = p["statistics"]["native"]
    else:
        fixture["cases"] = [c for c in fixture["cases"] if not (c["geometry"] == "dp4" and c["spin_scale"] == .5)]
    result = admission.admission_gates(**fixture)
    assert not result["admitted"]
    assert not result["gates"][gate]["passed"], result


@pytest.mark.parametrize("dp", [2, 4])
def test_candidate_replaces_all_pooled_keys_preserving_tp_and_eager_curves(tmp_path, dp):
    base_path = job_summary(tmp_path, dp)
    base = admission.read_csv(base_path)
    sequence_rows = []
    for width in sequence.WIDTHS:
        case, model, parallel, calls = make_case(dp, width)
        for p in range(3):
            for name in sequence.EXPORTED_CALLS:
                call = next(c for c in calls if c.name == name)
                payload = call_bytes(call, parallel, 0)
                sequence_rows.append(dict(scenario=case.scenario.name, case=case.key, call=name,
                    op=call.op, group=call.group, group_size=dp, cuda_graph=True,
                    tokens_per_dp_rank="/".join(map(str, case.scenario.tokens_per_dp_rank)),
                    max_input_bytes=payload[0], max_output_bytes=payload[1],
                    median_us=1000. + width + sequence.EXPORTED_CALLS.index(name),
                    **{"pass": p}, spin_scale=1., expert_gap_scale=1., concurrent_dp_rails=8,
                    source=call.source, timing_domain="decode_sequence_critical_rail", cv=0.))
    candidate, changes = admission.build_candidate(base, sequence_rows)
    assert changes["dropped_rows"] == 72
    assert changes["appended_rows"] == 63
    assert changes["dropped_scenarios"]["graph_idle_b8"] == 9
    assert all(r["op"] == "reduce_scatterv" and "entrypoint=reduce_scatterv_into_output" in r["source"]
               for r in candidate if r.get("timing_domain") == "decode_sequence_critical_rail" and r["call"] == sequence.COMBINE)
    untouched = [r for r in base if r["group"] == "tp" or r["cuda_graph"] == "False"]
    assert all(r in candidate for r in untouched)
    path = tmp_path / "summary.csv"
    write_csv(path, candidate)
    stage_existing_test_files(
        [path],
        producer_family="step5_decode_sequence",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
        device_sku="h200",
    )
    original = MeasuredCCBackend(MeasuredCCBackendConfig(summary_csv_path=str(base_path),
                                                         collective_scaling_factors={}),
                                 ClusterType.DECODE, "h200", "h200_dgx", dp * 8)
    measured = MeasuredCCBackend(MeasuredCCBackendConfig(summary_csv_path=str(path),
                                                         collective_scaling_factors={}),
                                 ClusterType.DECODE, "h200", "h200_dgx", dp * 8)
    assert measured._curves == original._curves
    assert {k: v for k, v in measured._dp_curves.items() if not k[4]} == {
        k: v for k, v in original._dp_curves.items() if not k[4]}
    for row in sequence_rows:
        point = admission.candidate_point(row)
        operation = "allgather" if row["op"] == "all_gatherv" else "reduce_scatter"
        value = measured.predict_dp_rows(operation, (int(row["tokens_per_dp_rank"].split("/")[0]),) * dp,
                                         point[3], True, "ATTN_DP")
        assert value == pytest.approx(row["median_us"] / 1000)
    assert len(changes["replaced_points"]) == 21
    assert sum(c["point_count"] >= 7 for c in measured.describe_curves() if c["key"][1] == "dp" and c["key"][4]) >= 3


def test_analyzer_cli_bad_evidence_writes_rejection_without_candidate(tmp_path, monkeypatch):
    reference = tmp_path / "reference.json"
    reference.write_text("{}")
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["analyzer", "analyze", "--job", f"dp4={tmp_path}",
        "--job", f"dp2={tmp_path}", "--runtime-reference", str(reference),
        "--image-receipt", f"dp4={receipt}", "--base-summary", f"dp4={tmp_path / 'base4.csv'}",
        "--base-summary", f"dp2={tmp_path / 'base2.csv'}", "--output-dir", str(output)])
    assert admission.main() == 1
    result = json.loads((output / "admission.json").read_text())
    assert not result["admitted"]
    assert "plan.json" in result["input_error"]
    assert not list(output.rglob("summary.csv"))


def synthetic_job(directory, dp, repeats=2, passes=1, profile_replays=2):
    """Small replay count, full real model/450-position/rank/width geometry."""
    from hashlib import sha256
    from frontier.profiling.collectives.vllm_forward_collectives import ModelShape, ServingParallelism, scenarios_from_grid
    from frontier.profiling.collectives.vllm_collective_benchmark import CollectiveRunner
    from tests.unit.test_decode_sequence import MODEL_PATH, TEMPLATE_PATH
    directory.mkdir()
    cfg = config(dp)
    cfg["output_dir"] = str(directory)
    model = ModelShape.from_hf_config(json.loads(MODEL_PATH.read_text()))
    parallel = ServingParallelism.from_engine(cfg["engine"])
    cases = sequence.sequence_cases(cfg, model, parallel, scenarios_from_grid(parallel, cfg["grid"]), directory / "benchmark.json")
    (directory / "plan.json").write_text(json.dumps(dict(config=cfg, decode_sequence_inputs=dict(
        template_sha256=sha256(TEMPLATE_PATH.read_bytes()).hexdigest(),
        model_config_sha256=sha256(MODEL_PATH.read_bytes()).hexdigest(), cases=[c.describe() for c in cases]))))
    runner = object.__new__(CollectiveRunner)
    runner.parallel, runner.instance = parallel, 0
    runner.groups = {"dp": SimpleNamespace(world_size=dp)}
    rows, totals, numerical, controls = [], [], {}, []
    raw = (directory / "sequence_measurements.jsonl").open("w")
    profiled = (directory / "sequence_profiled.jsonl").open("w")
    for case in cases:
        clock, layers, kernels = 0., [], []
        for position in case.positions:
            if position.op == sequence.DISPATCH_OP:
                layers.append(dict(ref=clock))
            gap = case.gap_us(position)
            if gap:
                kernels.append([clock, gap, "torch_cuda_sleep", "kernel"])
                clock += gap
            if position.op == sequence.TP_OP:
                name, duration = "allreduce_fusion_kernel_oneshot_lamport", 7.
            elif position.op == sequence.DISPATCH_OP:
                name, duration = "ncclDevKernel_AllGather_RING_LL", 200. if position.call.name == sequence.FP8_DISPATCH else 300.
                layers[-1]["a0"] = clock
            elif position.op == sequence.COMBINE_OP:
                name, duration = "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL", 150.
                layers[-1]["r0"] = clock
            else:
                name, duration = "ncclDevKernel_AllGather_RING_LL", 7.
            kernels.append([clock, duration, name, "kernel"])
            clock += duration
            if position.op == sequence.DISPATCH_OP:
                layers[-1]["a1"] = clock
            elif position.op == sequence.COMBINE_OP:
                layers[-1]["r1"] = clock
            elif position.op == sequence.TP_OP and layers and "r1" in layers[-1] and "t1" not in layers[-1]:
                layers[-1]["t1"] = clock
        ranks = [dict(rank=r, outer_us=clock, layers=layers, queue_held=True) for r in range(parallel.world_size)]
        statistics = sequence.replay_statistics(ranks, case.layer_dispatch, tp_size=8, dp_size=dp)
        exports = [dict(dp=r // 8, tp=r % 8, steps=[dict(ts=1000000., context=False, decode=case.scenario.tokens_per_dp_rank[0],
            kernels=[[start + 1000000., duration, name, cat] for start, duration, name, cat in kernels])]) for r in range(parallel.world_size)]
        profiled_outer = max(k[0] + k[1] for k in exports[0]["steps"][0]["kernels"]) - 1000000.
        for p in range(passes):
            for variant in ("timed", "plain", "spin_only"):
                for replay in range(repeats):
                    measured_ranks = ranks if variant == "timed" else [dict(rank=r,
                        outer_us=clock if variant == "plain" else case.describe()["gap_total_us"], layers=[], queue_held=True)
                        for r in range(parallel.world_size)]
                    raw.write(json.dumps(dict(case=case.key, **{"pass": p}, variant=variant, replay=replay, ranks=measured_ranks)) + "\n")
            for name in sequence.EXPORTED_CALLS:
                call = next(pos.call for pos in case.positions if pos.call.name == name)
                receipt = runner.call_record(case.scenario, call,
                    [{"bytes": call_bytes(call, parallel, r)} for r in range(parallel.world_size)])
                row = sequence.sequence_summary(receipt, [statistics["calls"][name]] * repeats, case, p, [])
                rows.append(row)
                if case.baseline:
                    controls.append(row)
            totals.append(dict(case=case.key, scenario=case.scenario.name, **{"pass": p},
                spin_scale=case.spin_scale, expert_gap_scale=case.expert_gap_scale,
                timed_us=clock, plain_us=clock, spin_only_us=case.describe()["gap_total_us"],
                profiled_plain_us=profiled_outer if case.baseline else "",
                event_attributed_dp_us=sum(sequence.CALL_COUNTS[n] * statistics["calls"][n] for n in sequence.EXPORTED_CALLS)))
        if case.baseline:
            for replay in range(profile_replays):
                profiled.write(json.dumps(dict(case=case.key, **{"pass": passes - 1}, replay=replay,
                    timestamp_domain="absolute_kineto_ns_to_us", exports=exports)) + "\n")
        numerical[case.key] = dict(passed=True, per_rank=[dict(passed=True, calls={n: True for n in (
            *sequence.EXPORTED_CALLS, "embedding_all_reduce", "logits_all_gather")})] * parallel.world_size)
    raw.close()
    profiled.close()
    write_csv(directory / "sequence_summary.csv", rows)
    write_csv(directory / "sequence_totals.csv", totals)
    write_csv(directory / "summary.csv", controls)
    policies = [{"tp": "flashinfer_trtllm", "dp": "nccl"}] * parallel.world_size
    (directory / "sequence_checks.json").write_text(json.dumps(dict(
        numerical=numerical, preflight=dict(passed=True, per_rank=[sequence.validate_preflight(preflight_readings())] * parallel.world_size),
        runtime=dict(communicator_selection=policies))))
    return policies


def test_postrun_analyzer_reads_real_geometry_outputs_and_builds_both_candidates(tmp_path, monkeypatch):
    # Reduce only replay counts in this file-boundary test. Separate gate tests
    # verify the unmodified 30-replay/3-pass/5-profile coverage requirements.
    monkeypatch.setattr(admission, "PASSES", 1)
    monkeypatch.setattr(admission, "MEASURED_REPLAYS", 2)
    monkeypatch.setattr(admission, "PROFILE_REPLAYS", 2)
    jobs, refs, receipts = {}, {}, {}
    digest = "registry/step5@sha256:" + "a" * 64
    for dp in (2, 4):
        geometry = f"dp{dp}"
        jobs[geometry] = tmp_path / geometry
        policies = synthetic_job(jobs[geometry], dp)
        refs[geometry] = dict(image=digest, communicator_selection=policies)
        receipts[geometry] = dict(image=digest)
    result, rows, profiles = admission.analyze_jobs(jobs, refs, receipts)
    assert result["admitted"], result
    assert len(profiles) == 28
    assert len(result["same_allocation_control"]) == 42
    assert len(result["reconciliation"]) == 22
    for dp in (2, 4):
        geometry = f"dp{dp}"
        base = job_summary(tmp_path, dp)
        candidate, _ = admission.build_candidate(admission.read_csv(base), rows[geometry])
        candidate_dir = tmp_path / f"candidate_{geometry}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        candidate_path = candidate_dir / f"candidate_{geometry}.csv"
        write_csv(candidate_path, candidate)
        stage_existing_test_files(
            [candidate_path],
            producer_family="step5_decode_sequence",
            measurement_family="CUDA_EVENT",
            vllm_version_label="step-5-preview",
            device_sku="h200",
        )
        checks = admission.candidate_backend_checks(base, candidate_path, rows[geometry], geometry)
        assert checks["passed"]
        assert len(checks["exact_lookups"]) == 21
        assert checks["fixed_width_delta"]["width"] == (16 if dp == 4 else 32)
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps(refs))
    output = tmp_path / "admitted_output"
    command = ["analyzer", "analyze", "--runtime-reference", str(reference_path), "--output-dir", str(output)]
    for geometry, directory in jobs.items():
        receipt = tmp_path / f"{geometry}_image.json"
        receipt.write_text(json.dumps(receipts[geometry]))
        command.extend(["--job", f"{geometry}={directory}", "--image-receipt", f"{geometry}={receipt}",
            "--base-summary", f"{geometry}={job_summary(tmp_path, int(geometry[2:]))}"])
    monkeypatch.setattr("sys.argv", command)
    assert admission.main() == 0
    assert json.loads((output / "admission.json").read_text())["admitted"]
    assert (output / "dp2/summary.csv").exists() and (output / "dp4/summary.csv").exists()
    assert (output / "sequence_profiled_analysis.jsonl").exists()
    # Tampering with a whole-graph field cannot circumvent A2: the reader first
    # verifies it against the measured absolute kernel exports.
    totals_path = jobs["dp4"] / "sequence_totals.csv"
    totals = admission.read_csv(totals_path)
    totals[0]["profiled_plain_us"] = float(totals[0]["profiled_plain_us"]) * 1.1
    write_csv(totals_path, totals)
    with pytest.raises(ValueError, match="Profiled totals"):
        admission.analyze_jobs(jobs, refs, receipts)


def test_a2_profile_comparison_is_per_case_across_passes():
    fixture = gate_fixture()
    key = (fixture["totals"][0]["geometry"], fixture["totals"][0]["case"])
    for row in fixture["totals"]:
        if (row["geometry"], row["case"]) == key:
            row["plain_us"] = row["timed_us"] = (48000., 50000., 52000.)[row["pass"]]
    result = admission.admission_gates(**fixture, plain_totals={key: 50000.})
    assert result["admitted"]
    comparisons = [c for c in result["gates"]["A2"]["comparisons"]
                   if c["identity"] == str(key) + " profiled/plain"]
    assert len(comparisons) == 1
    assert comparisons[0]["absolute_relative_error"] == 0

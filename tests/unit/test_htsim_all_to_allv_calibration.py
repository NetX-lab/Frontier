"""D120 B: reconcile both runs before fitting, then use the frozen profile on held-out sizes."""
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from frontier.profiling.collectives.all_to_allv import fingerprint
from tests.comparison.calibration import htsim_all_to_allv as calibration
from tests.unit.test_all_to_allv_benchmark import job_for, synthetic_run


def dump(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    jobs = {}
    for n in (16, 32):
        job = job_for(n)
        worker_output = Path(job["output_dir"])
        job["output_dir"] = str(tmp_path / job["run_id"])
        jobs[n] = job
        def times(scenario, sweep):
            return {"uniform_b131072": (90, 100, 110),  # max/min exactly 1.10/0.90
                    "heavy_pair_b262144": (100, 100, 150),
                    "routing_b8264": (100, 100, 120)}.get(scenario, (100,) * 3)[sweep]
        directory = synthetic_run(job, monkeypatch, times=times)
        # Downloaded receipts keep the worker path while the CLI reads the local copy.
        plan = directory / "plan.json"
        receipt = calibration.load(plan)
        receipt["config"]["output_dir"] = str(worker_output / "clean")
        dump(plan, receipt)
    return jobs


def phase(jobs, monkeypatch, out, phase, *args, code=0):
    monkeypatch.setattr(sys, "argv", ["calibrate", phase, "--ep16", jobs[16]["output_dir"], "--ep32",
        jobs[32]["output_dir"], "--output-dir", str(out), *map(str, args)])
    assert calibration.main() == code
    path = out / ("declaration.json" if phase == "declare" and code == 0 else "report.json")
    return json.loads(path.read_text())


def test_declare_fit_freeze_and_held_out_with_traced_and_unpriced_controls(campaign, tmp_path, monkeypatch):
    declaration = phase(campaign, monkeypatch, tmp_path / "before", "declare")
    assert declaration["clean_rows"] == 108
    exception, = declaration["median_exceptions"].values()
    assert (exception["min_us"], exception["median_us"], exception["max_us"]) == (100, 100, 150)
    assert exception["rows"] == [[campaign[32]["run_id"], "heavy_pair_b262144", "ep_all_to_allv", i] for i in range(3)]
    clean = Path(campaign[16]["output_dir"]) / "clean"
    matrices = {c["scenario"]: c["matrix"] for c in calibration.load(clean / "case_manifest.json")["cases"]}
    candidate = {"name": "candidate", "hardware": {"network": {"mtu": 4096}}}
    calls = []
    def price(n, matrix):
        calls.append((n, fingerprint(matrix)))
        if matrix == matrices["uniform_b131072"]:
            return 0.099
        if matrix == matrices["routing_b8264"]:
            return 0.1
        return 0.110
    monkeypatch.setattr(calibration, "htsim", lambda profile, directory: (candidate, price))
    args = ("--declaration", tmp_path / "before/declaration.json", "--profile", "candidate")
    fit = phase(campaign, monkeypatch, tmp_path / "fit", "fit", *args)
    assert fit["verdict"] == "pass" and len(calls) == len(fit["rows"]) == 45
    for n, sizes in [(16, {131072, 50397184}), (32, {262144, 50528256, 151060480})]:
        assert {r["nominal_bytes"] for r in fit["rows"] if r["ep"] == n} == sizes
    outlier, = (r for r in fit["rows"] if r["last_entry_median_us"] == 150)
    assert outlier["used_median"] and outlier["predicted_us"] == 110 and outlier["absolute_error_us"] == 40
    assert outlier["relative_error"] == pytest.approx(40 / 150) and outlier["gate_relative_error"] == 0.1
    assert all(r["relative_error"] <= 0.1 for r in fit["rows"] if not r["used_median"])
    held_args = (*args, "--fit-report", tmp_path / "fit/report.json")
    held = phase(campaign, monkeypatch, tmp_path / "held", "held-out", *held_args, code=1)
    assert len(calls) == 108 and len(held["rows"]) == 63
    assert not {(r["ep"], r["nominal_bytes"]) for r in held["rows"]} & {(r["ep"], r["nominal_bytes"]) for r in fit["rows"]}
    miss, = (r for r in held["rows"] if r["verdict"] == "block")
    assert (miss["scenario"], miss["sweep"], miss["last_entry_median_us"]) == ("routing_b8264", 2, 120)
    assert not miss["used_median"] and held["operation_verdict"] == "block"

    for job in campaign.values():
        synthetic_run(job, monkeypatch, times=lambda s, p: 10**12, regime="tuning")
    same_decl = phase(campaign, monkeypatch, tmp_path / "after", "declare")
    assert same_decl == declaration
    assert phase(campaign, monkeypatch, tmp_path / "after-fit", "fit", *args) == fit
    assert phase(campaign, monkeypatch, tmp_path / "after-held", "held-out", *held_args, code=1) == held

    candidate["hardware"]["network"]["mtu"] = 9000
    count = len(calls)
    refused = phase(campaign, monkeypatch, tmp_path / "changed-profile", "held-out", *held_args, code=1)
    assert "frozen profile" in refused["reason"] and len(calls) == count

    def no_price(n, matrix):
        if matrix == matrices["uniform_b131072"]:
            raise ValueError("missing physical price")
        return price(n, matrix)
    monkeypatch.setattr(calibration, "htsim", lambda *_: (candidate, no_price))
    blocked = phase(campaign, monkeypatch, tmp_path / "unpriced", "fit", *args, code=1)
    missing = [r for r in blocked["rows"] if r["predicted_us"] is None]
    assert len(missing) == 3 and all("missing physical price" in r["reason"] for r in missing)
    before_unpriced_held = len(calls)
    held = phase(campaign, monkeypatch, tmp_path / "unpriced-held", "held-out", *args,
                 "--fit-report", tmp_path / "unpriced/report.json", code=1)
    assert len(calls) == before_unpriced_held
    assert held["verdict"] == "block" and "Unpriced fit row" in held["reason"]
    assert "uniform_b131072" in held["reason"] and "missing physical price" in held["reason"]
    assert "rows" not in held

    monkeypatch.setattr(calibration, "htsim", lambda *_: (
        candidate, lambda n, matrix: 0.095 if matrix == matrices["uniform_b131072"] else price(n, matrix)))
    priced_block = phase(campaign, monkeypatch, tmp_path / "priced-block", "fit", *args, code=1)
    assert priced_block["verdict"] == "block" and all(r["predicted_ms"] is not None for r in priced_block["rows"])
    held_diag = phase(campaign, monkeypatch, tmp_path / "priced-block-held", "held-out", *args,
                      "--fit-report", tmp_path / "priced-block/report.json", code=1)
    assert held_diag["fit_verdict"] == held_diag["operation_verdict"] == "block" and len(held_diag["rows"]) == 63


@pytest.mark.parametrize("defect", ["summary row", "matrix", "clean timing", "rank timing", "placement", "null host",
                                    "blank host", "wrong device", "tuning in clean", "mixed native calls"])
def test_required_clean_evidence_blocks_before_any_prediction(campaign, tmp_path, monkeypatch, defect):
    job = campaign[32]
    directory = Path(job["output_dir"]) / "clean"
    if defect == "summary row":
        path = directory / "summary.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows[1:])
        message = "summary rows"
    elif defect == "matrix":
        path = directory / "case_manifest.json"
        manifest = calibration.load(path)
        heavy = next(c for c in manifest["cases"] if c["family"] == "heavy_pair")
        heavy["matrix"][0][9], heavy["matrix"][0][8] = heavy["matrix"][0][8], 0
        heavy["column_bytes"] = list(map(sum, zip(*heavy["matrix"])))
        dump(path, manifest)
        message = "expected matrices"
    elif defect == "wrong device":
        path = directory / "plan.json"
        receipt = calibration.load(path)
        receipt["runtime"]["ep_device_names"][8] = "NVIDIA H100"
        dump(path, receipt)
        message = "expected an H200"
    elif defect in ("placement", "null host", "blank host"):
        path = directory / "plan.json"
        receipt = calibration.load(path)
        hosts = receipt["runtime"]["hosts"]
        if defect == "placement":
            hosts[0], hosts[8] = hosts[8], hosts[0]
        else:
            hosts[:8] = [None if defect == "null host" else "   "] * 8
        dump(path, receipt)
        message = "placement"
    else:
        synthetic_run(job, monkeypatch, times=lambda s, p: 10**12, regime="tuning")
        path = directory / "measurements.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if defect == "clean timing":
            records.pop()
            message = "Missing or unexpected All-to-Allv measurements"
        elif defect == "rank timing":
            records[0]["per_rank_call_us"][-1].pop()
            message = "Incomplete per_rank_call_us"
        elif defect == "mixed native calls":
            changed, = (r for r in records if r["scenario"] == "heavy_pair_b262144" and r["pass"] == 2)
            assert changed["per_rank_call_us"][0][0] == 150
            changed.update(dtypes=["bfloat16"], source="other source")
            message = "signature"
        else:
            records[0]["tuning_log_span"] = {}
            message = "Tuning record in clean sweep"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(calibration, "htsim", lambda *_: pytest.fail("Must reconcile before pricing"))
    result = phase(campaign, monkeypatch, tmp_path / "blocked", "fit",
                   "--declaration", tmp_path / "unused.json", "--profile", "candidate", code=1)
    assert result["operation"] == "all_to_allv" and result["verdict"] == "block" and message in result["reason"]


@pytest.mark.parametrize("rank", [0, 7])
def test_wrong_rank_logging_is_collected_then_refused_offline(tmp_path, monkeypatch, rank):
    job = dict(job_for(32), output_dir=str(tmp_path))
    directory = synthetic_run(job, monkeypatch, rank_logging={rank: {"NCCL_DEBUG_SUBSYS": "TUNING"}})
    logging = calibration.load(directory / "plan.json")["runtime"]["ep_nccl_logging"]
    assert len(logging) == 32 and logging[rank] == {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "TUNING"}
    assert len((directory / "summary.csv").read_text().splitlines()) == 64
    with pytest.raises(ValueError, match=f"rank {rank} does not have clean NCCL logging"):
        calibration.read_run(job, tmp_path)


def test_auxiliary_samples_block_before_reduction_and_cli_reports_rank(campaign, tmp_path, monkeypatch):
    path = Path(campaign[32]["output_dir"]) / "clean/measurements.jsonl"
    first, rest = path.read_text().split("\n", 1)
    monkeypatch.setattr(calibration, "htsim", lambda *_: pytest.fail("Must reject the cell before pricing"))
    bad_cells = [("per_rank_launch_call_us", v) for v in (-1, float("nan"), float("inf"), None, False, -10**400, 10**400)]
    bad_cells += [("per_rank_call_us", v) for v in (-10**400, 10**400)]
    bad_cells += [("per_rank_queue_held", v) for v in (None, 0, "false")]
    for i, (column, value) in enumerate(bad_cells):
        record = json.loads(first)
        record[column][7][3] = value
        path.write_text(json.dumps(record) + "\n" + rest)
        out = tmp_path / f"blocked{i}"
        result = phase(campaign, monkeypatch, out, "fit", "--declaration", tmp_path / "unused.json",
                       "--profile", "candidate", code=1)
        for field in (column, record["scenario"], f"sweep {record['pass']}", "rank 7"):
            assert field in result["reason"]
        if column == "per_rank_launch_call_us" and value in (None, -10**400, 10**400):
            cli_dir = tmp_path / f"cli_{i}"
            command = [sys.executable, "-B", "-m", calibration.__name__, *sys.argv[1:]]
            command[command.index("--output-dir") + 1] = str(cli_dir)
            completed = subprocess.run(command, capture_output=True, text=True)
            assert completed.returncode == 1 and "Traceback" not in completed.stderr, completed.stderr
            assert calibration.load(cli_dir / "report.json") == result
            decl_dir = tmp_path / f"cli_decl_{i}"
            decl_cmd = [sys.executable, "-B", "-m", calibration.__name__, "declare",
                        "--ep16", campaign[16]["output_dir"], "--ep32", campaign[32]["output_dir"],
                        "--output-dir", str(decl_dir)]
            decl_done = subprocess.run(decl_cmd, capture_output=True, text=True)
            assert decl_done.returncode == 1 and "Traceback" not in decl_done.stderr, decl_done.stderr
            decl_report = calibration.load(decl_dir / "report.json")
            assert decl_report["verdict"] == "block" and decl_report["phase"] == "declare"
            for field in (column, record["scenario"], f"sweep {record['pass']}", "rank 7"):
                assert field in decl_report["reason"]


def test_held_out_reconciles_stored_fit_rows_before_first_price(campaign, tmp_path, monkeypatch):
    phase(campaign, monkeypatch, tmp_path / "decl", "declare")
    args = ("--declaration", tmp_path / "decl/declaration.json", "--profile", "candidate")
    cases = calibration.load(Path(campaign[16]["output_dir"]) / "clean/case_manifest.json")["cases"]
    uniform = next(c["matrix"] for c in cases if c["scenario"] == "uniform_b131072")
    monkeypatch.setattr(calibration, "htsim", lambda *_: (
        {"name": "candidate"}, lambda n, matrix: .099 if matrix == uniform else .110))
    fit = phase(campaign, monkeypatch, tmp_path / "fit", "fit", *args)
    assert fit["verdict"] == "pass"
    held = phase(campaign, monkeypatch, tmp_path / "held", "held-out", *args, "--fit-report", tmp_path / "fit/report.json")
    assert held["fit_verdict"] == held["operation_verdict"] == "pass" and len(held["rows"]) == 63
    monkeypatch.setattr(calibration, "htsim", lambda *_: (
        {"name": "candidate"}, lambda *_: pytest.fail("No held-out price before fit reconciliation")))
    for i, (alter, reason) in enumerate([
        (lambda f: f.pop("rows"), "Missing fit rows"),
        (lambda f: f["rows"].pop(), "Missing fit rows"),
        (lambda f: f["rows"].append(f["rows"][0]), "Duplicate or unexpected fit row"),
        (lambda f: f["rows"][0].update(last_entry_median_us=42), "Fit row conflicts"),
        (lambda f: f["rows"][0].update(gate_target_us=42), "Fit row conflicts"),
        (lambda f: f["rows"][0].update(verdict="block"), "Fit row conflicts"),
        (lambda f: f["rows"][0].update(predicted_us=0.1), "Fit row conflicts"),
        (lambda f: f["rows"][0].update(predicted_ms=False), "Invalid predicted"),
        (lambda f: f["rows"][0].update(predicted_ms=float("nan")), "Invalid predicted"),
        (lambda f: f["rows"][0].update(predicted_ms=None), "needs a reason"),
        (lambda f: f["rows"][0].update(predicted_ms=None, predicted_us=None, reason="unpriced: lost", absolute_error_us=None,
                                        relative_error=None, gate_relative_error=None, verdict="block"),
         "Fit verdict conflicts with its rows"),
    ]):
        changed = deepcopy(fit)
        alter(changed)
        path = tmp_path / "saved-fit.json"
        dump(path, changed)
        result = phase(campaign, monkeypatch, tmp_path / f"held{i}", "held-out", *args, "--fit-report", path, code=1)
        assert result["verdict"] == "block" and reason in result["reason"]


def test_mixed_fit_prices_for_one_physical_call_block_before_held_out(campaign, tmp_path, monkeypatch):
    phase(campaign, monkeypatch, tmp_path / "decl", "declare")
    args = ("--declaration", tmp_path / "decl/declaration.json", "--profile", "candidate")
    cases = calibration.load(Path(campaign[16]["output_dir"]) / "clean/case_manifest.json")["cases"]
    uniform = next(c["matrix"] for c in cases if c["scenario"] == "uniform_b131072")
    # uniform_b131072 measures 90/100/110 us; 95 us and 105 us each fail fit on their own.
    monkeypatch.setattr(calibration, "htsim", lambda *_: (
        {"name": "candidate"}, lambda n, matrix: 0.095 if matrix == uniform else 0.110))
    fit_a = phase(campaign, monkeypatch, tmp_path / "fit_a", "fit", *args, code=1)
    assert fit_a["verdict"] == "block"
    monkeypatch.setattr(calibration, "htsim", lambda *_: (
        {"name": "candidate"}, lambda n, matrix: 0.105 if matrix == uniform else 0.110))
    fit_b = phase(campaign, monkeypatch, tmp_path / "fit_b", "fit", *args, code=1)
    assert fit_b["verdict"] == "block"
    mixed = deepcopy(fit_a)
    sweep2_b, = (r for r in fit_b["rows"] if r["scenario"] == "uniform_b131072" and r["sweep"] == 2)
    idx = next(i for i, r in enumerate(mixed["rows"]) if r["scenario"] == "uniform_b131072" and r["sweep"] == 2)
    mixed["rows"][idx] = deepcopy(sweep2_b)
    mixed["verdict"] = "pass"
    assert all(r["verdict"] == "pass" for r in mixed["rows"])
    mixed_path = tmp_path / "mixed-fit.json"
    dump(mixed_path, mixed)
    monkeypatch.setattr(calibration, "htsim", lambda *_: (
        {"name": "candidate"}, lambda *_: pytest.fail("No held-out price before fit reconciliation")))
    result = phase(campaign, monkeypatch, tmp_path / "held_mixed", "held-out", *args,
                   "--fit-report", mixed_path, code=1)
    assert result["verdict"] == "block" and "Conflicting fit prices" in result["reason"]


def test_summary_std_us_allows_one_ulp_and_rejects_other_changes(tmp_path, monkeypatch):
    # Direct helper checks for strict adjacent-float std_us tolerance vs rejections, including at a power of two.
    base = 105.24242957488181
    up_one = math.nextafter(base, math.inf)
    down_one = math.nextafter(base, 0.0)
    up_two = math.nextafter(up_one, math.inf)
    pow2 = 1.0
    pow2_pred1 = math.nextafter(pow2, 0.0)
    pow2_pred2 = math.nextafter(pow2_pred1, 0.0)
    pow2_succ1 = math.nextafter(pow2, math.inf)
    pow2_succ2 = math.nextafter(pow2_succ1, math.inf)
    subnormal = math.nextafter(0.0, 1.0)
    for ok_a, ok_b in [
        (str(up_one), str(base)),
        (str(down_one), str(base)),
        (str(pow2_pred1), str(pow2)),
        (str(pow2), str(pow2_pred1)),
        (str(pow2_succ1), str(pow2)),
        (str(pow2), str(pow2_succ1)),
        ("0.0", "0.0"),
    ]:
        assert calibration._std_us_matches(ok_a, ok_b), (ok_a, ok_b)
    for bad_raw, bad_exp in [
        (str(up_two), str(base)),
        (str(pow2_pred2), str(pow2)),
        (str(pow2), str(pow2_pred2)),
        (str(pow2_succ2), str(pow2)),
        (str(pow2), str(pow2_succ2)),
        (str(subnormal), "0.0"),
        ("0.0", str(subnormal)),
        ("-0.0", "0.0"),
        ("0.0", "-0.0"),
        (f"{base:.17f}", str(base)),
        (f"+{base}", str(base)),
        (f" {base}", str(base)),
        ("nan", str(base)),
        ("inf", str(base)),
        ("-1.0", "1.0"),
        ("", "0.0"),
    ]:
        assert not calibration._std_us_matches(bad_raw, bad_exp), (bad_raw, bad_exp)

    # End-to-end read_run checks at exact power-of-two std_us=1.0 and duplicate CSV headers.
    stock_job = job_for(16)
    run_root = tmp_path / "std-ulp"
    local_job = dict(stock_job, output_dir=str(run_root))
    directory = synthetic_run(local_job, monkeypatch, times=lambda sc, sw: 100.0)
    plan = directory / "plan.json"
    receipt = calibration.load(plan)
    receipt["config"]["output_dir"] = str(Path(stock_job["output_dir"]) / "clean")
    dump(plan, receipt)
    # Give row 0 alternating 99.0/101.0 us samples so std_us == 1.0 exactly, then rebuild summary.csv.
    mpath = directory / "measurements.jsonl"
    records = [json.loads(line) for line in mpath.read_text().splitlines()]
    records[0]["per_rank_call_us"] = [[99.0 if i % 2 == 0 else 101.0 for i in range(len(s))]
                                      for s in records[0]["per_rank_call_us"]]
    mpath.write_text("".join(json.dumps(r) + "\n" for r in records))
    from frontier.profiling.collectives.vllm_collective_benchmark import read_kernels, summary_rows
    rebuilt = list(summary_rows(records, read_kernels(directory)))
    spath = directory / "summary.csv"
    fieldnames = list(rebuilt[0])
    def write_summary(rows):
        with spath.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    write_summary(rebuilt)
    orig_std = float(rebuilt[0]["std_us"])
    assert orig_std == 1.0
    # 1st predecessor and 1st successor at power of two pass read_run.
    for adj in (math.nextafter(orig_std, 0.0), math.nextafter(orig_std, math.inf)):
        one_ulp_rows = deepcopy(rebuilt)
        one_ulp_rows[0]["std_us"] = adj
        write_summary(one_ulp_rows)
        assert len(calibration.read_run(stock_job, run_root)) == 45

    # 2nd predecessor/successor at power of two, non-canonical std_us, and 1 ULP on non-std_us columns fail.
    for mutate in [
        lambda r: r[0].update(std_us=math.nextafter(math.nextafter(orig_std, 0.0), 0.0)),
        lambda r: r[0].update(std_us=math.nextafter(math.nextafter(orig_std, math.inf), math.inf)),
        lambda r: r[0].update(std_us=f"{orig_std:.20f}"),
        lambda r: r[0].update(last_entry_median_us=math.nextafter(float(r[0]["last_entry_median_us"]), math.inf)),
        lambda r: r[0].update(mean_us=math.nextafter(float(r[0]["mean_us"]), math.inf)),
    ]:
        bad_rows = deepcopy(rebuilt)
        mutate(bad_rows)
        write_summary(bad_rows)
        with pytest.raises(ValueError, match="summary conflicts with raw timing"):
            calibration.read_run(stock_job, run_root)

    # Duplicate price headers (prepended or appended) fail before pricing; genuine 32-header CSV passes.
    write_summary(rebuilt)
    genuine_lines = spath.read_text().splitlines()
    for dup_lines in [
        ["last_entry_median_us," + genuine_lines[0], *("999999.0," + line for line in genuine_lines[1:])],
        [genuine_lines[0] + ",last_entry_median_us", *(line + ",999999.0" for line in genuine_lines[1:])],
    ]:
        spath.write_text("\n".join(dup_lines) + "\n")
        with pytest.raises(ValueError, match="duplicate or missing summary CSV headers"):
            calibration.read_run(stock_job, run_root)
    write_summary(rebuilt)
    assert len(calibration.read_run(stock_job, run_root)) == 45


def test_malformed_summary_csv_row_width_blocks_via_cli(campaign, tmp_path, monkeypatch):
    spath = Path(campaign[16]["output_dir"]) / "clean/summary.csv"
    original = spath.read_text()
    genuine_lines = original.splitlines()
    last_line_no = len(genuine_lines)
    with spath.open(newline="") as stream:
        genuine_rows = list(csv.DictReader(stream))
    assert any(v == "" for v in genuine_rows[-1].values())

    monkeypatch.setattr(calibration, "htsim", lambda *_: pytest.fail("No prediction on malformed summary CSV"))
    last_fields = next(csv.reader([genuine_lines[-1]]))
    from io import StringIO
    buf = StringIO()
    csv.writer(buf, lineterminator="").writerow(last_fields[:-1])
    mutations = [
        ("truncated_after_pass", last_fields[0]),
        ("missing_last_cell", buf.getvalue()),
        ("extra_trailing_cell", genuine_lines[-1] + ",extra"),
    ]
    for tag, bad_last in mutations:
        spath.write_text("\n".join([*genuine_lines[:-1], bad_last]) + "\n")
        res = phase(campaign, monkeypatch, tmp_path / f"fit_{tag}", "fit",
                    "--declaration", tmp_path / "unused.json", "--profile", "candidate", code=1)
        assert res["verdict"] == "block" and res["phase"] == "fit"
        assert "malformed summary CSV row width" in res["reason"]
        assert f"line {last_line_no}" in res["reason"]
        if tag == "truncated_after_pass":
            for phase_name, extra in [
                ("declare", []),
                ("fit", ["--declaration", str(tmp_path / "unused.json"), "--profile", "candidate"]),
            ]:
                cli_dir = tmp_path / f"cli_{tag}_{phase_name}"
                cmd = [sys.executable, "-B", "-m", calibration.__name__, phase_name,
                       "--ep16", campaign[16]["output_dir"], "--ep32", campaign[32]["output_dir"],
                       "--output-dir", str(cli_dir), *extra]
                completed = subprocess.run(cmd, capture_output=True, text=True)
                assert completed.returncode == 1 and "Traceback" not in completed.stderr, completed.stderr
                assert not (cli_dir / "htsim").exists()
                report = calibration.load(cli_dir / "report.json")
                assert report["verdict"] == "block" and report["phase"] == phase_name
                assert "malformed summary CSV row width" in report["reason"]
                assert f"line {last_line_no}" in report["reason"]

    # Genuine control with legitimate empty-string cells passes declare via CLI.
    spath.write_text(original)
    ok_dir = tmp_path / "cli_genuine_declare"
    ok_cmd = [sys.executable, "-B", "-m", calibration.__name__, "declare",
              "--ep16", campaign[16]["output_dir"], "--ep32", campaign[32]["output_dir"],
              "--output-dir", str(ok_dir)]
    ok_done = subprocess.run(ok_cmd, capture_output=True, text=True)
    assert ok_done.returncode == 0 and "Traceback" not in ok_done.stderr, ok_done.stderr
    assert calibration.load(ok_dir / "declaration.json")["clean_rows"] == 108


def test_fit_reconciliation_preserves_native_price_at_ten_percent_boundary():
    # Rounding the converted microseconds to a float first would put this price above the boundary.
    measured = 0.14285714285714285
    row = dict(run_id="r", scenario="s", call="c", sweep=0, ep=16, split="fit", matrix=[[0]],
               physical_call="p", last_entry_median_us=measured)
    declaration = {"median_exceptions": {}}
    report = calibration.evaluate([row], declaration, "fit", lambda *_: 0.00015714285714285713)
    assert report["verdict"] == "pass"
    assert calibration.reconcile_fit([row], declaration, json.loads(json.dumps(report)), {}) == "pass"


@pytest.mark.skipif(not (Path(__file__).resolve().parents[2] /
    "frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp").is_file(), reason="build htsim_ndp")
def test_price_adapter_sends_the_measured_pair_to_htsim_on_both_pods(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    profile, price = calibration.htsim("h200_rail", tmp_path)
    assert profile["name"] == "h200_rail" and set(profile["hardware"]) == {"16", "32"}
    for n, nbytes in ((16, 132000), (32, 263872)):
        matrix = [[0] * n for _ in range(n)]
        matrix[0][8] = nbytes
        assert price(n, matrix) > 0
        assert (tmp_path / f"ep{n}/monolithic/tm.cm").read_text().splitlines() == [
            f"Nodes {n}", "Connections 1", "Triggers 0", f"0->8 id 1 start 0 size {nbytes}"]

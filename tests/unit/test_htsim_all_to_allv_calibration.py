"""D120 B: reconcile both runs before fitting, then use the frozen profile on held-out sizes."""
import csv
import json
from pathlib import Path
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
        job["output_dir"] = str(tmp_path / job["run_id"])
        jobs[n] = job
        path = tmp_path / f"h200_ep{n}/run.json"
        path.parent.mkdir()
        dump(path, job)
        def times(scenario, sweep):
            return {"uniform_b131072": (90, 100, 110),  # max/min exactly 1.10/0.90
                    "heavy_pair_b131072": (100, 100, 150),
                    "routing_b8264": (100, 100, 120)}.get(scenario, (100,) * 3)[sweep]
        synthetic_run(job, monkeypatch, times=times)
    monkeypatch.setattr(calibration, "DEFINITIONS", tmp_path)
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
    assert exception["rows"] == [[campaign[16]["run_id"], "heavy_pair_b131072", "ep_all_to_allv", i] for i in range(3)]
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


@pytest.mark.parametrize("defect", ["summary row", "matrix", "clean timing", "rank timing", "placement", "wrong device", "tuning in clean"])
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
    elif defect == "placement":
        path = directory / "plan.json"
        receipt = calibration.load(path)
        hosts = receipt["runtime"]["hosts"]
        hosts[0], hosts[8] = hosts[8], hosts[0]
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
        else:
            records[0]["tuning_log_span"] = {}
            message = "Tuning record in clean sweep"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(calibration, "htsim", lambda *_: pytest.fail("Must reconcile before pricing"))
    result = phase(campaign, monkeypatch, tmp_path / "blocked", "declare", code=1)
    assert result["operation"] == "all_to_allv" and result["verdict"] == "block" and message in result["reason"]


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

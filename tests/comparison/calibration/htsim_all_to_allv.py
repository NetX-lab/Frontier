"""Evaluate one H200 scenario profile against the native eager EP exchange.

From the checkout root, supply the two downloaded worker output directories:

    python -m tests.comparison.calibration.htsim_all_to_allv declare --ep16 RUN16 --ep32 RUN32 --output-dir DECL
    python -m tests.comparison.calibration.htsim_all_to_allv fit --ep16 RUN16 --ep32 RUN32 --declaration DECL/declaration.json --profile h200_rail --output-dir FIT
    python -m tests.comparison.calibration.htsim_all_to_allv held-out --ep16 RUN16 --ep32 RUN32 --declaration DECL/declaration.json --fit-report FIT/report.json --profile h200_rail --output-dir TEST

Fit evaluates a candidate on the fit rows of both topologies. The selected fit
report freezes the named profile's resolved hardware for the held-out run.
Only the price regime is opened. Kernel profiling takes place after its sweeps.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
from statistics import median

from frontier.profiling.collectives.all_to_allv import (
    fingerprint, index_cases, validate_placement, validated_measurements,
)
from frontier.profiling.collectives.vllm_collective_benchmark import read_kernels, read_matrix_manifest, summary_rows
from tests.integration.dsv4_operator_costs.dispatch_arms.worker import VLLM_VERSION, pass_benchmark

DEFINITIONS = Path(__file__).resolve().parents[2] / "integration/dsv4_operator_costs/all_to_allv"
TARGET = Decimal("0.10")


def load(path):
    return json.loads(path.read_text())


def indexed_rows(rows):
    index = {}
    for row in rows:
        key = row["scenario"], row["call"], int(row["pass"])
        if key in index:
            raise ValueError(f"Duplicate summary row: {key}")
        index[key] = row
    return index


def _std_us_matches(raw, expected):
    if not isinstance(raw, str) or not isinstance(expected, str) or raw.startswith("-") or expected.startswith("-"):
        return False
    try:
        a, b = float(raw), float(expected)
    except (ValueError, OverflowError):
        return False
    if raw != str(a) or expected != str(b) or not (math.isfinite(a) and math.isfinite(b)) or a < 0.0 or b < 0.0:
        return False
    return a == b or (a > 0.0 and b > 0.0 and math.nextafter(a, b) == b)


def _summary_row_matches(row, reduced):
    expected = {key: "" if value is None else str(value) for key, value in reduced.items()}
    if row.keys() != expected.keys():
        return False
    for key, exp in expected.items():
        raw = row[key]
        if raw == exp:
            continue
        if key == "std_us" and _std_us_matches(raw, exp):
            continue
        return False
    return True


def read_run(job, root):
    prices = job["benchmark"]["prices"]
    regime = prices["regime"]
    stage, = (p for p in job["passes"] if p["name"] == regime)
    directory = root / regime
    receipt = load(directory / "plan.json")
    config, runtime = receipt["config"], receipt["runtime"]
    expected = pass_benchmark(job, stage, Path(job["output_dir"]) / regime)
    if (fingerprint(config) != fingerprint(expected) or regime != "clean" or config["record_tuning_spans"]
            or config["calls_per_repeat"] != 1
            or prices["sweeps"] != list(range(config["passes"]))):
        raise ValueError(f"{directory}: expected the run definition's clean sweep settings")
    if runtime["vllm"] != VLLM_VERSION.removeprefix("v"):
        raise ValueError(f"{directory}: not the untraced vLLM {VLLM_VERSION} timing regime")
    manifest = read_matrix_manifest(directory, expected)
    cases = index_cases(manifest["cases"])
    ranks = runtime["group_ranks"]["ep"]
    n = job["resources"]["replica"] * job["gpus_per_node"]
    if fingerprint(ranks) != fingerprint(list(range(n))):
        raise ValueError(f"{directory}: unexpected native EP ranks {ranks}")
    logging = runtime["ep_nccl_logging"]
    if not isinstance(logging, list) or len(logging) != n:
        raise ValueError(f"{directory}: expected NCCL logging settings for every EP rank")
    clean = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET,GRAPH"}
    for rank, env in enumerate(logging):
        if not isinstance(env, dict) or any(env.get(k) != v for k, v in clean.items()):
            raise ValueError(f"{directory}: EP rank {rank} does not have clean NCCL logging: {env}")
    env = runtime["nccl_environment"]
    if not isinstance(env, dict) or any(env.get(k) != v for k, v in clean.items()):
        raise ValueError(f"{directory}: rank zero's NCCL environment conflicts with its logging receipt")
    devices = runtime["ep_device_names"]
    if not isinstance(devices, list) or len(devices) != n or any(
            not isinstance(name, str) or "H200" not in name for name in devices):
        raise ValueError(f"{directory}: expected an H200 on every EP rank, observed {devices}")
    validate_placement(runtime["hosts"], ranks, manifest["gpus_per_node"])
    with (directory / "measurements.jsonl").open() as log:
        records = validated_measurements((json.loads(line) for line in log), manifest, config)
        raw = indexed_rows(summary_rows(records, read_kernels(directory)))
    with (directory / "summary.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{directory}: duplicate or missing summary CSV headers: {reader.fieldnames}")
        measured_rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{directory}: malformed summary CSV row width at line {reader.line_num}")
            measured_rows.append(row)
        measured = indexed_rows(measured_rows)
    if measured.keys() != raw.keys():
        raise ValueError(f"{directory}: missing or unexpected summary rows: {sorted(measured.keys() ^ raw.keys())}")
    sizes = defaultdict(set)
    for case in cases.values():
        sizes[case["family"]].add(case["nominal_bytes"])
    fit = {f: sorted(s)[1::2] for f, s in sizes.items()}
    rows = []
    for (scenario, call, sweep), row in sorted(measured.items()):
        reduced = raw[scenario, call, sweep]
        if not _summary_row_matches(row, reduced):
            raise ValueError(f"{directory}: summary conflicts with raw timing for {(scenario, call, sweep)}")
        us = Decimal(row["last_entry_median_us"])
        if not us.is_finite() or us <= 0:
            raise ValueError(f"{directory}: missing positive finite timing for {(scenario, call, sweep)}")
        case = cases[scenario, call]
        physical = fingerprint([runtime["vllm"], "h200_dgx", case["native_call"],
                                ranks, runtime["hosts"], devices, case["matrix"]])
        rows.append(dict(run_id=manifest["run_id"], scenario=scenario, call=call, sweep=sweep,
                         family=case["family"], nominal_bytes=case["nominal_bytes"], ep=n,
                         split="fit" if case["nominal_bytes"] in fit[case["family"]] else "held-out",
                         physical_call=physical, last_entry_median_us=float(us), matrix=case["matrix"]))
    return rows


def declare(rows):
    """List only incompatible observations of identical physical calls, before any prediction."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["physical_call"]].append(row)
    exceptions = {}
    for physical, group in groups.items():
        times = [Decimal(str(r["last_entry_median_us"])) for r in group]
        if max(times) * (1 - TARGET) > min(times) * (1 + TARGET):
            if len({r["split"] for r in group}) != 1:
                raise ValueError("Identical physical call spans fit and held-out payloads")
            first = group[0]
            exceptions[physical] = dict(ep=first["ep"], split=first["split"], matrix_sha256=fingerprint(first["matrix"]),
                                        median_us=float(median(times)), min_us=float(min(times)),
                                        max_us=float(max(times)), rows=[
                [r["run_id"], r["scenario"], r["call"], r["sweep"]] for r in group])
    return dict(clean_rows=len(rows), observations_sha256=fingerprint(rows), median_exceptions=exceptions)


def htsim(profile, output):
    from frontier.cc_backend.backends.collective_sim_cc_backend import CollectiveSimCCBackend
    from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig
    from frontier.types import ClusterType
    from tests.comparison.calibration.htsim_collective_error import pod_config

    backends, hardware = {}, {}
    for n in (16, 32):
        config = CollectiveSimCCBackendConfig(scenario_profile=profile, runner_out_dir=str(output / f"ep{n}"))
        backend = CollectiveSimCCBackend(pod_config(config, (8, n // 8), "h200_dgx"),
                                         ClusterType.MONOLITHIC, "h200", "h200_dgx", n)
        domain, dimensions, ranks = backend._resolve_participants("EP", n)
        if ranks != tuple(range(n)):
            raise ValueError(f"EP{n} htsim placement differs from the measured EP group: {ranks}")
        # Resolve with the actual pod extent through the same profile layering as the predictor.
        from collective_sim_core import Scenario
        scenario = Scenario.from_dict(backend._build_scenario(kind="alltoall", mapped_domain=domain,
            parallel_dim_sizes=dimensions, participant_ranks=ranks, tensor_bytes=1))
        hardware[str(n)] = {key: asdict(getattr(scenario, key)) for key in ("topology", "network", "intra_server")}
        backends[n] = backend
    return dict(name=profile, hardware=hardware), lambda n, matrix: backends[n].predict_all_to_allv(matrix, comm_domain="EP")


def price_result(row, declaration, predicted_ms, reason=None):
    measured = Decimal(str(row["last_entry_median_us"]))
    exception = declaration["median_exceptions"].get(row["physical_call"])
    target = measured if exception is None else Decimal(str(exception["median_us"]))
    result = {k: v for k, v in row.items() if k != "matrix"}
    result.update(predicted_ms=predicted_ms, gate_target_us=float(target), used_median=exception is not None)
    if predicted_ms is None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("An unpriced fit row needs a reason")
        return dict(result, predicted_us=None, absolute_error_us=None, relative_error=None, gate_relative_error=None,
                    verdict="block", reason=reason)
    if type(predicted_ms) not in (float, int):
        raise ValueError(f"Invalid predicted milliseconds: {predicted_ms!r}")
    predicted = Decimal(str(predicted_ms)) * 1000
    if not math.isfinite(float(predicted)) or predicted < 0:
        raise ValueError(f"Invalid predicted microseconds: {predicted}")
    error, gate_error = abs(predicted - measured), abs(predicted - target)
    return dict(result, predicted_us=float(predicted), absolute_error_us=float(error), relative_error=float(error / measured),
                gate_relative_error=float(gate_error / target), verdict="pass" if gate_error <= TARGET * target else "block")


def split_verdict(results):
    return "pass" if results and all(r["verdict"] == "pass" for r in results) else "block"


def evaluate(rows, declaration, split, price_ms):
    results = []
    for row in rows:
        if row["split"] != split:
            continue
        try:
            result = price_result(row, declaration, price_ms(row["ep"], row["matrix"]))
        except (RuntimeError, ValueError, OSError, InvalidOperation) as error:
            result = price_result(row, declaration, None, f"unpriced: {error}")
        results.append(result)
    return dict(split=split, rows=results, operation="all_to_allv", verdict=split_verdict(results))


def reconcile_fit(rows, declaration, fitted, binding):
    if (not isinstance(fitted, dict) or fitted.get("operation") != "all_to_allv" or fitted.get("split") != "fit"
            or fingerprint({k: fitted.get(k) for k in binding}) != fingerprint(binding)):
        raise ValueError("Held-out evaluation requires the fit report for this evidence and frozen profile")
    if not isinstance(fitted.get("rows"), list):
        raise ValueError("Missing fit rows")

    def key(row):
        if not isinstance(row, dict):
            raise ValueError("Invalid fit row")
        names = row["run_id"], row["scenario"], row["call"]
        if not all(isinstance(name, str) for name in names) or type(row["sweep"]) is not int:
            raise ValueError("Invalid fit row identity")
        return *names, row["sweep"]

    remaining = {key(row): row for row in rows if row["split"] == "fit"}
    checked = []
    for saved in fitted["rows"]:
        identity = key(saved)
        if identity not in remaining:
            raise ValueError(f"Duplicate or unexpected fit row: {identity}")
        result = price_result(remaining.pop(identity), declaration, saved["predicted_ms"], saved.get("reason"))
        if fingerprint(saved) != fingerprint(result):
            raise ValueError(f"Fit row conflicts with its evidence, target or price: {identity}")
        checked.append(result)
    if remaining:
        raise ValueError(f"Missing fit rows: {list(remaining)}")
    verdict = split_verdict(checked)
    if fitted.get("verdict") != verdict:
        raise ValueError("Fit verdict conflicts with its rows")
    prices = {}
    for row in checked:
        physical = row["physical_call"]
        price = None if row["predicted_ms"] is None else Decimal(str(row["predicted_ms"]))
        if physical in prices and prices[physical] != price:
            raise ValueError(f"Conflicting fit prices for physical call {physical}: {prices[physical]} vs {price}")
        prices[physical] = price
    for row in checked:
        if row["predicted_ms"] is None:
            raise ValueError(f"Unpriced fit row blocks held-out evaluation: {key(row)} ({row['reason']})")
    return verdict


def run(args):
    rows = [row for n in (16, 32) for row in read_run(load(DEFINITIONS / f"h200_ep{n}/run.json"),
                                                       getattr(args, f"ep{n}"))]
    declaration = declare(rows)
    if args.phase == "declare":
        return "declaration.json", declaration
    if declaration != load(args.declaration):
        raise ValueError("Clean evidence or eligible median groups differ from the pre-fit declaration")
    profile, price_ms = htsim(args.profile, args.output_dir / "htsim")
    binding = dict(profile=profile, declaration_sha256=fingerprint(declaration))
    if args.phase == "held-out":
        fit_verdict = reconcile_fit(rows, declaration, load(args.fit_report), binding)
    report = {**binding, **evaluate(rows, declaration, args.phase, price_ms)}
    if args.phase == "held-out":
        report.update(fit_report=str(args.fit_report.resolve()), fit_verdict=fit_verdict,
                      operation_verdict="pass" if fit_verdict == report["verdict"] == "pass" else "block")
    return "report.json", report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    phases = parser.add_subparsers(dest="phase", required=True)
    for phase in ("declare", "fit", "held-out"):
        p = phases.add_parser(phase)
        for name in ("ep16", "ep32", "output-dir"):
            p.add_argument("--" + name, type=Path, required=True)
        if phase != "declare":
            p.add_argument("--declaration", type=Path, required=True)
            p.add_argument("--profile", required=True, help="A named htsim hardware scenario profile")
        if phase == "held-out":
            p.add_argument("--fit-report", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        name, report = run(args)
    except (ValueError, KeyError, OSError, RuntimeError, InvalidOperation) as error:
        name, report = "report.json", dict(operation="all_to_allv", phase=args.phase, verdict="block", reason=str(error))
    path = args.output_dir / name
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path, report.get("reason", ""))
    return int(report.get("operation_verdict", report.get("verdict")) == "block")


if __name__ == "__main__":
    raise SystemExit(main())

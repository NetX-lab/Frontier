"""CPU checks of A10 config/receipts, gate reuse and A9 exact comparisons."""

import csv
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier.config import global_vars
from frontier.scheduler.utils.replica_config import resolve_replica_scheduler_config
from tests.e2e.refactor_fidelity.config_schema_maps import SchemaMapMismatch

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "integration/dsv4_operator_costs"
FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures/vllm_versions/v0.28.0/dsv4_operator_costs"

TOOLS = SCRIPT_ROOT / "a10"


@pytest.fixture(autouse=True)
def reset_simulation_globals():
    # Building the PD case config sets the process-wide sys_arch and graph mode.
    global_vars.reset_global_vars()
    yield
    global_vars.reset_global_vars()


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import a10_driver
    import a10_gate
    import compare_cache_runs
    return SimpleNamespace(driver=a10_driver, gate=a10_gate, compare=compare_cache_runs)


@pytest.mark.parametrize("case", ["p2_32", "p2_64"])
def test_operator_config_reuses_case_and_resolved_inputs(tools, tmp_path, case):
    driver = tools.driver
    retained = dict(driver.CASES[case])
    config, changes = driver.build_config(case, tmp_path)
    assert driver.CASES[case] == retained
    flat = config.__flat_config__
    assert flat.metrics_config_run_id == f"a10_{case}_operator_path"
    assert flat.decode_cuda_graph_mode == "full_and_piecewise"
    assert flat.replica_config_network_device == "h200_dgx"
    assert flat.vllm_version == "v0.28.0"
    assert flat.vllm_v1_scheduler_config_async_scheduling is False
    assert {role.name: resolve_replica_scheduler_config(cluster, role).async_scheduling
            for role, cluster in config.get_clusters().items()} == {"PREFILL": False, "DECODE": True}
    assert changes["override_diff"]["cluster_config_decode_replica_scheduler_config_async_scheduling"] == {
        "input": None, "h4a4": True}
    assert "vllm_v1_scheduler_config_async_scheduling" not in changes["override_diff"]
    assert not [name for name in vars(flat) if "max_concurrent_batches" in name or "max_forwards_in_flight" in name]
    assert flat.cudagraph_capture_sizes == json.loads(
        (driver.REPO / "tests/fixtures/dsv4_native_dp_sync_rows.json").read_text())["capture_sizes"]
    records, facts = driver.resolved_inputs(config)
    assert len(records) == 8
    assert {Path(record["path"]).name for record in records} == {
        "attention_graph_replay_kernel_only.csv", "linear_op_kernel_only.csv", "moe_kernel_only.csv",
        "kv_cache_blocks_kernel_only.csv", "input_preparation_kernel_only.csv", "sampling_kernel_only.csv",
        "kernel_gap.csv", "summary.csv",
    }
    assert all(record["rows"] > 0 and len(record["sha256"]) == 64 for record in records)
    assert all(len(record["consumers"]) == 2 for record in records)
    assert facts["enable_dummy_mode"] == {"PREFILL": False, "DECODE": False}
    assert changes["override_diff"]["metrics_config_run_id"]["h4a4"] == f"a10_{case}_operator_path"


@pytest.mark.parametrize("case", ["p2_32", "p2_64"])
def test_native_layout_restores_recorded_times_and_admits_client_metrics(tools, tmp_path, case):
    from tests.comparison.calibration.client_metrics import native_client_rows
    from tests.comparison.calibration.pd_replay import canonical_workload

    gate = tools.gate
    inputs = tmp_path / "checkout"
    shutil.copytree(gate.H200_INPUTS, inputs)
    files = [path for path in sorted(inputs.rglob("*")) if path.is_file()]
    checkout_time = 1_700_000_000_000_000_000
    for index, path in enumerate(files):
        os.utime(path, ns=(checkout_time + (len(files) - index) * 1_234_567,) * 2)

    case_config = dict(tools.gate.CASES[case], inputs=inputs)
    run, _ = gate.native_layout(case, case_config, tmp_path / case)
    entries = json.loads((inputs / "manifest.json").read_text())[case_config["input_name"]]["files"]
    for entry in entries:
        target = run / entry["path"]
        assert target.stat().st_mtime_ns == entry["mtime_ns"]
        assert target.read_bytes() == (inputs / case_config["input_name"] / entry["path"]).read_bytes()

    trace = gate.TRACE
    repeats = native_client_rows(
        run, canonical_workload(trace), json.loads((trace / "request_ids.json").read_text())
    )
    assert set(repeats) == {"repeat01", "repeat02", "repeat03"}


@pytest.mark.parametrize("fault", ["digest", "mtime", "r4"])
def test_native_layout_rejects_pinned_input_faults(tools, tmp_path, fault):
    inputs = tmp_path / "inputs"
    shutil.copytree(tools.gate.H200_INPUTS, inputs)
    case = dict(tools.gate.CASES["p2_32"], inputs=inputs)
    if fault == "digest":
        path = inputs / "p2_32r/run/client_requests.jsonl"
        content = bytearray(path.read_bytes())
        content[0] ^= 1
        path.write_bytes(content)
        pattern = "persisted copy differs from its manifest"
    elif fault == "mtime":
        manifest_path = inputs / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        del manifest["p2_32r"]["files"][0]["mtime_ns"]
        manifest_path.write_text(json.dumps(manifest))
        pattern = "has no recorded mtime_ns"
    else:
        case["r4_sha256"] = "0" * 64
        pattern = "is not the pinned R4 PASS result"

    with pytest.raises(SystemExit, match=pattern):
        tools.gate.native_layout("p2_32", case, tmp_path / "out")


def test_native_layout_preserves_reader_written_after_rejection(tools, tmp_path):
    from tests.comparison.calibration.client_metrics import native_client_rows
    from tests.comparison.calibration.pd_replay import canonical_workload

    gate = tools.gate
    run, _ = gate.native_layout("p2_32", gate.CASES["p2_32"], tmp_path / "out")
    manifest = run / "run_manifest.json"
    artifact = run / "run" / "client_requests.jsonl"
    os.utime(artifact, ns=(manifest.stat().st_mtime_ns - 1_000_000_000,) * 2)

    with pytest.raises(SystemExit, match="older than"):
        native_client_rows(
            run, canonical_workload(gate.TRACE), json.loads((gate.TRACE / "request_ids.json").read_text())
        )


def test_a10_matrix_holds_one_client_cell(tools, tmp_path):
    gate = tools.gate
    receipt = tmp_path / "native_receipt.json"
    receipt.write_text("{}")
    case = gate.CASES["p2_32"]
    matrix = json.loads(gate.matrix(case, "same-cell", tmp_path, receipt).read_text())
    assert matrix == {
        "cases": {case["case_id"]: {
            "architecture": "pd-disaggregation",
            "routing": {"status": "MATCH", "reason": gate.ROUTING_REASON},
        }},
        "cells": [{
            "cell_id": "same-cell", "case_id": case["case_id"], "status": "claimed", "gate": "client",
            "label": "A10 operator-path client reading",
            "trace": {"request_ids": gate.record(gate.TRACE / "request_ids.json"),
                      "workload": gate.record(gate.TRACE / "manifest.json")},
            "run_check": gate.record(receipt),
        }],
    }
    assert "R0" in gate.ROUTING_REASON and "A13 (b)" in gate.ROUTING_REASON


def four_metrics():
    return {"metrics": [{"metric": name, "vllm": 10.0, "frontier": 12.5, "relative_error": 0.25}
                        for name in ("ttft_ms", "tpot_ms", "request_e2e_time_ms", "output_throughput_tps")]}


def test_gate_uses_existing_normalize_and_gate_cli(tools, monkeypatch, tmp_path, capsys):
    gate = tools.gate
    calls = []

    def native_layout(name, case, out):
        receipt = out / "native_receipt.json"
        receipt.write_text("{}")
        return out / "native", receipt

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if "gate" in command:
            Path(command[command.index("--output") + 1]).write_text(json.dumps(four_metrics()))

    monkeypatch.setattr(gate, "native_layout", native_layout)
    monkeypatch.setattr(gate.subprocess, "run", run)
    gate.main("p2_32", tmp_path / "frontier", tmp_path / "reading")
    assert [command[2] for command, _ in calls] == ["normalize", "gate"]
    assert all(command[1] == str(gate.REPO / "tests/comparison/e2e_gate/run_gate.py")
               and kwargs["check"] and kwargs["timeout"] == gate.GATE_TIMEOUT_S
               for command, kwargs in calls)
    text = capsys.readouterr().out
    assert text.count("absolute_error=2.5 relative_error=0.25") == 4


def small_run(root, common):
    metrics, cache = root / "metrics/model/workload/a10", root / "cache"
    metrics.mkdir(parents=True)
    cache.mkdir()
    (metrics / "request_metrics.csv").write_text("id,ttft\n1,10\n")
    (metrics / "config.json").write_text(json.dumps({"output": str(metrics), "cache": str(cache)}))
    (cache / "model_abcdef123456.pkl").write_bytes(b"same model")
    (cache / "abcdef123456_model_lock.file").write_bytes(b"")
    receipt = {"status": "FINISHED", "run_root": str(root), "metrics_dir": str(metrics),
               "cache_dir": str(cache), "cache_files": common.cache_inventory(cache)}
    (root / "receipt.json").write_text(json.dumps(receipt))
    return metrics, cache


def test_a9_equal_and_differences_are_named(tools, tmp_path, capsys):
    compare = tools.compare
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    small_run(cold, compare)
    metrics, cache = small_run(warm, compare)
    assert compare.main(cold, warm) == 0
    assert "EQUAL" in capsys.readouterr().out
    (metrics / "request_metrics.csv").write_text("id,ttft\n1,11\n")
    assert compare.main(cold, warm) == 1
    assert "metrics/request_metrics.csv" in capsys.readouterr().out
    (metrics / "request_metrics.csv").write_text("id,ttft\n1,10\n")
    (cache / "extra_model_123456abcdef.pkl").write_bytes(b"newly trained")
    assert compare.main(cold, warm) == 1
    assert "extra_model_123456abcdef.pkl" in capsys.readouterr().out


def test_a9_checks_hashes_and_ignores_lock_contents(tools, tmp_path, capsys):
    compare = tools.compare
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    small_run(cold, compare)
    _, cache = small_run(warm, compare)
    (cache / "abcdef123456_model_lock.file").write_bytes(b"transient lock state")
    assert compare.main(cold, warm) == 0
    (cache / "model_abcdef123456.pkl").write_bytes(b"different model under same key")
    assert compare.main(cold, warm) == 1
    text = capsys.readouterr().out
    assert "model_abcdef123456.pkl" in text and "SHA-256 differs" in text


def test_a9_rebases_scratch_copies(tools, tmp_path):
    compare = tools.compare
    original = tmp_path / "original"
    small_run(original, compare)
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    shutil.copytree(original, cold)
    shutil.copytree(original, warm)
    assert compare.differences(cold, warm) == []


def test_a9_requires_finished_runs(tools, tmp_path):
    compare = tools.compare
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    small_run(cold, compare)
    small_run(warm, compare)
    receipt = json.loads((warm / "receipt.json").read_text())
    receipt["status"] = "FAILED"
    (warm / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="finished run"):
        compare.differences(cold, warm)


@pytest.mark.parametrize("run_error", [False, True])
@pytest.mark.parametrize("observe", [False, True])
def test_driver_writes_receipts_at_each_phase(tools, monkeypatch, tmp_path, run_error, observe):
    import frontier.simulator
    import a10_observer

    driver = tools.driver
    root = tmp_path / "run"
    phases = []
    trace = tmp_path / "trace.csv"
    trace.write_text("arrived_at\n0.0\n")
    config = SimpleNamespace(seed=0, metrics_config=SimpleNamespace(output_dir=str(root / "metrics"),
                                                                  cache_dir=str(root / "cache")),
                             __flat_config__=SimpleNamespace(trace_request_generator_config_trace_file=str(trace)))

    def build(name, directory, fields=None):
        Path(config.metrics_config.output_dir).mkdir(parents=True)
        Path(config.metrics_config.cache_dir).mkdir()
        return config, {"added_fields": {}, "override_diff": {}}

    class Simulator:
        def __init__(self, config):
            phases.append(json.loads((root / "receipt.json").read_text())["status"])

        def run(self):
            phases.append(json.loads((root / "receipt.json").read_text())["status"])
            if run_error:
                raise RuntimeError("missing native coordinate")

    class Observer:
        def __init__(self, root):
            self.root = root

        def __enter__(self):
            return self

        def __exit__(self, *args):
            (self.root / "collectives.json").write_text("{}")

        def receipt(self):
            return {"forwards": {"rows": 0}, "collectives": {"calls": 0}}

    monkeypatch.setattr(a10_observer, "ForwardObserver", Observer)
    monkeypatch.setattr(driver, "build_config", build)
    monkeypatch.setattr(driver, "resolved_inputs", lambda config: ([], {
        "enable_dummy_mode": {"DECODE": False},
    }))
    monkeypatch.setattr(driver, "git_output", lambda *args: "fake-head" if args[0] == "rev-parse" else "")
    monkeypatch.setattr(driver, "kv_admission", lambda *args: {"status": "MATCH"})
    monkeypatch.setattr(frontier.simulator, "Simulator", Simulator)
    if run_error:
        with pytest.raises(RuntimeError, match="missing native coordinate"):
            driver.main("p2_32", root, observe=observe)
    else:
        driver.main("p2_32", root, observe=observe)
    receipt = json.loads((root / "receipt.json").read_text())
    assert phases == ["STARTED", "INITIALIZED"]
    assert receipt["status"] == ("FAILED" if run_error else "FINISHED")
    assert receipt["label"] == "A10"
    assert receipt["init_wall_s"] >= 0 and receipt["run_wall_s"] >= 0
    assert receipt["cache_files"] == []
    assert receipt["observer_enabled"] is observe
    assert receipt["trace"] == {"path": str(trace), "sha256": tools.driver.sha256(trace)}
    if observe:
        assert receipt["a11"]["forwards"]["rows"] == 0
    else:
        assert "a11" not in receipt


@pytest.mark.parametrize("case", ["p2_32", "p2_64"])
@pytest.mark.parametrize("without_ingress", [False, True])
def test_serving_delay_options_and_receipt_diff(tools, tmp_path, case, without_ingress):
    driver = tools.driver
    args = driver.parse_args([case, str(tmp_path)] + (["--without-ingress"] if without_ingress else []))
    config, changes = driver.build_config(case, tmp_path, args.fields)
    ingress = 0.0 if without_ingress else driver.REQUEST_INGRESS_DELAY_MS
    handoff = 0.0 if without_ingress else driver.REQUEST_HANDOFF_DELAY_MS
    assert config.request_ingress_delay_ms == ingress
    assert config.kv_cache_transfer_config.request_handoff_delay_ms == handoff
    for name, value in (("request_ingress_delay_ms", ingress),
                        ("analytical_kv_cache_transfer_config_request_handoff_delay_ms", handoff)):
        assert changes["added_fields"][name] == 0.0
        if without_ingress:
            assert name not in changes["override_diff"]
        else:
            assert changes["override_diff"][name]["h4a4"] == value


@pytest.mark.parametrize("options", [
    ["--field", "seed=1", "--field", "seed=2"],
    ["--trace", "/tmp/a.csv", "--field", "trace_request_generator_config_trace_file=b.csv"],
    ["--without-ingress", "--field", "request_ingress_delay_ms=1"],
    ["--without-ingress", "--field", "analytical_kv_cache_transfer_config_request_handoff_delay_ms=1"],
])
def test_field_duplicates_and_option_conflicts_fail(tools, tmp_path, capsys, options):
    with pytest.raises(SystemExit) as error:
        tools.driver.parse_args(["p2_32", str(tmp_path), *options])
    assert error.value.code == 2
    assert "given twice or also set through another option" in capsys.readouterr().err


@pytest.mark.parametrize("field, value", [
    ("vllm_v1_scheduler_config_max_forwards_in_flight", 19),
    ("vllm_v1_scheduler_config_max_concurrent_batches", 3),
    ("cluster_config_decode_replica_scheduler_config_max_concurrent_batches", 3),
])
def test_a_setting_outside_the_declared_migration_fails(tools, tmp_path, field, value):
    with pytest.raises(SchemaMapMismatch, match=field.rsplit("_config_", 1)[-1]):
        tools.driver.build_config("p2_64", tmp_path, {field: value})


def test_a_role_without_a_declared_migration_rejects_the_replaced_field(tools, tmp_path):
    field = "cluster_config_prefill_replica_scheduler_config_max_concurrent_batches"
    with pytest.raises(SystemExit, match=field):
        tools.driver.build_config("p2_64", tmp_path, {field: 2})


def test_a_base_capacity_of_two_becomes_async_scheduling_on_the_override_side(tools, tmp_path):
    config, changes = tools.driver.build_config(
        "p2_64", tmp_path, {"vllm_v1_scheduler_config_max_concurrent_batches": 2})
    assert config.__flat_config__.vllm_v1_scheduler_config_async_scheduling is True
    assert changes["override_diff"]["vllm_v1_scheduler_config_async_scheduling"] == {"input": False, "h4a4": True}


def test_field_variants_record_backend_and_override_diff(tools, tmp_path):
    driver = tools.driver
    args = driver.parse_args(["p2_32", str(tmp_path), "--field", "cc_backend_config_type=astra_sim_analytical",
                              "--field", "seed=7", "--field", "request_ingress_delay_ms=12.5"])
    config, changes = driver.build_config("p2_32", tmp_path, args.fields)
    for name, value in args.fields.items():
        assert changes["override_diff"][name]["h4a4"] == value
    records, facts = driver.resolved_inputs(config)
    assert facts["cc_backend_types"] == {"PREFILL": "astra_sim_analytical", "DECODE": "astra_sim_analytical"}
    assert len(records) == 7
    assert "summary.csv" not in {Path(record["path"]).name for record in records}
    assert all(not hasattr(cluster.cc_backend_config, "summary_csv_path")
               for cluster in config.get_clusters().values())


def test_resolved_inputs_leave_out_an_absent_kernel_gap_table(tools, tmp_path):
    driver = tools.driver
    missing = tmp_path / "kernel_gap.csv"
    args = driver.parse_args(["p2_32", str(tmp_path), "--field",
                              f"random_forrest_execution_time_predictor_config_kernel_gap_input_file={missing}"])
    config, _ = driver.build_config("p2_32", tmp_path, args.fields)
    records, facts = driver.resolved_inputs(config)
    assert len(records) == 7
    assert "kernel_gap.csv" not in {Path(record["path"]).name for record in records}
    assert all(str(missing) in paths for paths in facts["resolved_inputs"].values())


def test_observer_records_graph_key_from_real_measured_backend(tools, tmp_path):
    import a10_observer
    from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig
    from frontier.operators.spec import CollectiveImplementation
    from frontier.types import ClusterType
    from tests.helpers.provenance_fixtures import stage_existing_test_files

    summary = tmp_path / "summary.csv"
    fields = [
        "scenario", "call", "op", "group", "group_size", "max_input_bytes",
        "max_output_bytes", "last_entry_median_us", "median_us", "cuda_graph",
        "tokens_per_dp_rank", "launch_median_us",
    ]
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "scenario": "graph_uniform_t8_r1", "call": "embedding_all_reduce",
            "op": "all_reduce", "group": "tp", "group_size": 8,
            "max_input_bytes": 100, "max_output_bytes": 100,
            "last_entry_median_us": 20.0, "median_us": 20.0,
            "cuda_graph": "True", "tokens_per_dp_rank": "8/8",
            "launch_median_us": 20.0,
        })
    stage_existing_test_files([summary], producer_family="collectives", measurement_family="CUDA_EVENT", device_sku="a10")
    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(summary)),
        ClusterType.DECODE, "a10", "a10_pairwise_nvlink", 8,
    )
    alias = "allreduce"
    implementation = CollectiveImplementation.GROUP_COORDINATOR_DIM0
    expected_key = backend._curve_key(alias, implementation, 8, "ATTN_TP", True)

    with a10_observer.ForwardObserver(tmp_path):
        predicted = backend.predict_operator_collective(
            alias, implementation, 100, 8, "ATTN_TP", cuda_graph=True,
        )

    payload = json.loads((tmp_path / "collectives.json").read_text())
    assert predicted == 0.02
    assert payload["rows"][0]["curve_key"] == list(expected_key)
    assert payload["rows"][0]["curve_key"] == ["all_reduce", "tp", 8, True]


def test_short_trace_writer_keeps_first_16_rows_and_arrivals(tools, tmp_path):
    import shorten_trace

    source = tmp_path / "source.csv"
    output = tmp_path / "short.csv"
    fields = ["arrived_at", "num_prefill_tokens", "num_decode_tokens"]
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(20):
            writer.writerow({
                "arrived_at": str(index),
                "num_prefill_tokens": str(6144 + index),
                "num_decode_tokens": "1024",
            })

    assert shorten_trace.main(["--source", str(source), str(output)]) == 0
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    assert [row["arrived_at"] for row in rows] == [str(index) for index in range(16)]
    assert [row["num_prefill_tokens"] for row in rows] == [str(6144 + index) for index in range(16)]
    assert {row["num_decode_tokens"] for row in rows} == {"8"}


def test_field_override_is_written_in_receipt(tools, monkeypatch, tmp_path):
    import frontier.simulator

    class Simulator:
        def __init__(self, config):
            pass

        def run(self):
            pass

    driver = tools.driver
    monkeypatch.setattr(frontier.simulator, "Simulator", Simulator)
    monkeypatch.setattr(driver, "kv_admission", lambda *args: {})
    args = driver.parse_args(["p2_32", str(tmp_path), "--field", "seed=7",
                              "--field", "cc_backend_config_type=astra_sim_analytical"])
    driver.main("p2_32", tmp_path, observe=False, fields=args.fields)
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["status"] == "FINISHED"
    assert receipt["override_diff"]["seed"]["h4a4"] == 7
    assert receipt["override_diff"]["cc_backend_config_type"]["h4a4"] == "astra_sim_analytical"
    assert receipt["a1"]["cc_backend_types"] == {"PREFILL": "astra_sim_analytical", "DECODE": "astra_sim_analytical"}

"""D21 topology and scheduling-policy checks; CPU fixtures are not native evidence."""

import json
from pathlib import Path
import copy
import shutil
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.integration.step5_pd import build_stage, canonical_stage, formal_release, submit_native_pd
from tests.unit.test_step5_native_pd import stage_inputs
from tests.unit.test_step5_client_metrics import step_native, synthetic_step_check
from tests.unit.test_canonical_client_metrics import native, simulator, TRACE


SWEEP = {"long_requests_per_lane": 2, "lane_interval_s": .15, "duration_s": 240,
         "short_prompt_tokens": 64, "short_output_tokens": 2}


def build_arguments(tmp_path, monkeypatch, case_id, kind, edit):
    """`canonical_stage build` arguments for CPU fixtures; `edit` adjusts the run definition."""
    inputs = stage_inputs(tmp_path)
    model_path = inputs["model_dir"] / "config.json"
    model = json.loads(model_path.read_text())
    model["quantization_config"] = {"quant_method": "fp8"}
    model_path.write_text(json.dumps(model))
    definition = json.loads((canonical_stage.REPO / "tests/integration/step5_pd/canonical_run_h200.json").read_text())
    definition["probe_helpers"] = inputs["definition"]["probe_helpers"]
    edit(definition)
    definition_path = tmp_path / "definition.json"
    definition_path.write_text(json.dumps(definition))
    runtime = tmp_path / "runtime"
    for name in canonical_stage.RUNTIME_SOURCES:
        path = runtime / "vllm" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# CPU source binding fixture\n")
    digest = build_stage.sha256(runtime / "vllm/config/scheduler.py")
    inputs["image_source_hashes"].write_text(
        f"{digest}  /usr/local/lib/python3.12/dist-packages/vllm/config/scheduler.py\n")
    launcher = tmp_path / "launcher_scope.py"
    launcher.write_text("# Not invoked by the dry-run\n")
    monkeypatch.setattr(build_stage, "committed_source", lambda: {"commit": "cpu-fixture"})
    stage = tmp_path / "workspace/stage"
    return SimpleNamespace(
        run_definition=definition_path, case=case_id, kind=kind,
        workspace=stage.parent, stage_dir=stage,
        output_dir=Path("/mnt/codesign-exp/ycfeng/d21_test"),
        runtime_source_root=runtime, launcher_scope=launcher, job_tag="fixture", formal_inputs=None,
        **{key: value for key, value in inputs.items() if key != "definition"})


def dry_run(stage, tmp_path):
    """The staged submitter's dry-run output, with an unrelated installed tests package on the path."""
    installed = tmp_path / "installed/tests"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("# An unrelated installed tests package\n")
    result = subprocess.run([
        sys.executable, "-B", str(stage / "tests/integration/step5_pd/submit_native_pd.py"),
        "--config", str(stage / "config.json"), "--launcher-scope", str(stage / "launcher_scope.py"),
        "--dry-run"], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(installed.parent)},
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("case_id,kind,sweep", [
    ("h200_32", "qualification", False), ("h800_32", "workload", False), ("h800_64", "workload", False),
    ("h200_32", "device_timeline", False), ("h200_32", "workload", True), ("h200_32", "qualification", True)])
def test_standalone_submission_uses_staged_tests_package(tmp_path, monkeypatch, case_id, kind, sweep):
    profiler = {"profiler": "torch", "torch_profiler_dir": "/tmp/decode_trace"}

    def edit(definition):
        if kind == "device_timeline":
            definition["role_profiler_config"] = {"decode": profiler}
            definition["canonical_replay"]["decode_profile_windows"] = [{"start_s": 16, "stop_s": 22}]
        if sweep:
            definition["canonical_replay"]["length_sweep"] = SWEEP

    arguments = build_arguments(tmp_path, monkeypatch, case_id, kind, edit)
    stage = arguments.stage_dir
    if sweep and kind == "qualification":
        with pytest.raises(ValueError, match="A qualification run replays no length sweep"):
            canonical_stage.build(arguments)
        return
    canonical_stage.build(arguments)
    assert not (stage / "host_probe_bootstrap").exists()
    output = dry_run(stage, tmp_path)
    assert output["resource_constructor_arguments"]["positive_tags"] == [canonical_stage.CASES[case_id]["gpu_type"]]
    config = json.loads((stage / "config.json").read_text())
    assert config["canonical_replay"]["kind"] == kind
    assert formal_release.validate(config)["status"] == "NOT_REQUIRED"
    rows = json.loads((stage / "preflight.json").read_text())
    assert {row["role"] for row in rows if "--profiler-config" in row["server_command"]} == (
        {"decode"} if kind == "device_timeline" else set())
    if kind == "device_timeline":
        assert json.loads((stage / "trace/replay_plan.json").read_text())["decode_profile_windows"] == [
            {"start_s": 16, "stop_s": 22}]
        for drift in ({"decode": profiler, "prefill": profiler}, None):
            changed = copy.deepcopy(config)
            if drift is None:
                del changed["role_profiler_config"]
            else:
                changed["role_profiler_config"] = drift
            (stage / "config.json").write_text(json.dumps(changed))
            with pytest.raises(ValueError, match="Only device_timeline runs profile"):
                canonical_stage.verify(stage)
    plan = json.loads((stage / "trace/replay_plan.json").read_text())
    assert plan.get("length_sweep") == (SWEEP if sweep else None)
    if kind == "workload":
        assert config["timeout_seconds"] == 5400
        assert plan["kind"] == "workload"
        config["canonical_replay"]["kind"] = "canonical"
        with pytest.raises(ValueError, match="readiness"):
            formal_release.validate(config)


WAVE = {"requests": 12, "interval_s": 10, "lead_s": 3, "prompt_tokens": 64, "output_tokens": 2}


def dummy_forward_lifecycles(formal_repeats):
    """Job A of the ticket 34 plan restarts clean, probe, clean; job B serves only the probe."""
    probe = {"name": "probe",
             "settings": {"host_step_probe": True, "role_profiler_config": {
                 role: {"profiler": "torch", "torch_profiler_dir": f"/tmp/{role}_trace"} for role in ("prefill", "decode")}},
             "replay": {"dummy_wave": WAVE, "dummy_wave_profile_windows": [
                 {"role": role, "start_s": 0, "stop_s": 118, "request": {"max_iterations": 512}}
                 for role in ("prefill", "decode")]} | ({} if formal_repeats else {"formal_repeats": False})}
    if not formal_repeats:
        return [probe]
    return [{"name": "clean1", "settings": {}, "replay": {}}, probe, {"name": "clean2", "settings": {}, "replay": {}}]


@pytest.mark.parametrize("case_id,formal_repeats", [("h200_32", True), ("h200_64", False)])
def test_dummy_forward_stage_probes_and_profiles_only_its_probe_lifecycle(tmp_path, monkeypatch, case_id,
                                                                          formal_repeats):
    lifecycles = dummy_forward_lifecycles(formal_repeats)

    def edit(definition):
        definition["lifecycles"] = lifecycles
        definition["canonical_replay"]["length_sweep"] = SWEEP
        if not formal_repeats:
            del definition["canonical_replay"]["length_sweep"]

    arguments = build_arguments(tmp_path, monkeypatch, case_id, "dummy_forward", edit)
    stage = arguments.stage_dir
    canonical_stage.build(arguments)
    case = canonical_stage.CASES[case_id]
    assert dry_run(stage, tmp_path)["resource_constructor_arguments"]["preemptible"] is case["preemptible"]
    config = json.loads((stage / "config.json").read_text())
    assert formal_release.validate(config)["status"] == "NOT_REQUIRED"
    assert config["lifecycles"] == [{"name": item["name"], "settings": item["settings"]} for item in lifecycles]
    names = [item["name"] for item in lifecycles]
    rows = json.loads((stage / "preflight.json").read_text())
    assert [row["lifecycle"] for row in rows] == [name for name in names for _ in range(case["replica"])]
    for row in rows:
        probing = row["lifecycle"] == "probe"
        assert ("STEP5_HOST_STEP_PROBE" in row["server_env_set"]) is probing
        assert ("--profiler-config" in row["server_command"]) is probing
    assert (stage / "host_probe_bootstrap").is_dir() and not (stage / "trace/replay_plan.json").exists()
    plans = {name: json.loads((stage / "trace" / name / "replay_plan.json").read_text()) for name in names}
    assert {name: "dummy_wave" in plan for name, plan in plans.items()} == {name: name == "probe" for name in names}
    assert plans["probe"].get("formal_repeats", True) is formal_repeats

    def rejected(message, *, settings=None, lifecycle=names[0], plan=None):
        """Verify rejects changed lifecycle settings or a changed plan of one lifecycle."""
        changed = copy.deepcopy(config)
        if settings is not None:
            settings(changed["lifecycles"])
        path = stage / "trace" / lifecycle / "replay_plan.json"
        if plan is not None:
            path.write_text(json.dumps(plan(copy.deepcopy(plans[lifecycle]))))
            changed["tool_hashes"][str(path.relative_to(stage))] = build_stage.sha256(path)
        (stage / "config.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=message):
            canonical_stage.verify(stage)
        path.write_text(json.dumps(plans[lifecycle], indent=1))
        (stage / "config.json").write_text(json.dumps(config, indent=1))

    def second_probe(items):
        probe = copy.deepcopy(items[names.index("probe")])
        if formal_repeats:
            items[0]["settings"] = probe["settings"]
        else:
            items.append(probe)

    rejected("exactly one of them probing", settings=second_probe)
    rejected("profiles both roles", settings=lambda items: items[names.index("probe")]["settings"][
        "role_profiler_config"].pop("prefill"))
    rejected("one profiler window around every dummy-wave request", lifecycle="probe",
             plan=lambda plan: plan | {"dummy_wave_profile_windows": [
                 window | {"stop_s": 113} for window in plan["dummy_wave_profile_windows"]]})
    if formal_repeats:
        rejected("Only the probing lifecycle replays the dummy waves", plan=lambda plan: plan | {"dummy_wave": WAVE})
        rejected("same phases", plan=lambda plan: {key: value for key, value in plan.items() if key != "length_sweep"})
    else:
        rejected("without formal repeats replays no length sweep", plan=lambda plan: plan | {"length_sweep": SWEEP})
    canonical_stage.verify(stage)


@pytest.mark.parametrize("case_id", canonical_stage.CASES)
def test_each_priority_case_uses_native_node_plan_and_final_resource_policy(tmp_path, case_id):
    inputs = stage_inputs(tmp_path)
    definition = canonical_stage.case_definition(json.loads(
        (canonical_stage.REPO / "tests/integration/step5_pd/canonical_run_h200.json").read_text()), case_id)
    definition["probe_helpers"] = inputs["definition"]["probe_helpers"]
    stage = tmp_path / "workspace/stage"
    config = build_stage.build(definition, stage=stage, workspace=stage.parent,
        output_dir=Path("/mnt/codesign-exp/ycfeng/d21_test"), job_tag="fixture", source={"commit": "fixture"},
        **{key: value for key, value in inputs.items() if key != "definition"})
    case = canonical_stage.CASES[case_id]
    rows = json.loads((stage / "preflight.json").read_text())
    assert len(rows) == case["replica"]
    assert [(r["role"], r["lane"]) for r in rows] == [
        (role, lane) for role in ("prefill", "decode") for lane in range(case["data_parallel_size"])]
    arguments = submit_native_pd.resource_arguments(config)
    assert arguments["preemptible"] is case["preemptible"]
    assert arguments["positive_tags"] == [case["gpu_type"]]
    assert config["charged_group"] == case["charged_group"]
    for row in rows:
        command = row["server_command"]
        assert command[command.index("--data-parallel-size") + 1] == str(case["data_parallel_size"])
        if row["lane"] == 0:
            assert command[command.index("--api-server-count") + 1] == "1"
        else:
            assert "--api-server-count" not in command
        assert not any(key.startswith("NCCL_") for key in row["server_env_set"])


@pytest.fixture(params=["h800", "h200"])
def release_inputs(tmp_path, step_native, simulator, request):
    """Real receipt/row schemas with explicitly synthetic contents; never a native claim."""
    root, _, _ = step_native
    simulator = shutil.copytree(simulator, tmp_path / "frontier")
    hardware = request.param
    case32_id, case64_id = f"{hardware}_32", f"{hardware}_64"
    cell32, case32 = formal_release.declaration(case32_id)
    # The exported CPU Request fixture is not a complete simulation. Supply the
    # exact resolved configuration schema as a synthetic shape-binding oracle.
    original = {"sys_arch": "pd-disaggregation", "cluster_config": {}}
    for role in ("prefill", "decode"):
        original["cluster_config"][f"{role}_cluster_num_replicas"] = 1
        original["cluster_config"][f"{role}_replica_config"] = dict(
            model_name=case32["frontier_model_name"], device=hardware, attn_tensor_parallel_size=8,
            attn_dp=2, moe_expert_parallel_size=16, moe_tensor_parallel_size=1, num_pipeline_stages=1)
    [truth] = (simulator / "metrics").rglob("metrics_ground_truth.jsonl")
    truth.with_name("config.json").write_text(json.dumps(original))
    import os
    os.utime(truth.with_name("config.json"), (1, 1))
    receipt32 = synthetic_step_check(root, cell32, case32)
    ready = shutil.copytree(root, tmp_path / "ready/runs/groundtruth_clean/qualification")
    cell64, case64 = formal_release.declaration(case64_id)
    receipt64 = synthetic_step_check(ready, cell64, case64)
    matrix = {"cases": {case32_id: case32 | {"routing": {"status": "NOT_APPLICABLE"}}},
              "cells": [copy.deepcopy(cell32)]}
    matrix["cells"][0]["run_check"] = formal_release.pin(receipt32)
    for record in matrix["cells"][0]["trace"].values():
        record["path"] = str(TRACE / Path(record["path"]).name)
    matrix_path = tmp_path / "dependency_matrix.json"
    matrix_path.write_text(json.dumps(matrix))
    config = json.loads((ready / "config.json").read_text())
    config["workspace"] = str(tmp_path)
    config["canonical_replay"] = {"kind": "canonical"}
    [truth] = (simulator / "metrics").rglob("metrics_ground_truth.jsonl")
    config["formal_inputs"] = {
        "readiness": {"run_directory": str(ready), "run_check": formal_release.pin(receipt64)},
        "accuracy": {"matrix": formal_release.pin(matrix_path), "artifacts_root": str(tmp_path),
                     "run_directory": str(root), "frontier_run_directory": str(simulator),
                     "frontier_artifacts": [formal_release.pin(p) for p in (truth, truth.with_name("config.json"))]}}
    return config, root, matrix_path


def test_formal_release_uses_actual_three_repeat_four_metric_schema(release_inputs):
    config, _, _ = release_inputs
    result = formal_release.validate(config)
    assert result["status"] == "PASS"
    reading = result["accuracy"]["reading"]
    assert reading["relative_error_limit"] == .10
    assert len(reading["repetitions"]) == 3
    assert all(len(r["metrics"]) == 4 for r in reading["repetitions"].values())


@pytest.mark.parametrize("fault", ["missing_readiness", "missing_accuracy", "scalar", "wrong_hardware",
    "wrong_population", "wrong_workload", "wrong_runtime", "wrong_model", "wrong_gpu_inventory", "changed_frontier",
    "wrong_frontier_hardware", "wrong_frontier_scale"])
def test_formal64_rejects_missing_or_foreign_evidence(release_inputs, fault):
    config, root, matrix_path = release_inputs
    dependency = canonical_stage.CASES[config["case_id"]]["formal_dependency"]
    other_hardware = "H200" if config["gpu_type"] == "H800" else "H800"
    if fault == "missing_readiness": config["formal_inputs"].pop("readiness")
    if fault == "missing_accuracy": config["formal_inputs"].pop("accuracy")
    if fault == "scalar": config["formal_inputs"]["accuracy"] = {"error": .01, "ready": True}
    if fault in ("wrong_hardware", "wrong_workload", "wrong_runtime"):
        matrix = json.loads(matrix_path.read_text())
        if fault == "wrong_hardware": matrix["cells"][0]["case_id"] = other_hardware.lower() + "_32"
        if fault == "wrong_workload": matrix["cells"][0]["trace"]["workload"]["sha256"] = "e" * 64
        if fault == "wrong_runtime": matrix["cases"][dependency]["native_runtime"]["vllm_version"] = "0.28.0"
        matrix_path.write_text(json.dumps(matrix))
        config["formal_inputs"]["accuracy"]["matrix"] = formal_release.pin(matrix_path)
    if fault == "wrong_model": config["model_hashes"] = {"config.json": "wrong"}
    if fault in ("wrong_population", "wrong_gpu_inventory"):
        path = root / ("replay/client_requests.jsonl" if fault == "wrong_population" else "nodes/decode1/result.json")
        if fault == "wrong_population": path.write_text("\n".join(path.read_text().splitlines()[:-1])+"\n")
        else:
            node = json.loads(path.read_text())
            node["nvidia_smi"] = node["nvidia_smi"].replace(config["gpu_type"], other_hardware)
            path.write_text(json.dumps(node))
        receipt = root.parents[2] / "analysis/run_check_status.groundtruth_clean.json"
        document = json.loads(receipt.read_text())
        check = document["runs"][root.name]
        check["artifacts"] = [formal_release.pin(path) if (root.parents[2] / p["path"]).resolve() == path.resolve() else p
                              for p in check["artifacts"]]
        receipt.write_text(json.dumps(document))
        matrix = json.loads(matrix_path.read_text())
        matrix["cells"][0]["run_check"] = formal_release.pin(receipt)
        matrix_path.write_text(json.dumps(matrix))
        config["formal_inputs"]["accuracy"]["matrix"] = formal_release.pin(matrix_path)
    if fault == "changed_frontier":
        record = config["formal_inputs"]["accuracy"]["frontier_artifacts"][0]
        record["sha256"] = "f" * 64
    if fault.startswith("wrong_frontier_"):
        accuracy = config["formal_inputs"]["accuracy"]
        path = Path(accuracy["frontier_run_directory"]) / "metrics/config.json"
        document = json.loads(path.read_text())
        field, value = ("device", other_hardware.lower()) if fault == "wrong_frontier_hardware" else ("attn_dp", 4)
        document["cluster_config"]["decode_replica_config"][field] = value
        path.write_text(json.dumps(document))
        import os
        os.utime(path, (1, 1))
        accuracy["frontier_artifacts"] = [formal_release.pin(Path(record["path"])) for record in accuracy["frontier_artifacts"]]
    with pytest.raises((ValueError, KeyError, SystemExit)):
        formal_release.validate(config)


@pytest.mark.parametrize("relative_error,passes", [(.30, True), (.3001, False)])
def test_dependency30_is_per_repeat_and_not_final10(release_inputs, relative_error, passes):
    config, root, matrix_path = release_inputs
    # Binary-exact 2.5/3.25-second endpoints make equality exactly 30%, not
    # a floating-point approximation produced by inverse endpoint arithmetic.
    path = root / "replay/client_requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        first = 2.5 if row["repeat"] == 3 else 3.25
        row["first_token_monotonic"] = row["dispatch_monotonic"] + first
        row["last_token_monotonic"] = row["dispatch_monotonic"] + first + 2.25
        row["response_monotonic"] = row["last_token_monotonic"] + .01
        row.update(ttft_ms=first * 1000, e2e_ms=(first + 2.25) * 1000, tpot_ms=2250 / 1023)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    receipt = root.parents[2] / "analysis/run_check_status.groundtruth_clean.json"
    document = json.loads(receipt.read_text())
    check = document["runs"][root.name]
    check["artifacts"] = [formal_release.pin(path) if p["path"].endswith("replay/client_requests.jsonl") else p
                          for p in check["artifacts"]]
    receipt.write_text(json.dumps(document))
    matrix = json.loads(matrix_path.read_text())
    matrix["cells"][0]["run_check"] = formal_release.pin(receipt)
    matrix_path.write_text(json.dumps(matrix))
    config["formal_inputs"]["accuracy"]["matrix"] = formal_release.pin(matrix_path)
    accuracy = config["formal_inputs"]["accuracy"]
    [truth] = (Path(accuracy["frontier_run_directory"]) / "metrics").rglob("metrics_ground_truth.jsonl")
    events = [json.loads(line) for line in truth.read_text().splitlines()]
    for event in events:
        if event["event_type"] == "request_completion":
            first = 2.5 * (1 + relative_error)
            event["first_decode_token_completed_at"] = event["arrived_at"] + first
            event["completed_at"] = event["arrived_at"] + first + 2.25
            # The simulator records client TTFT from the same two timestamps.
            event["client_ttft_ms"] = (event["first_decode_token_completed_at"] - event["arrived_at"]) * 1000
    truth.write_text("".join(json.dumps(event)+"\n" for event in events))
    accuracy["frontier_artifacts"] = [formal_release.pin(p) for p in (truth, truth.with_name("config.json"))]
    if passes:
        result = formal_release.validate(config)
        assert result["accuracy"]["reading"]["verdict"] == "FAIL"  # 10% final gate remains unchanged.
    else:
        with pytest.raises(ValueError, match="all four errors <=30%"):
            formal_release.validate(config)


def test_basic_qualification_does_not_consume_accuracy_or_readiness():
    for case_id in canonical_stage.CASES:
        assert formal_release.validate({"case_id": case_id, "canonical_replay": {"kind": "qualification"}})["status"] == "NOT_REQUIRED"


def test_formal32_requires_own_native_prerequisites_but_no_accuracy_dependency(release_inputs):
    _, root, _ = release_inputs
    config = json.loads((root / "config.json").read_text())
    config["canonical_replay"] = {"kind": "canonical"}
    with pytest.raises(ValueError, match="readiness"):
        formal_release.validate(config)
    config["formal_inputs"] = {"readiness": {"run_directory": str(root),
        "run_check": formal_release.pin(root.parents[2] / "analysis/run_check_status.groundtruth_clean.json")}}
    assert formal_release.validate(config)["status"] == "PASS"


def test_diagnostics_tools_and_settings_are_verified_in_every_lifecycle(tmp_path, monkeypatch):
    from tests.unit.test_native_pd_diagnostics import SETTINGS
    arguments = build_arguments(tmp_path, monkeypatch, 'h200_32', 'dummy_forward',
                                lambda definition: definition.update(
                                    lifecycles=dummy_forward_lifecycles(True), diagnostics=SETTINGS))
    stage = arguments.stage_dir
    canonical_stage.build(arguments)
    config = json.loads((stage / 'config.json').read_text())
    assert config['diagnostics'] == SETTINGS
    paths = {'native_pd_diagnostics.py', 'diagnostics_bootstrap/sitecustomize.py',
             'diagnostics_bootstrap/native_pd_stacks.py'}
    assert paths <= set(config['tool_hashes'])
    for row in json.loads((stage / 'preflight.json').read_text()):
        assert row['server_env_set']['STEP5_NATIVE_PD_DIAGNOSTICS'] == '/worker-local-diagnostics'
        assert row['server_env_set']['PYTHONPATH'].split(os.pathsep)[0] == str(stage / 'diagnostics_bootstrap')
    changed = copy.deepcopy(config)
    changed['diagnostics']['startup_stall_s'] += 1
    (stage / 'config.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='Diagnostics differ'):
        canonical_stage.verify(stage)
    changed = copy.deepcopy(config)
    del changed['tool_hashes']['diagnostics_bootstrap/native_pd_stacks.py']
    (stage / 'config.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='Missing staged diagnostics'):
        canonical_stage.verify(stage)
    (stage / 'config.json').write_text(json.dumps(config))
    path = stage / 'diagnostics_bootstrap/native_pd_stacks.py'
    path.write_text(path.read_text() + '\n# injected source change\n')
    with pytest.raises(ValueError, match='Staged tool hash mismatch'):
        canonical_stage.verify(stage)

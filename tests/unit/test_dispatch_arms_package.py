"""Offline checks of the DeepSeek-V4 dispatch-arm run definitions, submitter and worker."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "tests/integration/dsv4_operator_costs/dispatch_arms"
DEFINITIONS = [PACKAGE / name / "run.json" for name in ("h200_ep16", "h200_ep32")]


def load(name):
    spec = importlib.util.spec_from_file_location(f"dispatch_arms_{name}", PACKAGE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("definition", DEFINITIONS, ids=lambda path: path.parent.name)
def test_definitions_name_no_checkout_and_separate_the_price_regimes(definition):
    job = json.loads(definition.read_text())
    assert "repository" not in job
    clean, isolated, tuning = job["passes"]
    assert [p["name"] for p in job["passes"]] == ["clean", "isolated", "tuning"]
    assert len({p["master_port"] for p in job["passes"]}) == 3
    assert clean["settings"]["grid"]["eager_lane_tokens"] == [1]
    assert isolated["settings"]["grid"]["eager_lane_tokens"] == [6144, 1]
    assert "graph_tokens_per_lane" not in isolated["settings"]["grid"]
    assert {key: isolated["settings"][key] for key in
            ("warmup_calls", "repeats", "calls_per_repeat", "passes")} == {
        "warmup_calls": 5, "repeats": 100, "calls_per_repeat": 1, "passes": 3}
    assert clean["envs"] == isolated["envs"] == {}


@pytest.mark.parametrize("previous", [None, b"earlier submission\n"])
def test_dry_run_mounts_the_checkout_holding_the_submitter(tmp_path, previous):
    config = tmp_path / "run.json"
    config.write_bytes(DEFINITIONS[0].read_bytes())
    marker = tmp_path / "submission_attempt.json"
    if previous is not None:
        marker.write_bytes(previous)
    result = subprocess.run([sys.executable, "-B", str(PACKAGE / "submit.py"),
                             "--config", str(config), "--dry-run"],
                            check=True, capture_output=True, text=True, timeout=60)
    preview = json.loads(result.stdout)
    assert preview["source_mount"] == str(ROOT)
    assert f"bash {ROOT / load('submit').WORKER} {config}" in preview["command"]
    assert (marker.read_bytes() if marker.exists() else None) == previous


def node_job(tmp_path):
    job = json.loads(DEFINITIONS[0].read_text())
    job["output_dir"] = str(tmp_path / "attempt")
    config = tmp_path / "job.json"
    config.write_text(json.dumps(job))
    return job, config


def test_tuning_marker_setting_belongs_to_the_regime(tmp_path):
    worker = load("worker")
    job, _ = node_job(tmp_path)
    job["benchmark"]["record_tuning_spans"] = True
    for stage in job["passes"]:
        stage["settings"]["record_tuning_spans"] = stage["name"] != "tuning"
        config = worker.pass_benchmark(job, stage, tmp_path)
        assert config["record_tuning_spans"] is (stage["name"] == "tuning")


def run_worker(worker, monkeypatch, config, rank, inventory_error=None, launch_error=None, commands=None):
    if commands is None:
        commands = []

    def run(command, **kwargs):
        if command == ["nvidia-smi"]:
            if inventory_error is not None:
                raise inventory_error
            return subprocess.CompletedProcess(command, 0, stdout="GPU 0: NVIDIA H200\n")
        commands.append(command)
        assert kwargs["check"]
        if launch_error is not None:
            raise launch_error
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(worker.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["worker.py", "--config", str(config)])
    monkeypatch.setattr(os, "environ", {"NODE_RANK": str(rank), "NODE_COUNT": "2",
                                        "PROC_PER_NODE": "8", "MASTER_ADDR": "node0"})
    worker.main()
    return commands


def test_peers_can_join_a_fresh_attempt(tmp_path, monkeypatch):
    worker = load("worker")
    job, config = node_job(tmp_path)
    root = Path(job["output_dir"])
    (root / "clean").mkdir(parents=True)
    (root / "clean/benchmark_node1.json").write_text("{}")
    commands = run_worker(worker, monkeypatch, config, rank=0)
    assert [c[c.index("--config") + 1] for c in commands] == [
        str(root / name / "benchmark_node0.json") for name in ("clean", "isolated", "tuning")]
    assert (root / "node0_nvidia_smi.txt").read_text() == "GPU 0: NVIDIA H200\n"
    assert len(run_worker(worker, monkeypatch, config, rank=1)) == 3


@pytest.mark.parametrize("rank", [0, 1])
def test_stale_attempt_preserves_all_evidence_before_launch(tmp_path, monkeypatch, rank):
    worker = load("worker")
    job, config = node_job(tmp_path)
    root = Path(job["output_dir"])
    (root / "clean").mkdir(parents=True)
    files = ["clean/plan.json", *(f"node{r}_nvidia_smi.txt" for r in (0, 1)),
             *(f"clean/benchmark_node{r}.json" for r in (0, 1))]
    for name in files:
        (root / name).write_bytes(name.encode())
    commands = []
    with pytest.raises(FileExistsError, match="clean/plan.json"):
        run_worker(worker, monkeypatch, config, rank, commands=commands)
    assert commands == []
    assert {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()} == {
        name: name.encode() for name in files}


def test_inventory_write_failure_is_advisory_but_launch_failure_is_fatal(tmp_path, monkeypatch, capsys):
    worker = load("worker")
    job, config = node_job(tmp_path)
    (Path(job["output_dir"]) / "node0_nvidia_smi.txt").mkdir(parents=True)
    commands = []
    with pytest.raises(subprocess.CalledProcessError):
        run_worker(worker, monkeypatch, config, rank=0, commands=commands,
                   launch_error=subprocess.CalledProcessError(7, "torchrun"))
    assert len(commands) == 1 and "torch.distributed.run" in commands[0]
    assert "DISPATCH_ARMS_ADVISORY nvidia_smi" in capsys.readouterr().out


@pytest.mark.parametrize("error", [FileNotFoundError("nvidia-smi"),
                                   subprocess.CalledProcessError(9, ["nvidia-smi"])])
def test_a_failed_inventory_is_unverified_and_the_passes_still_run(tmp_path, monkeypatch, capsys, error):
    worker = load("worker")
    job, config = node_job(tmp_path)
    commands = run_worker(worker, monkeypatch, config, rank=1, inventory_error=error)
    assert len(commands) == 3
    assert (Path(job["output_dir"]) / "node1_nvidia_smi.txt").read_text().startswith("UNVERIFIED ")
    assert "DISPATCH_ARMS_ADVISORY nvidia_smi" in capsys.readouterr().out


@pytest.mark.parametrize("definition,cases", [(DEFINITIONS[0], (32, 16, 44)),
                                              (DEFINITIONS[1], (32, 64, 92))],
                         ids=["h200_ep16", "h200_ep32"])
def test_listing_prints_each_pass_with_its_settings(definition, cases):
    result = subprocess.run([sys.executable, "-B", str(PACKAGE / "worker.py"),
                             "--config", str(definition), "--list-cases"],
                            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                            check=True, capture_output=True, text=True, timeout=120)
    lines = result.stdout.splitlines()
    settings = {"clean": "warmup_calls 5 repeats 30 calls_per_repeat 10",
                "isolated": "warmup_calls 5 repeats 100 calls_per_repeat 1",
                "tuning": "warmup_calls 1 repeats 3 calls_per_repeat 1"}
    for (name, line), count, passes in zip(settings.items(), cases, (3, 3, 1)):
        start = lines.index(f"PASS {name}")
        summary = next(i for i in range(start, len(lines)) if lines[i].startswith("cases "))
        assert lines[summary - 1] == line
        assert lines[summary] == f"cases {count} passes {passes} measurements {count * passes}"
        assert summary - start - 2 == count

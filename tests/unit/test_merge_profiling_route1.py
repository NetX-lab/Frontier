"""CPU acceptance checks for admitted profiling-table merges and publication."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from types import SimpleNamespace
from pathlib import Path

import pytest

from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig
from frontier.config import ClusterConfig, MetricsConfig, ReplicaConfig, SimulationConfig, global_vars
from frontier.config.execution_time_predictor_config import RandomForrestExecutionTimePredictorConfig
from frontier.execution_time_predictor.required_compute_inputs import (
    required_compute_inputs,
    validate_required_compute_inputs,
)
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    build_single_process_topology,
    sidecar_path_for,
    write_verified_provenance_sidecar,
)
from frontier.profiling.collectives.vllm_collective_benchmark import summarize
from frontier.provenance import (
    AdmissionError,
    AdmissionPolicy,
    DeclaredInstrumentation,
    ReplayParentRef,
    StagedGenerationPublisher,
    VLLM_INSTALLED_VERSIONS,
    admit_path,
    extract_provenance_envelope,
    resolve_current_generation,
)
from frontier.types import ClusterType, MeasurementType
from tests.comparison.calibration.merge_profiling_csvs import main
from tests.comparison.calibration import run_profiling_plan

ROOT = Path(__file__).resolve().parents[2]
NETWORK_TABLE = ROOT / "data/profiling/vllm/v0.28.0/network/h800_dgx/summary.csv"
NETWORK_SHA256 = "367ca93c4bec19b003c6ea3555ad47ab524807abc6a53a46b0cbca84fea5301e"
LINEAR_ROW = {"num_tokens": "8", "time_stats.mlp_up_proj.median": "0.01"}
RUNTIME = {
    "vllm": "0.28.0", "torch": "2.9.0", "torch_cuda": "12.8",
    "triton": "3.5.0", "flashinfer-python": "0.6.0",
}


@pytest.fixture(autouse=True)
def reset_globals():
    global_vars.reset_global_vars()
    yield
    global_vars.reset_global_vars()


def publish_job(
    run: Path, source: str, rows: list[dict], *, family="linear_op", version="v0.28.0",
    device="h800", measurement="CUDA_EVENT", ending="\r\n", final_newline=True,
) -> Path:
    """Publish synthetic worker receipts, a sidecar, and a real staged generation."""
    relative = Path(source)
    publisher = StagedGenerationPublisher(run / relative.parent, family)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator=ending)
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue()
    if not final_newline:
        content = content[:-len(ending)]
    staged = publisher.stage_text(
        relative.name, content, logical_name=relative.name, measurement_family=measurement,
        flat_path=run / relative,
    )
    provider = {
        "linear_op": "vllm_unquantized_linear", "moe": "vllm_fused",
        "attention": "vllm_mla_cuda_op_log", "collectives": "nccl",
    }[family]
    mode = "offline_replay" if family == "attention" else "native"
    kind = "collective_observer" if family == "collectives" else "cuda_event_hooks"
    versions = (
        {"vllm": "0.10.2", "torch": "2.7.0", "torch_cuda": "12.4", "triton": "3.2.0", "flashinfer-python": "0.3.1"}
        if version == "v0.10.2" else dict(RUNTIME)
    )
    receipt = attest_worker_runtime(
        vllm_version_label=version, op_family=family, mode=mode, executed_provider=provider,
        declared_instrumentation=DeclaredInstrumentation(kind=kind, hooks=("synthetic_timer",)),
        worker_kind="cpu_offline" if mode == "offline_replay" else "driver",
        platform="cpu" if mode == "offline_replay" else "cuda", runtime_versions=versions,
        global_rank=0, local_rank=0, node_rank=0, node_id="synthetic-node",
        device_name=f"NVIDIA {device.upper()}", device_capability="sm90", device_uuid="GPU-synthetic",
    )
    parents = ()
    if mode == "offline_replay":
        parents = (ReplayParentRef(
            role="synthetic_gpu_log", path="synthetic.jsonl",
            sha256=hashlib.sha256(content.encode()).hexdigest(), vllm_version_label=version,
            installed_vllm_version=VLLM_INSTALLED_VERSIONS[version],
        ),)
    envelope, sidecar = write_verified_provenance_sidecar(
        primary_artifact_path=staged, vllm_version_label=version,
        platform="cpu" if mode == "offline_replay" else "cuda", op_family=family,
        producer_family=family, execution_mode=mode, measurement_family=measurement,
        launch_topology=build_single_process_topology(), participant_receipts=(receipt,),
        device_sku=device, replay_parents=parents, is_offline_reduced=bool(parents),
    )
    publisher.register_mirror(sidecar.name, sidecar_path_for(run / relative))
    publisher.commit(provenance=envelope, expected_cases=(source,))
    record_run(run, source)
    return run / relative


def record_run(run: Path, source: str):
    (run / "manifest.json").write_text(json.dumps({"invocations": [{"csvs": [{
        "path": source, "sha256": hashlib.sha256((run / source).read_bytes()).hexdigest(),
    }]}]}))
    (run / "COMPLETE").write_text("status=0\n")


def merge_args(output: Path, runs: list[Path], *tables: list[str], base: Path | None = None):
    args = ["--publish", "--output-dir", str(output)]
    for run in runs:
        args += ["--run-dir", str(run)]
    if base is not None:
        args += ["--base-dir", str(base)]
    for table in tables:
        args += ["--table", *table]
    return args


def resolved(output: Path, family="linear_op"):
    manifest, path, _ = resolve_current_generation(output, family)
    receipt = json.loads((path.parent / "merge_receipt.json").read_text())
    return manifest, path.parent, receipt


def read_rows(path: Path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames), list(reader)


@pytest.mark.parametrize("family", ["linear_op", "moe", "attention", "collectives"])
def test_two_jobs_publish_attested_generation_and_pointer(tmp_path, family):
    first, second, output = (tmp_path / name for name in ("first", "second", "merged"))
    a = publish_job(first, "out/a/table.csv", [LINEAR_ROW], family=family)
    b = publish_job(second, "out/b/table.csv", [{**LINEAR_ROW, "num_tokens": "16", "context": "decode"}], family=family)
    assert main(merge_args(output, [first, second], ["table.csv", "out/a/table.csv", "out/b/table.csv"])) == 0
    manifest, generation, receipt = resolved(output, family)
    pointer = json.loads((output / f"current.{family}").read_text())
    assert pointer["generation_id"] == manifest.generation_id == generation.name
    assert pointer["manifest_sha256"] == hashlib.sha256((generation / "manifest.json").read_bytes()).hexdigest()
    admitted = admit_path(output / "table.csv", policy=AdmissionPolicy.strict(expected_vllm_version="v0.28.0"))
    assert admitted.route == "staged_generation" and admitted.resolved_path == generation / "table.csv"
    assert len(manifest.expected_cases) == 2
    assert manifest.provenance.platform == "cpu"
    assert manifest.provenance.execution_mode == "offline_replay"
    assert manifest.provenance.executed_provider == "profiling_table_merge"
    assert manifest.provenance.runtime_versions == RUNTIME
    assert manifest.provenance.device_names == ("NVIDIA H800",)
    assert manifest.provenance.declared_instrumentation.kind == (
        "collective_observer" if family == "collectives" else "cuda_event_hooks"
    )
    inputs = [admit_path(path, policy=AdmissionPolicy.strict()) for path in (a, b)]
    expected_parents = {str(item.resolved_path) for item in inputs} | {str(item.sidecar_path) for item in inputs}
    assert {parent.path for parent in manifest.provenance.replay_parents} == expected_parents
    sources = receipt["tables"]["table.csv"]["sources"]
    assert [entry["output_rows"] for entry in sources] == [[0, 1], [1, 2]]
    assert [entry["admission"] for entry in sources] == [item.to_canonical_dict() for item in inputs]
    columns, rows = read_rows(output / "table.csv")
    assert columns == [*LINEAR_ROW, "context"]
    assert rows == [{**LINEAR_ROW, "context": ""}, {**LINEAR_ROW, "num_tokens": "16", "context": "decode"}]
    assert (output / "table_provenance.json").read_bytes() == (generation / "table_provenance.json").read_bytes()
    assert not (output / "COMPLETE").exists() and not (output / "merge_receipt.json").exists()


def test_same_relative_source_path_is_selected_by_run_and_receipt_keeps_owner(tmp_path):
    first, second, output = (tmp_path / name for name in ("first", "second", "merged"))
    source = "out/linear/linear_op.csv"
    first_source = publish_job(first, source, [LINEAR_ROW])
    second_source = publish_job(second, source, [{**LINEAR_ROW, "num_tokens": "16"}])

    assert main(merge_args(
        output, [first, second],
        ["linear_op.csv", f"@0::{source}", f"@1::{source}"],
    )) == 0

    manifest, generation, receipt = resolved(output)
    assert len(manifest.expected_cases) == 2
    entries = receipt["tables"]["linear_op.csv"]["sources"]
    assert [entry["path"] for entry in entries] == [source, source]
    assert [entry["run_dir"] for entry in entries] == [str(first), str(second)]
    assert [entry["admission"]["resolved_path"] for entry in entries] == [
        str(admit_path(first_source).resolved_path), str(admit_path(second_source).resolved_path),
    ]
    columns, rows = read_rows(generation / "linear_op.csv")
    assert columns == list(LINEAR_ROW)
    assert [row["num_tokens"] for row in rows] == ["8", "16"]
    assert [entry["output_rows"] for entry in entries] == [[0, 1], [1, 2]]


def test_unqualified_source_with_one_owner_keeps_working_with_multiple_runs(tmp_path):
    first, second, output = (tmp_path / name for name in ("first", "second", "merged"))
    source = "out/linear/linear_op.csv"
    first_source = publish_job(first, source, [LINEAR_ROW])
    publish_job(second, "out/linear/other.csv", [{**LINEAR_ROW, "num_tokens": "16"}])

    assert main(merge_args(output, [first, second], ["linear_op.csv", source])) == 0

    _, _, receipt = resolved(output)
    entry = receipt["tables"]["linear_op.csv"]["sources"][0]
    assert entry["run_dir"] == str(first)
    assert entry["admission"]["resolved_path"] == str(admit_path(first_source).resolved_path)


@pytest.mark.parametrize("timing", ["0.01", "0.02"])
def test_repeated_source_identity_always_fails(tmp_path, timing):
    first, second = tmp_path / "first", tmp_path / "second"
    publish_job(first, "a.csv", [LINEAR_ROW])
    publish_job(second, "b.csv", [{**LINEAR_ROW, "time_stats.mlp_up_proj.median": timing}])
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="b.csv:2 repeats the identity of a.csv:2"):
        main(merge_args(output, [first, second], ["linear_op.csv", "a.csv", "b.csv"]))
    assert not output.exists()


def test_network_generation_preserves_historical_bytes_and_backend_reads_extension(tmp_path):
    base_bytes = NETWORK_TABLE.read_bytes()
    assert hashlib.sha256(base_bytes).hexdigest() == NETWORK_SHA256
    columns, rows = read_rows(NETWORK_TABLE)
    sample = next(row for row in rows if row["op"] == "all_reduce" and row["group"] == "tp" and row["group_size"] == "8" and row["cuda_graph"] == "False")
    added = {**sample, "scenario": "route1_synthetic", "max_input_bytes": "98765432", "last_entry_median_us": "257.0"}
    run, output = tmp_path / "network_job", tmp_path / "network"
    source = publish_job(run, "out/network/summary.csv", [dict(reversed(list(added.items())))], family="collectives")
    assert main(merge_args(output, [run], ["summary.csv", "out/network/summary.csv"], base=NETWORK_TABLE.parent)) == 0
    content = (output / "summary.csv").read_bytes()
    assert content.startswith(base_bytes) and len(content) > len(base_bytes)
    assert read_rows(output / "summary.csv") == (columns, rows + [added])
    manifest, _, receipt = resolved(output, "collectives")
    assert len(manifest.expected_cases) == 2
    historical = admit_path(NETWORK_TABLE, policy=AdmissionPolicy.strict()).to_canonical_dict()
    assert receipt["tables"]["summary.csv"]["base"]["admission"] == historical
    assert str(sidecar_path_for(NETWORK_TABLE)) not in {parent.path for parent in manifest.provenance.replay_parents}
    assert str(admit_path(source).sidecar_path) in {parent.path for parent in manifest.provenance.replay_parents}
    assert not (output / "all_reduce.csv").exists()
    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(output / "summary.csv")),
        ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )
    assert backend.predict_allreduce(98_765_432, 8, comm_domain="ATTN_TP", cuda_graph=False) == pytest.approx(0.257)
    assert hashlib.sha256(NETWORK_TABLE.read_bytes()).hexdigest() == NETWORK_SHA256


def collective_record(tp: int) -> dict:
    tokens = 4
    return {
        "pass": 0,
        "scenario": f"ticket29_eager_tp{tp}",
        "call": "ticket29_all_reduce",
        "op": "all_reduce",
        "group": "tp",
        "group_size": tp,
        "cuda_graph": False,
        "calls_per_forward": 1,
        "calls_per_repeat": 1,
        "tokens_per_dp_rank": [tokens],
        "useful_tokens_per_dp_rank": [tokens],
        "padded_tokens_per_dp_rank": [tokens],
        "dtypes": ["bfloat16"],
        "columns": [4096],
        "concurrent_dp_rails": None,
        "participating_ranks": list(range(tp)),
        "group_ranks": [list(range(tp))],
        "shard_rows": [tokens] * tp,
        "max_input_bytes": 90_000_000 + tp * 4096,
        "max_output_bytes": 90_000_000 + tp * 4096,
        "kernels": ["ncclDevKernel_AllReduce"],
        "per_rank_call_us": [[10.0 + tp] for _ in range(tp)],
        "per_rank_launch_call_us": [[12.0 + tp] for _ in range(tp)],
        "per_rank_queue_held": [[True] for _ in range(tp)],
    }


def test_summarize_rows_run_through_plan_runner_and_publish(tmp_path, monkeypatch):
    plan_path = tmp_path / "plan.json"
    plan = {
        "environment": {
            "devices": ["NVIDIA H800"], "required_imports": [],
            "pip_install_args": [], "pip_packages": [], "pip_timeout_s": 1,
        },
        "common_args": ["--vllm_version", "v0.28.0"],
        "archive_traces_only": True,
        "invocations": [
            {
                "name": f"tp{tp}",
                "module": "frontier.profiling.collectives.vllm_collective_benchmark",
                "args": ["--config", str(tmp_path / f"tp{tp}.json")],
                "launcher": "torchrun",
                "process_count": tp,
                "timeout_s": 1,
            }
            for tp in (2, 4, 8)
        ],
    }
    plan_path.write_text(json.dumps(plan))
    paths = SimpleNamespace(
        plan=plan_path,
        frontier_tree=ROOT,
        work_dir=tmp_path / "work",
        archive_dir=tmp_path / "archive",
        evidence_dir=tmp_path / "evidence",
    )
    monkeypatch.setattr(run_profiling_plan, "parse_args", lambda: paths)
    monkeypatch.setattr(run_profiling_plan, "child_environment", lambda *args: {})
    monkeypatch.setattr(
        run_profiling_plan.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stderr="",
            stdout=json.dumps({
                "devices": ["NVIDIA H800"], "cuda_available": True,
                "python": "3.10.6", "imports": {}, "torch_cuda": "12.8",
            }),
        ),
    )
    commands = []

    def run_logged(command, log_path, timeout_s, **kwargs):
        commands.append(command)
        log_path.write_text("synthetic runner invocation\n")
        if command[0] != "torchrun":
            return {"returncode": 0, "wall_s": 0}
        tp = int(command[command.index("--nproc-per-node") + 1])
        output = Path(command[command.index("--output_dir") + 1])
        run_dir = output.parents[1]
        source = f"{output.relative_to(run_dir).as_posix()}/summary.csv"
        row = summarize(collective_record(tp))[0]
        row.update(dtypes="synthetic dtype", columns="producer diagnostic", communicator="custom")
        publish_job(run_dir, source, [row], family="collectives", ending="\n")
        (output / "plan.json").write_text(json.dumps({"config": {"gpus_per_node": 8}}))
        return {"returncode": 0, "wall_s": 0}

    monkeypatch.setattr(run_profiling_plan, "run_logged", run_logged)
    monkeypatch.setattr(run_profiling_plan.os, "chown", lambda *args: None)

    assert run_profiling_plan.main() == 0
    runner_manifest = json.loads((paths.archive_dir / "manifest.json").read_text())
    assert (paths.archive_dir / "COMPLETE").read_text() == "status=0\n"
    for tp, command, invocation in zip((2, 4, 8), commands[1:], runner_manifest["invocations"]):
        assert command[:4] == [
            "torchrun", "--nproc-per-node", str(tp), "-m",
        ]
        assert command[4] == "frontier.profiling.collectives.vllm_collective_benchmark"
        assert command[-2] == "--output_dir"
        assert Path(command[-1]) == paths.work_dir / "run" / "out" / f"tp{tp}"
        source = f"out/tp{tp}/summary.csv"
        entry = next(csv for csv in invocation["csvs"] if csv["path"] == source)
        assert entry["sha256"] == hashlib.sha256((paths.archive_dir / source).read_bytes()).hexdigest()
        with (paths.archive_dir / source).open(newline="") as handle:
            producer_rows = list(csv.DictReader(handle))
        assert len(producer_rows[0]) == 32
        assert producer_rows[0]["communicator"] == "custom"

    output = tmp_path / "network"
    sources = [f"@0::out/tp{tp}/summary.csv" for tp in (2, 4, 8)]
    assert main(merge_args(
        output, [paths.archive_dir], ["summary.csv", *sources], base=NETWORK_TABLE.parent,
    )) == 0
    published = output / "summary.csv"
    assert published.read_bytes().startswith(NETWORK_TABLE.read_bytes())
    projected_columns, projected_rows = read_rows(published)
    assert projected_columns == read_rows(NETWORK_TABLE)[0]
    assert [row["group_size"] for row in projected_rows[-3:]] == ["2", "4", "8"]
    admitted = admit_path(published, policy=AdmissionPolicy.strict())
    assert admitted.route == "staged_generation"
    manifest, generation_dir, receipt = resolved(output, "collectives")
    source_entries = receipt["tables"]["summary.csv"]["sources"]
    for tp, source_entry in zip((2, 4, 8), source_entries):
        source = f"out/tp{tp}/summary.csv"
        manifest_entry = next(
            csv for invocation in runner_manifest["invocations"] for csv in invocation["csvs"]
            if csv["path"] == source
        )
        assert source_entry["path"] == source
        assert source_entry["run_dir"] == str(paths.archive_dir)
        assert source_entry["sha256"] == manifest_entry["sha256"]
    parent_paths = {parent.path for parent in manifest.provenance.replay_parents}
    assert {
        str(admit_path(paths.archive_dir / f"out/tp{tp}/summary.csv").resolved_path)
        for tp in (2, 4, 8)
    } <= parent_paths
    assert generation_dir.name == manifest.generation_id

    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(published)),
        ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )
    for tp in (2, 4, 8):
        expected_us = 10 + tp
        assert backend.predict_allreduce(
            90_000_000 + tp * 4096, tp, comm_domain="ATTN_TP", cuda_graph=False,
        ) == pytest.approx(expected_us / 1000)


@pytest.mark.parametrize(("column", "value", "tp"), [
    ("concurrent_dp_rails", "2", 2),
    ("timing_domain", "host", 2),
    ("useful_tokens_per_dp_rank", "5", 2),
    ("padded_tokens_per_dp_rank", "5", 2),
    ("group_ranks", "[[0, 2]]", 2),
    ("group_ranks", "[[7, 8]]", 2),
    ("group_ranks", "[[0, 1], [0, 1]]", 2),
    ("group_ranks", "[[0, 1, 2]]", 3),
    ("participating_ranks", "0/2", 2),
    ("group_rows", "5", 2),
])
def test_collective_projection_rejects_backend_semantic_drift(tmp_path, column, value, tp):
    run = tmp_path / "run"
    row = summarize(collective_record(tp))[0]
    row[column] = value
    source = "out/collectives/summary.csv"
    publish_job(run, source, [row], family="collectives", ending="\n")
    (run / "out/collectives/plan.json").write_text(json.dumps({"config": {"gpus_per_node": 8}}))

    with pytest.raises(ValueError, match=column):
        main(merge_args(
            tmp_path / "network", [run], ["summary.csv", source], base=NETWORK_TABLE.parent,
        ))


def test_startup_pins_compute_and_required_compute_check_admits_it(tmp_path):
    run, output = tmp_path / "job", tmp_path / "compute"
    publish_job(run, "out/linear_op.csv", [LINEAR_ROW])
    assert main(merge_args(output, [run], ["linear_op.csv", "out/linear_op.csv"])) == 0
    predictor = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False, linear_op_input_file=str(output / "linear_op.csv"),
    )
    replica = ReplicaConfig(model_name="meta-llama/Llama-2-7b-hf", device="h800", network_device="h800_dgx")
    config = SimulationConfig(
        vllm_version="v0.28.0",
        cluster_config=ClusterConfig(replica_config=replica, execution_time_predictor_config=predictor),
        metrics_config=MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics"), write_metrics=False, store_plots=False),
    )
    snapshot = config.pin_admission_snapshot()
    admitted = snapshot.lookup(output / "linear_op.csv")
    assert admitted is not None and admitted.route == "staged_generation"
    assert admitted.producer_family == "linear_op" and admitted.executed_provider == "profiling_table_merge"
    required = required_compute_inputs(
        ClusterType.MONOLITHIC, replica, predictor, [MeasurementType.CUDA_EVENT], [], vllm_version="v0.28.0",
    )
    assert len(required) == 1 and required[0].path == str(output / "linear_op.csv")
    validate_required_compute_inputs(required, vllm_version="v0.28.0", admission_snapshot=snapshot)


@pytest.mark.parametrize("failure", ["quarantined", "unadmitted", "wrong_version"])
def test_merge_does_not_upgrade_inputs_rejected_by_strict_admission(tmp_path, failure):
    good, bad, output = (tmp_path / name for name in ("good", "bad", "merged"))
    publish_job(good, "a.csv", [LINEAR_ROW])
    name = "b.unverified_debug.csv" if failure == "quarantined" else "b.csv"
    if failure == "wrong_version":
        path = publish_job(bad, name, [{**LINEAR_ROW, "num_tokens": "16"}], version="v0.10.2")
    else:
        bad.mkdir()
        path = bad / name
        path.write_text("num_tokens,time_stats.mlp_up_proj.median\n16,0.02\n")
        record_run(bad, name)
    with pytest.raises(AdmissionError):
        admit_path(path, policy=AdmissionPolicy.strict(expected_vllm_version="v0.28.0"))
    with pytest.raises((AdmissionError, ValueError)) as error:
        main(merge_args(output, [good, bad], ["linear_op.csv", "a.csv", name]))
    assert str(path) in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize("change, field", [
    ({"family": "moe"}, "producer_family"),
    ({"device": "h200"}, "device_sku"),
    ({"measurement": "KERNEL_ONLY"}, "measurement_family"),
])
def test_disagreeing_parents_are_named_and_fail_before_publication(tmp_path, change, field):
    first, second, output = (tmp_path / name for name in ("first", "second", "merged"))
    a = publish_job(first, "a.csv", [LINEAR_ROW])
    b = publish_job(second, "b.csv", [{**LINEAR_ROW, "num_tokens": "16"}], **change)
    with pytest.raises(ValueError) as error:
        main(merge_args(output, [first, second], ["table.csv", "a.csv", "b.csv"]))
    assert field in str(error.value) and str(a) in str(error.value) and str(b) in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize("owners", [0, 2])
def test_source_must_be_recorded_by_exactly_one_named_run(tmp_path, owners):
    first, second, output = (tmp_path / name for name in ("first", "second", "merged"))
    publish_job(first, "same.csv", [LINEAR_ROW])
    publish_job(second, "same.csv" if owners else "other.csv", [LINEAR_ROW])
    source = "same.csv" if owners else "absent.csv"
    with pytest.raises(ValueError) as error:
        main(merge_args(output, [first, second], ["linear_op.csv", source]))
    assert f"recorded by {owners} runs" in str(error.value)
    assert str(first) in str(error.value) and str(second) in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize("failure", ["failed_run", "manifest_digest", "base_admission", "no_sidecar"])
def test_publication_requires_passing_run_unchanged_manifest_and_admitted_base(tmp_path, failure):
    run, output, base = (tmp_path / name for name in ("run", "merged", "base"))
    source = publish_job(run, "a.csv", [LINEAR_ROW])
    if failure == "failed_run":
        (run / "COMPLETE").write_text("status=1\n")
    elif failure == "manifest_digest":
        source.write_bytes(source.read_bytes() + b"\n")
    elif failure == "base_admission":
        base.mkdir()
        (base / "linear_op.csv").write_bytes(source.read_bytes())
    else:
        # A valid admitted generation can lack the attested sidecar needed by a reducer.
        from tests.helpers.provenance_fixtures import publish_test_generation
        publish_test_generation(run, "linear_op", {"a.csv": source.read_bytes()}, vllm_version_label="v0.28.0")
    with pytest.raises((ValueError, AdmissionError)):
        main(merge_args(output, [run], ["linear_op.csv", "a.csv"], base=base if failure == "base_admission" else None))
    assert not output.exists()


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
@pytest.mark.parametrize("final_newline", [True, False])
def test_route1_base_prefix_repeated_rows_and_existing_pointer_update(tmp_path, ending, final_newline):
    base_run, run, output = (tmp_path / name for name in ("base_job", "job", "merged"))
    base = publish_job(base_run, "linear_op.csv", [LINEAR_ROW], ending=ending, final_newline=final_newline)
    original = base.read_bytes()
    original_manifest = resolve_current_generation(base_run, "linear_op")[0]
    publish_job(run, "extra.csv", [{**LINEAR_ROW, "time_stats.mlp_up_proj.median": "0.09"}, {**LINEAR_ROW, "num_tokens": "16"}])
    assert main(merge_args(output, [run], ["linear_op.csv", "extra.csv"], base=base_run)) == 0
    merged = (output / "linear_op.csv").read_bytes()
    assert merged.startswith(original)
    assert merged[len(original):].endswith(ending.encode())
    assert read_rows(output / "linear_op.csv")[1] == [LINEAR_ROW, {**LINEAR_ROW, "num_tokens": "16"}]
    manifest, generation, receipt = resolved(output)
    repeated = receipt["tables"]["linear_op.csv"]["repeated_base_rows"]
    assert repeated == [{"location": "extra.csv:2", "base_row": 0, "measurements": {"time_stats.mlp_up_proj.median": "0.09"}}]
    assert resolve_current_generation(base_run, "linear_op")[0].generation_id == original_manifest.generation_id
    saved = {path.name: path.read_bytes() for path in generation.iterdir() if path.is_file()}
    next_run = tmp_path / "next"
    publish_job(next_run, "next.csv", [{**LINEAR_ROW, "num_tokens": "32"}])
    assert main(merge_args(output, [next_run], ["linear_op.csv", "next.csv"], base=output)) == 0
    assert resolved(output)[0].generation_id != manifest.generation_id
    assert read_rows(output / "linear_op.csv")[1][-1]["num_tokens"] == "32"
    assert {path.name: path.read_bytes() for path in generation.iterdir() if path.is_file()} == saved


def test_base_columns_must_match_and_other_base_tables_are_not_copied(tmp_path):
    base, run, output = (tmp_path / name for name in ("base", "job", "merged"))
    publish_job(base, "linear_op.csv", [LINEAR_ROW])
    (base / "unrelated.csv").write_text("left untouched\n")
    publish_job(run, "a.csv", [{**LINEAR_ROW, "num_tokens": "16", "extra_column": "1"}])
    with pytest.raises(ValueError, match="columns differ from base header"):
        main(merge_args(output, [run], ["linear_op.csv", "a.csv"], base=base))
    assert not output.exists()
    next_run = tmp_path / "next"
    publish_job(next_run, "b.csv", [{**LINEAR_ROW, "num_tokens": "16"}])
    assert main(merge_args(output, [next_run], ["linear_op.csv", "b.csv"], base=base)) == 0
    assert not (output / "unrelated.csv").exists()


@pytest.mark.parametrize("existing", ["empty", "flat_table", "missing_family"])
def test_existing_output_requires_pointers_for_every_published_family(tmp_path, existing):
    run, output = tmp_path / "job", tmp_path / "existing"
    publish_job(run, "a.csv", [LINEAR_ROW])
    if existing == "missing_family":
        publish_job(output, "moe.csv", [LINEAR_ROW], family="moe")
    else:
        output.mkdir()
        if existing == "flat_table":
            (output / "linear_op.csv").write_bytes(NETWORK_TABLE.read_bytes())
    before = {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="existing output is not a Route 1 root"):
        main(merge_args(output, [run], ["linear_op.csv", "a.csv"]))
    assert {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*") if path.is_file()} == before


def test_multiple_tables_of_one_family_share_one_generation(tmp_path):
    first, second, output = (tmp_path / name for name in ("first", "second", "merged"))
    publish_job(first, "event/a.csv", [LINEAR_ROW])
    publish_job(second, "kernel/b.csv", [LINEAR_ROW], measurement="KERNEL_ONLY")
    assert main(merge_args(output, [first, second], ["linear_op.csv", "event/a.csv"], ["linear_op_kernel_only.csv", "kernel/b.csv"])) == 0
    manifest, generation, receipt = resolved(output)
    assert set(manifest.expected_files) == {"linear_op.csv", "linear_op_kernel_only.csv"}
    assert set(manifest.expected_measurement_families) == {"CUDA_EVENT", "KERNEL_ONLY"}
    assert len(manifest.expected_cases) == 2
    assert len(list((output / "generations/linear_op").iterdir())) == 1
    assert set(receipt["tables"]) == set(manifest.expected_files)
    for name in manifest.expected_files:
        admitted = admit_path(output / name)
        assert admitted.resolved_path == generation / name
        env = extract_provenance_envelope(json.loads(admitted.sidecar_path.read_text()))
        assert env.measurement_family == manifest.expected_files[name].measurement_family


def test_repeated_run_dir_is_only_available_with_publish(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--run-dir", "first", "--run-dir", "second", "--output-dir", str(tmp_path / "merged"), "--table", "linear_op.csv", "a.csv"])
    assert "repeated --run-dir requires --publish" in capsys.readouterr().err

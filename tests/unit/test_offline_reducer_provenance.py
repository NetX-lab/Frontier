"""Comprehensive pure-CPU provenance, lineage, and quarantine tests for all 10 offline reducers."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import csv
import hashlib
import importlib
from importlib.abc import MetaPathFinder
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.profiling.common.offline_provenance import OfflineProvenanceError
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    build_single_process_topology,
    sidecar_path_for,
    write_verified_provenance_sidecar,
)
from frontier.provenance.contract import (
    DeclaredInstrumentation,
    LaunchTopology,
    ProvenanceContractError,
    VLLM_INSTALLED_VERSIONS,
)
from frontier.provenance.envelope import (
    extract_provenance_envelope,
    file_sha256,
    validate_provenance_envelope,
)


class _BlockTorchAndVllm(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in ("torch", "vllm"):
            raise ModuleNotFoundError(f"{fullname} is blocked in pure-CPU offline provenance tests")
        return None


@contextmanager
def _block_gpu_imports():
    saved = {
        name: mod
        for name, mod in sys.modules.items()
        if name == "torch" or name.startswith("torch.") or name == "vllm" or name.startswith("vllm.")
    }
    for name in saved:
        sys.modules.pop(name, None)
    blocker = _BlockTorchAndVllm()
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
        sys.modules.update(saved)


def _assert_valid_offline_sidecar(
    artifact: Path,
    *,
    expected_vllm_version: str,
    expected_provider: str,
    expected_op_family: str,
    expected_status: str = "verified",
    expected_parent_paths: tuple[Path, ...] = (),
    sidecar_override: Path | None = None,
):
    sidecar_path = sidecar_override or sidecar_path_for(artifact)
    assert sidecar_path.is_file(), f"Missing sidecar {sidecar_path}"
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    env = extract_provenance_envelope(payload)
    validate_provenance_envelope(
        env,
        require_admissible_for_timing=(expected_status in ("verified", "extrapolated")),
        allow_extrapolated=(expected_status == "extrapolated"),
    )
    assert env.is_offline_reduced is True
    assert env.platform == "cpu"
    assert env.execution_mode == "offline_replay"
    assert env.vllm_version_label == expected_vllm_version
    assert env.installed_vllm_version == VLLM_INSTALLED_VERSIONS[expected_vllm_version]
    assert env.op_family == expected_op_family
    assert env.executed_provider == expected_provider
    assert env.verification_status == expected_status

    recorded_parents = {Path(ref.path).resolve(): ref for ref in env.replay_parents}
    for parent in expected_parent_paths:
        resolved = parent.resolve()
        assert resolved in recorded_parents, f"Missing ReplayParentRef for {parent}"
        assert recorded_parents[resolved].sha256 == file_sha256(parent)
    return env


def _write_cpu_probe_pair(
    directory: Path,
    *,
    vllm_version: str = "v0.10.2",
    engine_fingerprint: str | None = "fp-cpu-probe-1",
    include_metadata: bool = True,
    step_start: float = 10.0,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    engine_path = directory / "cpu_probe.jsonl"
    stage_path = directory / "cpu_probe_pp0.jsonl"
    installed = VLLM_INSTALLED_VERSIONS[vllm_version]
    meta = {
        "kind": "probe_metadata",
        "vllm_version_label": vllm_version,
        "installed_vllm_version": installed,
        "runtime_versions": {"vllm": installed},
    }
    if engine_fingerprint is not None:
        meta["engine_fingerprint"] = engine_fingerprint
        meta["declared_instrumentation"] = {
            "kind": "cpu_probe",
            "probe_schema": "vllm_cpu_probe.v1",
            "engine_fingerprint": engine_fingerprint,
        }
    engine_rows = [
        {
            "step": 0,
            "engine_loop": "step",
            "step_start": step_start,
            "schedule_end": step_start + 0.0001,
            "execute_end": step_start + 0.00675,
            "update_end": step_start + 0.0068,
            "num_scheduled_tokens": {"a": 16},
            "num_computed_tokens": {"a": 0},
            "num_prompt_tokens": {"a": 16},
            "kv_role": None,
        },
        {
            "step": 1,
            "engine_loop": "step",
            "step_start": step_start + 0.010,
            "schedule_end": step_start + 0.0101,
            "execute_end": step_start + 0.01675,
            "update_end": step_start + 0.0168,
            "num_scheduled_tokens": {"b": 16},
            "num_computed_tokens": {"b": 0},
            "num_prompt_tokens": {"b": 16},
            "kv_role": None,
        },
    ]
    stage_rows = [
        {
            "step": i,
            "pipeline_stage_id": 0,
            "recv_start": None,
            "recv_end": None,
            "execute_start": row["step_start"] + 0.0002,
            "preprocess_end": row["step_start"] + 0.0005,
            "forward_start": row["step_start"] + 0.00055,
            "forward_context_entered": row["step_start"] + 0.0006,
            "forward_end": row["step_start"] + 0.0010,
            "sample_end": row["step_start"] + 0.0066,
            "bookkeep_end": row["step_start"] + 0.0067,
            "execute_return": row["step_start"] + 0.0068,
            "dp_allreduce_start": None,
            "dp_allreduce_end": None,
            "kv_load_start": None,
            "kv_load_end": None,
            "send_start": None,
            "send_end": None,
            "num_input_tokens": 16,
            "cudagraph_runtime_mode": "NONE",
            "num_scheduled_tokens": dict(row["num_scheduled_tokens"]),
            "forward_device_ms": 4.0,
        }
        for i, row in enumerate(engine_rows)
    ]
    e_lines = ([meta] if include_metadata else []) + engine_rows
    s_lines = ([meta] if include_metadata else []) + stage_rows
    engine_path.write_text("".join(json.dumps(r) + "\n" for r in e_lines), encoding="utf-8")
    stage_path.write_text("".join(json.dumps(r) + "\n" for r in s_lines), encoding="utf-8")
    return engine_path, stage_path


def _write_pp_stage_traces(
    directory: Path,
    *,
    vllm_version: str = "v0.28.0",
    with_metadata: bool = True,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    raw_trace = directory / "pp_stage_trace.jsonl"
    frontier_trace = directory / "frontier_op_trace.jsonl"
    installed = VLLM_INSTALLED_VERSIONS[vllm_version]
    meta = {
        "kind": "probe_metadata",
        "vllm_version_label": vllm_version,
        "installed_vllm_version": installed,
        "runtime_versions": {"vllm": installed},
        "declared_instrumentation": {"kind": "cpu_probe", "engine_fingerprint": "pp-fp-1"},
    }
    stage0 = {
        "model_name": "llama3.1-8b",
        "timestamp": 1.0,
        "batch_id": 1,
        "batch_size": 1,
        "tensor_parallel_degree": 1,
        "num_prefill_tokens": 16,
        "num_decode_tokens": 0,
        "request_ids": ["r0"],
        "pp_rank": 0,
        "pp_world_size": 2,
        "is_first_rank": True,
        "is_last_rank": False,
        "activation_bytes_per_rank": 4096,
        "recv_start_ts": None,
        "recv_end_ts": None,
        "preprocess_start_ts": 0.0,
        "preprocess_end_ts": 0.0002,
        "forward_start_ts": 0.0002,
        "forward_end_ts": 0.0010,
        "send_start_ts": 0.0010,
        "send_end_ts": 0.0014,
    }
    stage1 = {
        "model_name": "llama3.1-8b",
        "timestamp": 1.0,
        "batch_id": 1,
        "batch_size": 1,
        "tensor_parallel_degree": 1,
        "num_prefill_tokens": 16,
        "num_decode_tokens": 0,
        "request_ids": ["r0"],
        "pp_rank": 1,
        "pp_world_size": 2,
        "is_first_rank": False,
        "is_last_rank": True,
        "activation_bytes_per_rank": 4096,
        "recv_start_ts": 0.0011,
        "recv_end_ts": 0.0015,
        "preprocess_start_ts": 0.0015,
        "preprocess_end_ts": 0.0018,
        "forward_start_ts": 0.0018,
        "forward_end_ts": 0.0028,
        "send_start_ts": None,
        "send_end_ts": None,
    }
    raw_lines = ([meta] if with_metadata else []) + [stage0, stage1]
    op_row = {
        "name": "pipeline_parallel_send_recv",
        "duration_ms": 0.25,
        "meta": {"model_name": "meta-llama/Llama-3.1-8B-Instruct", "total_tokens": 16},
    }
    op_lines = ([meta] if with_metadata else []) + [op_row]
    raw_trace.write_text("".join(json.dumps(r) + "\n" for r in raw_lines), encoding="utf-8")
    frontier_trace.write_text("".join(json.dumps(r) + "\n" for r in op_lines), encoding="utf-8")
    return raw_trace, frontier_trace


def _write_collectives_run(
    directory: Path,
    *,
    vllm_version: str = "v0.28.0",
    with_sidecar: bool = True,
    with_worker_receipts: bool = False,
) -> Path:
    from tests.unit.test_collective_benchmark_helpers import _record

    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / "plan.json"
    meas_path = directory / "measurements.jsonl"
    kernels_path = directory / "kernels.jsonl"
    plan_path.write_text(json.dumps({"config": {"gpus_per_node": 8}}), encoding="utf-8")
    meas_path.write_text(
        "".join(json.dumps(r) + "\n" for r in (_record(), _record(call="d", graph=True))),
        encoding="utf-8",
    )
    kernels_path.write_text(
        "".join(json.dumps({"scenario": "s", "call": c, "kernels": ["k"]}) + "\n" for c in "cd"),
        encoding="utf-8",
    )
    if with_sidecar:
        installed = VLLM_INSTALLED_VERSIONS[vllm_version]
        runtime = {"vllm": installed}
        if with_worker_receipts:
            runtime.update({"torch": "2.9.0", "triton": "3.5.0", "flashinfer-python": "0.6.0"})
            receipt = attest_worker_runtime(
                vllm_version_label=vllm_version,
                op_family="collectives",
                mode="native",
                executed_provider="nccl",
                declared_instrumentation=DeclaredInstrumentation(
                    kind="collective_observer", hooks=("nccl",)
                ),
                platform="cuda",
                device_name="NVIDIA H200",
                device_capability="9.0",
                runtime_versions=runtime,
                global_rank=0,
                local_rank=0,
            )
            write_verified_provenance_sidecar(
                primary_artifact_path=plan_path,
                artifact_paths=(plan_path, meas_path, kernels_path),
                vllm_version_label=vllm_version,
                platform="cuda",
                op_family="collectives",
                producer_family="collectives",
                execution_mode="native",
                measurement_family="CUDA_EVENT",
                launch_topology=build_single_process_topology(),
                participant_receipts=(receipt,),
                device_sku="h200",
                allow_shared_device_uuid=True,
                sidecar_output_path=directory / "summary_provenance.json",
            )
        else:
            (directory / "summary_provenance.json").write_text(
                json.dumps(
                    {
                        "vllm_version_label": vllm_version,
                        "installed_vllm_version": installed,
                        "runtime_versions": runtime,
                        "declared_instrumentation": {
                            "kind": "collective_observer",
                            "hooks": ["nccl"],
                        },
                        "source_sha256": {
                            "plan.json": file_sha256(plan_path),
                            "measurements.jsonl": file_sha256(meas_path),
                            "kernels.jsonl": file_sha256(kernels_path),
                        },
                    }
                ),
                encoding="utf-8",
            )
    return directory


def _write_dsv4_block_run(
    directory: Path,
    grid_path: Path,
    *,
    vllm_version: str = "v0.28.0",
    with_sidecar: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    layout_path = directory / "layout.json"
    csv_path = directory / "block_operators.csv"
    trace_path = directory / "operator-kv_cache_block_zero_n-4_profile_method-record_function.trace.intervals.json"
    layout_path.write_text(json.dumps({"block_sizes": [64]}), encoding="utf-8")
    grid_path.write_text(
        json.dumps(
            {
                "num_hidden_layers": 1,
                "routed_expert_count": 8,
                "first_chunk_tokens": 64,
                "repeats": 1,
                "step_hold_us": 0,
                "warmup": 0,
                "methods": ["record_function"],
                "zero_block_counts": [4],
                "continuing_writes": [0],
                "new_requests": [0],
                "expected_layout": {"entries_per_group": [1]},
            }
        ),
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["operator", "n", "w_c", "r", "profile_method", "row_role"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow(
            {
                "operator": "kv_cache_block_zero",
                "n": "4",
                "w_c": "0",
                "r": "0",
                "profile_method": "record_function",
                "row_role": "cost",
            }
        )
    trace_path.write_text(
        json.dumps(
            [{"owner": [-1, "kv_cache_block_zero"], "step_index": 0, "activity": "memset"}]
        ),
        encoding="utf-8",
    )
    if with_sidecar:
        receipt = attest_worker_runtime(
            vllm_version_label=vllm_version,
            op_family="engine_step_ops",
            mode="native",
            executed_provider="vllm_dsv4_kv_cache_blocks",
            declared_instrumentation=DeclaredInstrumentation(
                kind="cuda_event_hooks", hooks=("record_function",)
            ),
            platform="cuda",
            device_name="NVIDIA H200",
            device_capability="9.0",
            runtime_versions={"vllm": VLLM_INSTALLED_VERSIONS[vllm_version], "torch": "2.9.0", "triton": "3.5.0"},
            global_rank=0,
            local_rank=0,
        )
        write_verified_provenance_sidecar(
            primary_artifact_path=csv_path,
            artifact_paths=(csv_path, layout_path, trace_path),
            vllm_version_label=vllm_version,
            platform="cuda",
            op_family="engine_step_ops",
            producer_family="engine_step_ops",
            execution_mode="native",
            measurement_family="RECORD_FUNCTION",
            launch_topology=build_single_process_topology(),
            participant_receipts=(receipt,),
            device_sku="h200",
            allow_shared_device_uuid=True,
        )
    return directory


def test_offline_provenance_and_reducers_are_pure_cpu_ast():
    repo_root = Path(__file__).resolve().parents[2]
    checked_modules = [
        repo_root / "frontier/profiling/common/offline_provenance.py",
        repo_root / "frontier/profiling/attention/dsa/main.py",
        repo_root / "frontier/profiling/attention/dsv4_attn/main.py",
        repo_root / "frontier/profiling/attention/dsv4_attn/replay_records.py",
        repo_root / "frontier/profiling/other_overhead/engine_step_ops/dsv4_tables.py",
        repo_root / "frontier/profiling/other_overhead/kernel_gap/dsv4_replay_gaps.py",
        repo_root / "frontier/profiling/cpu_overhead/vllm_cpu_probe.py",
        repo_root / "frontier/profiling/other_overhead/pp_stage_boundary/materialize.py",
        repo_root / "tests/integration/step5_pd/nixl_read_profile.py",
    ]
    for path in checked_modules:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in ("torch", "vllm"), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in ("torch", "vllm"), f"{path} imports from {node.module}"


def test_all_ten_offline_reducers_run_pure_cpu_with_positive_lineage_and_extrapolation(monkeypatch, tmp_path):
    with _block_gpu_imports():
        # 1. MLA attention offline import + extrapolated status inheritance
        from frontier.profiling.attention import main as attn_main
        from tests.unit.test_mla_vllm_profile_importer import _sample_rows

        mla_dir = tmp_path / "mla"
        mla_dir.mkdir()
        mla_log = mla_dir / "cuda_ops.jsonl"
        mla_log.write_text("".join(json.dumps(r) + "\n" for r in _sample_rows()), encoding="utf-8")
        mla_parent = mla_dir / "mla_parent.json"
        mla_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.28.0",
                    "installed_vllm_version": "0.28.0",
                    "runtime_versions": {"vllm": "0.28.0"},
                    "device_name": "NVIDIA H100",
                    "verification_status": "extrapolated",
                    "declared_instrumentation": {"kind": "cuda_event_hooks", "hooks": ["mla_scope"]},
                    "source_sha256": {"cuda_ops.jsonl": file_sha256(mla_log)},
                }
            ),
            encoding="utf-8",
        )
        mla_out = attn_main._run_vllm_mla_profile_import(
            SimpleNamespace(
                vllm_version="v0.28.0",
                parent_evidence=[mla_parent],
                parent_input_sha256=file_sha256(mla_log),
                vllm_mla_cuda_op_log=mla_log,
                models=["deepseek-ai/DeepSeek-V2-Lite"],
                model_arch="deepseek_v2",
                precision="BF16",
                output_dir=str(mla_dir / "out"),
                device="h100",
                profile_method="cuda_event",
                num_tensor_parallel_workers=[1],
                max_model_len=163840,
                attention_backend="FLASHINFER_MLA",
                profile_only_prefill=False,
                profile_only_decode=False,
                enable_mixed_prefill=False,
                enable_true_mixed=False,
                model_architecture_profile="generic",
            )
        )
        _assert_valid_offline_sidecar(
            mla_out,
            expected_vllm_version="v0.28.0",
            expected_provider="vllm_mla_cuda_op_log",
            expected_op_family="attention",
            expected_status="extrapolated",
            expected_parent_paths=(mla_log, mla_parent),
        )

        # 2. DSA aggregate
        from frontier.profiling.attention.dsa.main import main as dsa_main
        from frontier.profiling.attention.dsa.plan import PHASE_PREFILL
        from frontier.profiling.attention.dsa.rows import CUDA_EVENT, KERNEL_ONLY
        from tests.unit.structural_pd_harness import DSA_FIXTURE_NAME, DSA_FIXTURE_PATH, bind_dsa_model_fixture
        from tests.unit.test_dsa_attention_profiling import PLAN_ARGS, _engine_record as dsa_engine, _prefill_request, _step_records as dsa_steps

        # 4. Collectives --resummarize
        from frontier.profiling.collectives import vllm_collective_benchmark as coll

        coll_dir = _write_collectives_run(tmp_path / "coll", with_worker_receipts=True)
        coll.resummarize(coll_dir, vllm_version="v0.28.0")
        _assert_valid_offline_sidecar(
            coll_dir / "summary.csv",
            expected_vllm_version="v0.28.0",
            expected_provider="collectives_resummarize",
            expected_op_family="collectives",
            expected_parent_paths=(coll_dir / "plan.json", coll_dir / "measurements.jsonl", coll_dir / "kernels.jsonl"),
            sidecar_override=coll_dir / "summary_provenance.json",
        )

        # 5a. dsv4_tables block
        from frontier.profiling.other_overhead.engine_step_ops import dsv4_tables
        from frontier.profiling.other_overhead.engine_step_ops.schema import KV_CACHE_BLOCKS_TABLE

        monkeypatch.setattr(dsv4_tables, "write_replay_report", lambda _path: None)

        block_grid = tmp_path / "block_grid.json"
        block_dir = _write_dsv4_block_run(tmp_path / "block_run", block_grid)
        block_out = tmp_path / "block_tables"
        assert dsv4_tables.main(
            [
                "block",
                "--vllm_version", "v0.28.0",
                "--block_dir", str(block_dir),
                "--grid", str(block_grid),
                "--run_tag", "blk",
                "--output_dir", str(block_out),
            ]
        ) == 0
        _assert_valid_offline_sidecar(
            block_out / KV_CACHE_BLOCKS_TABLE,
            expected_vllm_version="v0.28.0",
            expected_provider="dsv4_tables_reduction",
            expected_op_family="engine_step_ops",
            expected_parent_paths=(block_dir / "block_operators.csv", block_dir / "layout.json", block_grid),
        )

        # 5b. dsv4_tables replay
        from frontier.profiling.other_overhead.engine_step_ops.schema import (
            INPUT_PREPARATION_TABLE,
            LOGITS_PROCESSING_OFF,
            LOGITS_PROCESSING_ON,
            SAMPLING_TABLE,
        )
        from tests.unit.test_dsv4_runner_tables import fixture as dsv4_tables_fixture

        on_dir, off_dir = tmp_path / "tables_on", tmp_path / "tables_off"
        attn_tbl = dsv4_tables_fixture(on_dir, branch=LOGITS_PROCESSING_ON)
        dsv4_tables_fixture(off_dir, branch=LOGITS_PROCESSING_OFF)
        tbl_parent = tmp_path / "tables_parent.json"
        tbl_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.28.0",
                    "installed_vllm_version": "0.28.0",
                    "runtime_versions": {"vllm": "0.28.0"},
                    "declared_instrumentation": {"kind": "cuda_event_hooks", "hooks": ["replay"]},
                    "source_sha256": {
                        str((on_dir / "dsv4_raw_e0.jsonl").resolve()): file_sha256(on_dir / "dsv4_raw_e0.jsonl"),
                        str((on_dir / "dsv4_raw_e0.runner.csv").resolve()): file_sha256(on_dir / "dsv4_raw_e0.runner.csv"),
                        str((off_dir / "dsv4_raw_e0.jsonl").resolve()): file_sha256(off_dir / "dsv4_raw_e0.jsonl"),
                        str((off_dir / "dsv4_raw_e0.runner.csv").resolve()): file_sha256(off_dir / "dsv4_raw_e0.runner.csv"),
                        str(attn_tbl.resolve()): file_sha256(attn_tbl),
                    },
                }
            ),
            encoding="utf-8",
        )
        tbl_out = tmp_path / "replay_tables"
        assert dsv4_tables.main(
            [
                "replay",
                "--vllm_version", "v0.28.0",
                "--raw_dir", str(on_dir),
                "--run_tag", "on",
                "--needs_logits_processing", "1",
                "--sampling_raw_dir", str(off_dir),
                "--sampling_run_tag", "off",
                "--sampling_needs_logits_processing", "0",
                "--attention_table", str(attn_tbl),
                "--output_dir", str(tbl_out),
                "--parent_evidence", str(tbl_parent),
            ]
        ) == 0
        for tbl_name in (INPUT_PREPARATION_TABLE, SAMPLING_TABLE):
            _assert_valid_offline_sidecar(
                tbl_out / tbl_name,
                expected_vllm_version="v0.28.0",
                expected_provider="dsv4_tables_reduction",
                expected_op_family="engine_step_ops",
                expected_parent_paths=(
                    on_dir / "dsv4_raw_e0.jsonl",
                    on_dir / "dsv4_raw_e0.runner.csv",
                    off_dir / "dsv4_raw_e0.jsonl",
                    off_dir / "dsv4_raw_e0.runner.csv",
                    attn_tbl,
                    tbl_parent,
                ),
            )

        # 6. dsv4_replay_gaps
        from frontier.profiling.other_overhead.kernel_gap import dsv4_replay_gaps
        from tests.unit.test_dsv4_replay_gaps import complete_records, write_records as write_gap_records

        (tmp_path / "gaps_raw").mkdir()
        gap_paths = write_gap_records(tmp_path / "gaps_raw", complete_records())
        gap_parent = tmp_path / "gaps_parent.json"
        gap_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.28.0",
                    "installed_vllm_version": "0.28.0",
                    "runtime_versions": {"vllm": "0.28.0", "torch": "torch version", "torch_cuda": "CUDA version"},
                    "device_name": "NVIDIA H200",
                    "declared_instrumentation": {"kind": "graph_replay_hooks", "hooks": ["cuda_graph"]},
                    "source_sha256": {p.name: file_sha256(p) for p in gap_paths},
                }
            ),
            encoding="utf-8",
        )
        gap_out = tmp_path / "gap_out"
        assert dsv4_replay_gaps.main(
            [
                "--vllm_version", "v0.28.0",
                "--raw_files", *map(str, gap_paths),
                "--output_dir", str(gap_out),
                "--device", "h200",
                "--model", "DeepSeek-V4-Flash",
                "--diagnostics_path", str(tmp_path / "gap_diag.json"),
                "--parent_evidence", str(gap_parent),
            ]
        ) == 0
        gap_csv, = [p for p in gap_out.rglob("kernel_gap.csv") if "generations" not in p.parts]
        _assert_valid_offline_sidecar(
            gap_csv,
            expected_vllm_version="v0.28.0",
            expected_provider="dsv4_replay_gaps_reduction",
            expected_op_family="kernel_gap",
            expected_parent_paths=(*gap_paths, gap_parent),
        )

        # 7. vllm_cpu_probe
        from frontier.profiling.cpu_overhead import vllm_cpu_probe

        probe_eng, probe_stg = _write_cpu_probe_pair(tmp_path / "probe", vllm_version="v0.10.2")
        eager_csv = tmp_path / "probe_out/cpu_overheads.csv"
        kernel_csv = tmp_path / "probe_out/cpu_overheads_kernel_only.csv"
        vllm_cpu_probe.main(
            [
                "--vllm_version", "v0.10.2",
                "--cpu_probe_logs", str(probe_eng),
                "--model_name", "tiny",
                "--tensor_parallel_degree", "1",
                "--profiling_precision", "BF16",
                "--scheduling_mode", "sync",
                "--eager_output_file", str(eager_csv),
                "--kernel_only_output_file", str(kernel_csv),
            ]
        )
        env_probe = _assert_valid_offline_sidecar(
            eager_csv,
            expected_vllm_version="v0.10.2",
            expected_provider="vllm_cpu_probe",
            expected_op_family="cpu_overhead",
            expected_parent_paths=(probe_eng, probe_stg),
        )
        assert env_probe.declared_instrumentation.kind == "cpu_probe"
        assert env_probe.declared_instrumentation.engine_fingerprint == "fp-cpu-probe-1"

        # 8. cpu_overhead/main.py --backend vllm WITH analytical TP extrapolation
        from frontier.profiling.cpu_overhead import main as cpu_main

        replay_input = tmp_path / "replay_tp.jsonl"
        replay_input.write_text(
            json.dumps(
                {
                    "model_name": "tiny",
                    "batch_size": 1,
                    "tensor_parallel_degree": 1,
                    "profiling_precision": "FP16",
                    "num_prefill_tokens": 256,
                    "num_decode_tokens": 3,
                    "scheduling_mode": "sync",
                    "schedule_ms": 0.1,
                    "prepare_inputs_ms": 0.2,
                    "sampler_ms": 0.3,
                    "process_model_outputs_ms": 0.4,
                    "step_wall_time_ms": 1.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        replay_digest = file_sha256(replay_input)
        replay_parent = tmp_path / "replay_parent.json"
        replay_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.28.0",
                    "installed_vllm_version": "0.28.0",
                    "runtime_versions": {"vllm": "0.28.0"},
                    "declared_instrumentation": {
                        "kind": "cpu_probe",
                        "probe_schema": "vllm_cpu_probe.v1",
                        "engine_fingerprint": replay_digest[:16],
                    },
                    "source_sha256": {replay_input.name: replay_digest},
                }
            ),
            encoding="utf-8",
        )
        cpu_out = tmp_path / "cpu_replay_extrap"
        saved_argv = sys.argv
        try:
            sys.argv = [
                "cpu_overhead",
                "--backend", "vllm",
                "--vllm_version", "v0.28.0",
                "--vllm_cpu_overhead_input_file", str(replay_input),
                "--parent_evidence", str(replay_parent),
                "--parent_input_sha256", replay_digest,
                "--models", "tiny",
                "--num_tensor_parallel_workers", "1", "2",
                "--single_node_gpu_capacity", "1",
                "--enable_analytical_tp_modeling",
                "--batch_sizes", "1",
                "--precision", "FP16",
                "--output_dir", str(cpu_out),
            ]
            cpu_main.main()
        finally:
            sys.argv = saved_argv
        extrap_csv, = cpu_out.glob("cpu_overhead/*/tiny/cpu_overhead.csv")
        env_extrap = _assert_valid_offline_sidecar(
            extrap_csv,
            expected_vllm_version="v0.28.0",
            expected_provider="vllm_cpu_replay",
            expected_op_family="cpu_overhead",
            expected_status="extrapolated",
            expected_parent_paths=(replay_input, replay_parent),
        )
        assert env_extrap.extrapolation.has_extrapolated_rows is True
        assert env_extrap.extrapolation.extrapolated_row_count == 1
        assert env_extrap.extrapolation.extrapolation_method == "analytical_tp_scaling"
        assert env_extrap.extrapolation.extrapolated_keys == ("tp=2",)

        # 9. nixl_read_profile.py
        from frontier.kv_cache_transfer.nixl_read_cost import NixlReadCost
        from tests.integration.step5_pd import nixl_read_profile

        logs_dir = tmp_path / "nixl_nodes"
        for node in ("n0", "n1"):
            (logs_dir / node).mkdir(parents=True)
            (logs_dir / node / "server.log").write_text(
                "[metrics.py:1] KV Transfer metrics: Num successful transfers=4, "
                "Num failed transfers=0, Avg xfer time (ms)=3.5, Avg MB per transfer=0.062\n",
                encoding="utf-8",
            )
        # Compute exact expected MiB payload cleanly using Nixl helper:
        from frontier.attention.memory import AttentionKVCacheSelection, get_attention_kv_transfer_payload
        from frontier.attention.step5_memory import resolve_step5_kv_cache_capacity
        from frontier.config import ReplicaConfig
        from tests.integration.step5_pd.frontier_workload import CASES, DEVICES, MODEL

        topo_cfg = CASES["h200_32"]
        dev, net_dev = DEVICES[topo_cfg["gpu_type"]]
        tp = nixl_read_profile.ENGINE["tensor_parallel_size"]
        dp = topo_cfg["data_parallel_size"]
        blk = nixl_read_profile.ENGINE["block_size"]
        rep = ReplicaConfig(
            model_name=MODEL, device=dev, network_device=net_dev,
            attn_tensor_parallel_size=tp, attn_dp=dp, moe_tensor_parallel_size=1,
            moe_expert_parallel_size=tp * dp, attention_backend="STEP5_DSA", kv_cache_dtype="auto",
        )
        cap = resolve_step5_kv_cache_capacity(
            rep.model_config, blk, AttentionKVCacheSelection.from_replica(rep, block_size=blk)
        )
        pref = (6144 - 1) // blk * blk
        pay = get_attention_kv_transfer_payload(
            rep.model_config, cap, prompt_tokens=pref, tensor_parallel_size=tp,
            target_reserved_blocks=len(cap.groups) * (pref // blk),
        )
        avg_mib = round(pay.transfer_bytes_per_rank / 2**20, 3)
        for node in ("n0", "n1"):
            (logs_dir / node / "server.log").write_text(
                f"[metrics.py:1] KV Transfer metrics: Num successful transfers=4, "
                f"Num failed transfers=0, Avg xfer time (ms)=3.5, Avg MB per transfer={avg_mib}\n",
                encoding="utf-8",
            )
        nixl_parent = tmp_path / "nixl_parent.json"
        nixl_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "step-5-preview",
                    "installed_vllm_version": VLLM_INSTALLED_VERSIONS["step-5-preview"],
                    "runtime_versions": {"vllm": VLLM_INSTALLED_VERSIONS["step-5-preview"]},
                    "declared_instrumentation": {"kind": "none"},
                    "server_logs": [
                        {"node": node, "sha256": file_sha256(logs_dir / node / "server.log")}
                        for node in ("n0", "n1")
                    ],
                }
            ),
            encoding="utf-8",
        )
        nixl_out = tmp_path / "nixl_read_cost.json"
        assert nixl_read_profile.main(
            [
                "--vllm-version", "step-5-preview",
                "--case", "h200_32",
                "--server-logs", str(logs_dir),
                "--prompt-tokens", "6144",
                "--profile-identity", "pure-cpu-id",
                "--expected-nodes", "2",
                "--expected-node-ids", "n0", "n1",
                "--parent-evidence", str(nixl_parent),
                "--output", str(nixl_out),
            ]
        ) == 0
        NixlReadCost.from_file(nixl_out)
        env_nixl = _assert_valid_offline_sidecar(
            nixl_out,
            expected_vllm_version="step-5-preview",
            expected_provider="nixl_read_profile_log_reduction",
            expected_op_family="nixl_kv_read",
            expected_parent_paths=(logs_dir / "n0/server.log", logs_dir / "n1/server.log", nixl_parent),
        )
        assert set(env_nixl.observed_nodes) == {"n0", "n1"}

        # 10. pp_stage_boundary/materialize.py (CSV schema intact + sidecar emitted)
        from frontier.profiling.other_overhead.pp_stage_boundary import materialize as pp_mat
        from frontier.profiling.other_overhead.pp_stage_boundary.schema import PP_STAGE_BOUNDARY_REQUIRED_COLUMNS

        pp_raw, pp_op = _write_pp_stage_traces(tmp_path / "pp_traces", vllm_version="v0.28.0")
        pp_csv = tmp_path / "pp_out/pp_stage_boundary.csv"
        assert pp_mat.main(
            [
                "--vllm_version", "v0.28.0",
                "--kind", "stage_boundary",
                "--raw_trace_jsonl", str(pp_raw),
                "--frontier_op_trace_jsonl", str(pp_op),
                "--output_csv", str(pp_csv),
            ]
        ) == 0
        pp_df = pd.read_csv(pp_csv)
        assert tuple(pp_df.columns) == PP_STAGE_BOUNDARY_REQUIRED_COLUMNS
        _assert_valid_offline_sidecar(
            pp_csv,
            expected_vllm_version="v0.28.0",
            expected_provider="pp_stage_boundary_materialize",
            expected_op_family="pp_stage_boundary",
            expected_parent_paths=(pp_raw, pp_op),
        )


def test_dsa_and_dsv4_offline_lineage_pure_cpu(monkeypatch, tmp_path):
    with _block_gpu_imports():
        from frontier.profiling.attention.dsa.main import (
            build_parser as dsa_build_parser,
            build_plan as dsa_build_plan,
            main as dsa_main,
        )
        from frontier.profiling.attention.dsa.plan import PHASE_PREFILL
        from frontier.profiling.attention.dsa.rows import CUDA_EVENT, KERNEL_ONLY
        from frontier.profiling.attention.dsv4_attn import main as dsv4_main_mod
        from tests.unit.test_dsv4_graph_bridge_check import bridge
        from tests.unit.structural_pd_harness import bind_dsa_model_fixture
        from tests.unit.test_dsa_attention_profiling import PLAN_ARGS as DSA_PLAN_ARGS, _engine_record as dsa_eng, _prefill_request, _step_records as dsa_steps
        from tests.unit.test_dsv4_attention_profiling import PLAN_ARGS as DSV4_PLAN_ARGS
        from tests.unit.test_dsv4_replay_rows import MODE, saved_records

        bind_dsa_model_fixture(monkeypatch)

        # DSA aggregate with worker_receipts embedded in raw JSONL
        dsa_plan = dsa_build_plan(dsa_build_parser().parse_args(["plan", *DSA_PLAN_ARGS]))
        dsa_raw_dir = tmp_path / "dsa_raw"
        dsa_raw_dir.mkdir()
        dsa_raw_paths = []
        for eng_spec in dsa_plan.engines:
            idx = eng_spec.engine_index
            receipt = attest_worker_runtime(
                vllm_version_label="v0.28.0",
                op_family="dsa_attention",
                mode="native",
                executed_provider="vllm_dsa_native",
                declared_instrumentation=DeclaredInstrumentation(kind="module_hooks", hooks=("scope",)),
                platform="cuda",
                device_name="NVIDIA H800",
                device_capability="sm90",
                runtime_versions={"vllm": "0.28.0", "torch": "2.9.0", "triton": "3.5.0", "flashinfer-python": "0.6.0"},
                global_rank=0,
                local_rank=0,
                node_id="gpu-node-0",
            )
            eng = dict(
                dsa_eng(engine_index=idx, chunk_budget=eng_spec.chunk_budget),
                vllm_version_label="v0.28.0",
                worker_receipts=[receipt.to_dict()],
                launch_topology=build_single_process_topology().to_dict(),
            )
            recs = [eng]
            recs += dsa_steps(dsa_plan, CUDA_EVENT, 0, _prefill_request(1024, 0), f"e{idx}", PHASE_PREFILL, 1.0)
            recs += dsa_steps(dsa_plan, KERNEL_ONLY, 0, _prefill_request(1024, 0), f"e{idx}", PHASE_PREFILL, 0.5)
            for step_rec in recs[1:]:
                step_rec["engine_index"] = idx
            p = dsa_raw_dir / f"dsa_raw_e{idx}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
            dsa_raw_paths.append(p)
        dsa_out = tmp_path / "dsa_out"
        dsa_main(
            [
                "aggregate",
                *DSA_PLAN_ARGS,
                "--raw_dir", str(dsa_raw_dir),
                "--output_root", str(dsa_out),
                "--device", "h800",
                "--source_revision", "abc1234",
                "--model_config_revision", "rev",
            ]
        )
        dsa_csv, = [p for p in dsa_out.rglob("attention.csv") if "generations" not in p.parts]
        _assert_valid_offline_sidecar(
            dsa_csv,
            expected_vllm_version="v0.28.0",
            expected_provider="dsa_aggregate",
            expected_op_family="dsa_attention",
            expected_parent_paths=tuple(dsa_raw_paths),
        )

        # DSV4 graph replay aggregate
        dsv4_plan = dsv4_main_mod.build_plan(
            dsv4_main_mod.build_parser().parse_args(["plan", *DSV4_PLAN_ARGS, *bridge.graph_mode_flags(MODE, (1, 2, 4, 8))])
        )
        dsv4_raw_dir = tmp_path / "dsv4_raw"
        dsv4_raw_dir.mkdir()
        dsv4_raw_paths = []
        for eng_spec in dsv4_plan.engines:
            idx = eng_spec.engine_index
            rec = saved_records(dsv4_plan, engine_index=idx)
            rec_engine = dict(rec.engine, chunk_budget=eng_spec.chunk_budget)
            raw_file = dsv4_raw_dir / f"dsv4_raw_e{idx}.jsonl"
            raw_file.write_text(
                "".join(json.dumps(r) + "\n" for r in (rec_engine, *rec.steps, *rec.calls, *rec.intervals)),
                encoding="utf-8",
            )
            dsv4_raw_paths.append(raw_file)
            receipt = attest_worker_runtime(
                vllm_version_label="v0.28.0",
                op_family="dsv4_attention",
                mode="graph_replay",
                executed_provider="vllm_dsv4_graph_replay",
                declared_instrumentation=DeclaredInstrumentation(kind="graph_replay_hooks", hooks=("cuda_graph",)),
                platform="cuda",
                device_name=rec.engine["device_name"],
                device_capability=rec.engine["device_capability"],
                runtime_versions={"vllm": "0.28.0", "torch": "2.9.0", "torch_cuda": "12.8", "triton": "3.5.0", "flashinfer-python": "0.6.0"},
                global_rank=0,
                local_rank=0,
            )
            write_verified_provenance_sidecar(
                primary_artifact_path=raw_file,
                artifact_paths=(raw_file,),
                vllm_version_label="v0.28.0",
                platform="cuda",
                op_family="dsv4_attention",
                producer_family="dsv4_attention",
                execution_mode="graph_replay",
                measurement_family="RAW_REPLAY_RECORDS",
                launch_topology=build_single_process_topology(),
                participant_receipts=(receipt,),
                device_sku="h200",
                allow_shared_device_uuid=True,
            )
        dsv4_out = tmp_path / "dsv4_out"
        dsv4_main_mod.main(
            [
                "aggregate",
                *DSV4_PLAN_ARGS,
                *bridge.graph_mode_flags(MODE, (1, 2, 4, 8)),
                "--raw_dir", str(dsv4_raw_dir),
                "--output_root", str(dsv4_out),
                "--device", "h200",
                "--source_revision", "abc1234",
                "--model_config_revision", "rev",
            ]
        )
        dsv4_csv, = [p for p in dsv4_out.rglob("*.csv") if "generations" not in p.parts]
        _assert_valid_offline_sidecar(
            dsv4_csv,
            expected_vllm_version="v0.28.0",
            expected_provider="dsv4_aggregate",
            expected_op_family="dsv4_attention",
            expected_parent_paths=tuple(dsv4_raw_paths),
        )


def test_fail_closed_rejections_across_offline_reducers(tmp_path):
    with _block_gpu_imports():
        from frontier.profiling.attention import main as attn_main
        from frontier.profiling.collectives import vllm_collective_benchmark as coll
        from frontier.profiling.cpu_overhead import vllm_cpu_probe
        from frontier.profiling.other_overhead.engine_step_ops import dsv4_tables
        from frontier.profiling.other_overhead.kernel_gap import dsv4_replay_gaps
        from frontier.profiling.other_overhead.pp_stage_boundary import materialize as pp_mat
        from tests.unit.test_dsv4_replay_gaps import complete_records, write_records as write_gap_records
        from tests.unit.test_mla_vllm_profile_importer import _sample_rows

        # 1. Missing mandatory parent evidence fails closed
        bare_probe_eng, _ = _write_cpu_probe_pair(tmp_path / "bare_probe", include_metadata=False)
        with pytest.raises(OfflineProvenanceError, match="parent provenance|engine_fingerprint|cpu_probe"):
            vllm_cpu_probe.main(
                [
                    "--vllm_version", "v0.10.2",
                    "--cpu_probe_logs", str(bare_probe_eng),
                    "--model_name", "tiny",
                    "--tensor_parallel_degree", "1",
                    "--profiling_precision", "BF16",
                    "--scheduling_mode", "sync",
                    "--eager_output_file", str(tmp_path / "bare_out/e.csv"),
                    "--kernel_only_output_file", str(tmp_path / "bare_out/k.csv"),
                ]
            )
        assert not (tmp_path / "bare_out/e.csv").exists()

        bare_mla = tmp_path / "bare_mla.jsonl"
        bare_mla.write_text("".join(json.dumps(r) + "\n" for r in _sample_rows()), encoding="utf-8")
        with pytest.raises(OfflineProvenanceError, match="parent provenance"):
            attn_main._run_vllm_mla_profile_import(
                SimpleNamespace(
                    vllm_version="v0.28.0",
                    vllm_mla_cuda_op_log=bare_mla,
                    models=["deepseek-ai/DeepSeek-V2-Lite"],
                    model_arch="deepseek_v2",
                    precision="BF16",
                    output_dir=str(tmp_path / "bare_mla_out"),
                    device="h100",
                    profile_method="cuda_event",
                    num_tensor_parallel_workers=[1],
                    max_model_len=163840,
                    attention_backend="FLASHINFER_MLA",
                    profile_only_prefill=False,
                    profile_only_decode=False,
                    enable_mixed_prefill=False,
                    enable_true_mixed=False,
                    model_architecture_profile="generic",
                )
            )

        bare_coll = _write_collectives_run(tmp_path / "bare_coll", with_sidecar=False)
        with pytest.raises(OfflineProvenanceError, match="vllm_version|parent provenance"):
            coll.resummarize(bare_coll, vllm_version="v0.28.0")

        bare_pp_raw, bare_pp_op = _write_pp_stage_traces(tmp_path / "bare_pp", with_metadata=False)
        with pytest.raises(OfflineProvenanceError, match="parent provenance"):
            pp_mat.materialize_pp_stage_boundary_csv(
                raw_trace_jsonl=bare_pp_raw,
                frontier_op_trace_jsonl=bare_pp_op,
                output_csv=tmp_path / "bare_pp_out/out.csv",
                vllm_version="v0.28.0",
            )

        bare_grid = tmp_path / "bare_grid.json"
        bare_blk = _write_dsv4_block_run(tmp_path / "bare_blk", bare_grid, with_sidecar=False)
        with pytest.raises(OfflineProvenanceError, match="parent provenance"):
            dsv4_tables.main(
                [
                    "block",
                    "--vllm_version", "v0.28.0",
                    "--block_dir", str(bare_blk),
                    "--grid", str(bare_grid),
                    "--run_tag", "blk",
                    "--output_dir", str(tmp_path / "bare_blk_out"),
                ]
            )

        # 2. Mixed-build inputs (conflicting vllm_version_label / engine_fingerprint / runtime_fingerprint)
        eng0, _ = _write_cpu_probe_pair(tmp_path / "mix/dp0", vllm_version="v0.10.2", engine_fingerprint="fp-a", step_start=10.0)
        eng1, _ = _write_cpu_probe_pair(tmp_path / "mix/dp1", vllm_version="v0.10.2", engine_fingerprint="fp-b", step_start=11.0)
        with pytest.raises(OfflineProvenanceError, match="Mixed engine_fingerprint"):
            vllm_cpu_probe.main(
                [
                    "--vllm_version", "v0.10.2",
                    "--cpu_probe_logs", str(eng0), str(eng1),
                    "--model_name", "tiny",
                    "--tensor_parallel_degree", "1",
                    "--profiling_precision", "BF16",
                    "--scheduling_mode", "sync",
                    "--eager_output_file", str(tmp_path / "mix_out/e.csv"),
                    "--kernel_only_output_file", str(tmp_path / "mix_out/k.csv"),
                ]
            )

        # Conflicting vllm version in parent evidence vs CLI
        wrong_ver_parent = tmp_path / "wrong_ver.json"
        wrong_ver_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.10.2",
                    "installed_vllm_version": "0.10.2",
                    "runtime_versions": {"vllm": "0.10.2"},
                    "declared_instrumentation": {"kind": "cuda_event_hooks", "hooks": ["mla_scope"]},
                    "source_sha256": {"bare_mla.jsonl": file_sha256(bare_mla)},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(OfflineProvenanceError, match="Mixed-build"):
            attn_main._run_vllm_mla_profile_import(
                SimpleNamespace(
                    vllm_version="v0.28.0",
                    parent_evidence=[wrong_ver_parent],
                    vllm_mla_cuda_op_log=bare_mla,
                    models=["deepseek-ai/DeepSeek-V2-Lite"],
                    model_arch="deepseek_v2",
                    precision="BF16",
                    output_dir=str(tmp_path / "wrong_ver_out"),
                    device="h100",
                    profile_method="cuda_event",
                    num_tensor_parallel_workers=[1],
                    max_model_len=163840,
                    attention_backend="FLASHINFER_MLA",
                    profile_only_prefill=False,
                    profile_only_decode=False,
                    enable_mixed_prefill=False,
                    enable_true_mixed=False,
                    model_architecture_profile="generic",
                )
            )

        # 3. Tampered parent digest fails closed
        tamper_coll = _write_collectives_run(tmp_path / "tamper_coll")
        tampered_meas = (tamper_coll / "measurements.jsonl").read_text(encoding="utf-8").replace("1.0", "2.0", 1)
        (tamper_coll / "measurements.jsonl").write_text(tampered_meas, encoding="utf-8")
        with pytest.raises(OfflineProvenanceError, match="Parent digest mismatch"):
            coll.resummarize(tamper_coll, vllm_version="v0.28.0")

        # 4. Unverified / quarantined parent status fails closed
        quar_parent = tmp_path / "quar_parent.json"
        quar_parent.write_text(
            json.dumps(
                {
                    "quarantined": True,
                    "verification_status": "unverified_debug",
                    "vllm_version_label": "v0.28.0",
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(OfflineProvenanceError, match="quarantined|unverified|non-admissible"):
            pp_mat.materialize_pp_stage_boundary_csv(
                raw_trace_jsonl=bare_pp_raw,
                frontier_op_trace_jsonl=bare_pp_op,
                output_csv=tmp_path / "quar_pp_out/out.csv",
                vllm_version="v0.28.0",
                parent_evidence=[quar_parent],
            )

        # 5. Missing expected_nodes / expected_cells / rank fails closed
        ok_eng, _ = _write_cpu_probe_pair(tmp_path / "cell_probe", vllm_version="v0.10.2")
        with pytest.raises(OfflineProvenanceError, match="Cell completeness mismatch"):
            vllm_cpu_probe.main(
                [
                    "--vllm_version", "v0.10.2",
                    "--cpu_probe_logs", str(ok_eng),
                    "--expected_cells", "pp0", "pp1",
                    "--model_name", "tiny",
                    "--tensor_parallel_degree", "1",
                    "--profiling_precision", "BF16",
                    "--scheduling_mode", "sync",
                    "--eager_output_file", str(tmp_path / "cell_out/e.csv"),
                    "--kernel_only_output_file", str(tmp_path / "cell_out/k.csv"),
                ]
            )

        (tmp_path / "rank_gap_raw").mkdir()
        gap_paths = write_gap_records(tmp_path / "rank_gap_raw", complete_records())
        rank_parent = tmp_path / "rank_parent.json"
        rank_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.28.0",
                    "installed_vllm_version": "0.28.0",
                    "runtime_versions": {"vllm": "0.28.0", "torch": "torch version", "torch_cuda": "CUDA version"},
                    "device_name": "NVIDIA H200",
                    "declared_instrumentation": {"kind": "graph_replay_hooks", "hooks": ["cuda_graph"]},
                    "launch_topology": LaunchTopology(
                        launcher="torchrun",
                        world_size=2,
                        nproc_per_node=2,
                        expected_participant_ranks=(0, 1),
                    ).to_dict(),
                    "source_sha256": {p.name: file_sha256(p) for p in gap_paths},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(OfflineProvenanceError, match="Missing expected rank"):
            dsv4_replay_gaps.main(
                [
                    "--vllm_version", "v0.28.0",
                    "--raw_files", *map(str, gap_paths),
                    "--output_dir", str(tmp_path / "rank_gap_out"),
                    "--device", "h200",
                    "--model", "DeepSeek-V4-Flash",
                    "--diagnostics_path", str(tmp_path / "rank_gap_diag.json"),
                    "--parent_evidence", str(rank_parent),
                ]
            )

        # 6. Missing engine_fingerprint on cpu_probe fails closed
        no_fp_eng, _ = _write_cpu_probe_pair(tmp_path / "no_fp_probe", vllm_version="v0.10.2", engine_fingerprint=None)
        with pytest.raises(OfflineProvenanceError, match="engine_fingerprint|cpu_probe"):
            vllm_cpu_probe.main(
                [
                    "--vllm_version", "v0.10.2",
                    "--cpu_probe_logs", str(no_fp_eng),
                    "--model_name", "tiny",
                    "--tensor_parallel_degree", "1",
                    "--profiling_precision", "BF16",
                    "--scheduling_mode", "sync",
                    "--eager_output_file", str(tmp_path / "nofp_out/e.csv"),
                    "--kernel_only_output_file", str(tmp_path / "nofp_out/k.csv"),
                ]
            )


def test_allow_unverified_runtime_quarantine_and_official_path_rejection(monkeypatch, tmp_path):
    with _block_gpu_imports():
        from frontier.profiling.collectives import vllm_collective_benchmark as coll
        from frontier.profiling.cpu_overhead import main as cpu_main
        from frontier.profiling.cpu_overhead import vllm_cpu_probe
        from frontier.profiling.other_overhead.kernel_gap import dsv4_replay_gaps
        from frontier.profiling.other_overhead.pp_stage_boundary import materialize as pp_mat
        from tests.unit.test_dsv4_replay_gaps import complete_records, write_records as write_gap_records

        bare_probe_eng, _ = _write_cpu_probe_pair(tmp_path / "q_probe", include_metadata=False)

        # Rejects data/profiling/vllm/ even with --allow_unverified_runtime
        official_eager = tmp_path / "data/profiling/vllm/v0.10.2/cpu_overhead/e.csv"
        official_kernel = tmp_path / "data/profiling/vllm/v0.10.2/cpu_overhead/k.csv"
        with pytest.raises(ProvenanceContractError, match="data/profiling/vllm"):
            vllm_cpu_probe.main(
                [
                    "--vllm_version", "v0.10.2",
                    "--allow_unverified_runtime",
                    "--cpu_probe_logs", str(bare_probe_eng),
                    "--model_name", "tiny",
                    "--tensor_parallel_degree", "1",
                    "--profiling_precision", "BF16",
                    "--scheduling_mode", "sync",
                    "--eager_output_file", str(official_eager),
                    "--kernel_only_output_file", str(official_kernel),
                ]
            )
        assert not (tmp_path / "data/profiling/vllm").exists()

        # Outside data/profiling/vllm/, writes ONLY *.unverified_debug.json and suppresses CSVs + sidecars
        q_probe_dir = tmp_path / "quar_probe_out"
        vllm_cpu_probe.main(
            [
                "--vllm_version", "v0.10.2",
                "--allow_unverified_runtime",
                "--cpu_probe_logs", str(bare_probe_eng),
                "--model_name", "tiny",
                "--tensor_parallel_degree", "1",
                "--profiling_precision", "BF16",
                "--scheduling_mode", "sync",
                "--eager_output_file", str(q_probe_dir / "cpu_overheads.csv"),
                "--kernel_only_output_file", str(q_probe_dir / "cpu_overheads_kernel_only.csv"),
            ]
        )
        assert [p.name for p in q_probe_dir.rglob("*") if p.is_file()] == ["cpu_overheads.unverified_debug.json"]
        q_payload = json.loads((q_probe_dir / "cpu_overheads.unverified_debug.json").read_text(encoding="utf-8"))
        assert q_payload["quarantined"] is True
        assert q_payload["verification_status"] == "unverified_debug"

        # Collectives --resummarize quarantine suppresses summary CSVs & sidecar
        q_coll = _write_collectives_run(tmp_path / "quar_coll", with_sidecar=False)
        coll.resummarize(q_coll, vllm_version="v0.28.0", allow_unverified_runtime=True)
        assert not (q_coll / "summary.csv").exists()
        assert not (q_coll / "summary_provenance.json").exists()
        assert (q_coll / "summary.unverified_debug.json").is_file()

        # dsv4_replay_gaps quarantine suppresses kernel_gap.csv, sidecar, and diagnostics.json
        (tmp_path / "q_gap_raw").mkdir()
        gap_paths = write_gap_records(tmp_path / "q_gap_raw", complete_records())
        q_gap_out = tmp_path / "quar_gap_out"
        q_gap_diag = tmp_path / "quar_gap_out/diagnostics.json"
        assert dsv4_replay_gaps.main(
            [
                "--vllm_version", "v0.28.0",
                "--allow_unverified_runtime",
                "--raw_files", *map(str, gap_paths),
                "--output_dir", str(q_gap_out),
                "--device", "h200",
                "--model", "DeepSeek-V4-Flash",
                "--diagnostics_path", str(q_gap_diag),
            ]
        ) == 0
        assert [p.name for p in q_gap_out.rglob("*") if p.is_file()] == ["kernel_gap.unverified_debug.json"]

        # pp_stage_boundary quarantine suppresses CSV & sidecar
        bare_pp_raw, bare_pp_op = _write_pp_stage_traces(tmp_path / "q_pp_traces", with_metadata=False)
        q_pp_dir = tmp_path / "quar_pp_out"
        pp_mat.materialize_pp_stage_boundary_csv(
            raw_trace_jsonl=bare_pp_raw,
            frontier_op_trace_jsonl=bare_pp_op,
            output_csv=q_pp_dir / "pp_stage_boundary.csv",
            vllm_version="v0.28.0",
            allow_unverified_runtime=True,
        )
        assert [p.name for p in q_pp_dir.rglob("*") if p.is_file()] == ["pp_stage_boundary.unverified_debug.json"]

        # cpu_overhead/main.py --backend vllm quarantine suppresses CSV & sidecar
        replay_in = tmp_path / "q_replay.jsonl"
        replay_in.write_text(
            json.dumps(
                {
                    "model_name": "tiny",
                    "batch_size": 1,
                    "tensor_parallel_degree": 1,
                    "profiling_precision": "FP16",
                    "num_prefill_tokens": 256,
                    "num_decode_tokens": 3,
                    "scheduling_mode": "sync",
                    "schedule_ms": 0.1,
                    "prepare_inputs_ms": 0.2,
                    "sampler_ms": 0.3,
                    "process_model_outputs_ms": 0.4,
                    "step_wall_time_ms": 1.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        q_cpu_out = tmp_path / "quar_cpu_out"
        saved_argv = sys.argv
        try:
            sys.argv = [
                "cpu_overhead",
                "--backend", "vllm",
                "--vllm_version", "v0.28.0",
                "--allow_unverified_runtime",
                "--vllm_cpu_overhead_input_file", str(replay_in),
                "--models", "tiny",
                "--num_tensor_parallel_workers", "1",
                "--batch_sizes", "1",
                "--precision", "FP16",
                "--output_dir", str(q_cpu_out),
            ]
            cpu_main.main()
        finally:
            sys.argv = saved_argv
        q_cpu_files = [p.name for p in q_cpu_out.rglob("*") if p.is_file()]
        assert q_cpu_files == ["cpu_overhead.unverified_debug.json"]

        # Remaining 5 reducers: official data/profiling/vllm/ rejection + non-official quarantine suppression
        from frontier.profiling.attention import main as attn_main
        from frontier.profiling.attention.dsa.main import main as dsa_main
        from frontier.profiling.attention.dsv4_attn import main as dsv4_main_mod
        from frontier.profiling.other_overhead.engine_step_ops import dsv4_tables
        from tests.integration.step5_pd import nixl_read_profile
        from tests.unit.structural_pd_harness import bind_dsa_model_fixture
        from tests.unit.test_mla_vllm_profile_importer import _sample_rows

        bind_dsa_model_fixture(monkeypatch)

        # MLA offline import quarantine
        bare_mla = tmp_path / "q_mla.jsonl"
        bare_mla.write_text("".join(json.dumps(r) + "\n" for r in _sample_rows()), encoding="utf-8")
        mla_ns = lambda out_dir: SimpleNamespace(
            vllm_version="v0.28.0",
            allow_unverified_runtime=True,
            vllm_mla_cuda_op_log=bare_mla,
            models=["deepseek-ai/DeepSeek-V2-Lite"],
            model_arch="deepseek_v2",
            precision="BF16",
            output_dir=str(out_dir),
            device="h100",
            profile_method="cuda_event",
            num_tensor_parallel_workers=[1],
            max_model_len=163840,
            attention_backend="FLASHINFER_MLA",
            profile_only_prefill=False,
            profile_only_decode=False,
            enable_mixed_prefill=False,
            enable_true_mixed=False,
            model_architecture_profile="generic",
        )
        with pytest.raises(ProvenanceContractError, match="data/profiling/vllm"):
            attn_main._run_vllm_mla_profile_import(mla_ns(tmp_path / "data/profiling/vllm/v0.28.0"))
        q_mla_out = tmp_path / "quar_mla_out"
        attn_main._run_vllm_mla_profile_import(mla_ns(q_mla_out))
        assert [p.name for p in q_mla_out.rglob("*") if p.is_file()] == ["attention.unverified_debug.json"]

        # dsv4_tables block quarantine
        q_blk_grid = tmp_path / "q_blk_grid.json"
        q_blk_dir = _write_dsv4_block_run(tmp_path / "q_blk_in", q_blk_grid, with_sidecar=False)
        q_blk_out = tmp_path / "quar_blk_out"
        assert dsv4_tables.main(
            [
                "block",
                "--vllm_version", "v0.28.0",
                "--allow_unverified_runtime",
                "--block_dir", str(q_blk_dir),
                "--grid", str(q_blk_grid),
                "--run_tag", "blk",
                "--output_dir", str(q_blk_out),
            ]
        ) == 0
        assert [p.name for p in q_blk_out.rglob("*") if p.is_file()] == ["kv_cache_blocks_kernel_only.unverified_debug.json"]

        # nixl_read_profile quarantine
        q_nixl_logs = tmp_path / "q_nixl_logs"
        (q_nixl_logs / "n0").mkdir(parents=True)
        (q_nixl_logs / "n0/server.log").write_text(
            "[metrics.py:1] KV Transfer metrics: Num successful transfers=1, Num failed transfers=0, "
            "Avg xfer time (ms)=1.0, Avg MB per transfer=9999.0\n",
            encoding="utf-8",
        )
        q_nixl_out = tmp_path / "quar_nixl_out/nixl_read_cost.json"
        with pytest.raises(ProvenanceContractError, match="data/profiling/vllm"):
            nixl_read_profile.main(
                [
                    "--vllm-version", "step-5-preview",
                    "--allow_unverified_runtime",
                    "--case", "h200_32",
                    "--server-logs", str(q_nixl_logs),
                    "--prompt-tokens", "6144",
                    "--profile-identity", "id",
                    "--output", str(tmp_path / "data/profiling/vllm/step-5-preview/nixl_read_cost.json"),
                ]
            )
        assert nixl_read_profile.main(
            [
                "--vllm-version", "step-5-preview",
                "--allow_unverified_runtime",
                "--case", "h200_32",
                "--server-logs", str(q_nixl_logs),
                "--prompt-tokens", "6144",
                "--profile-identity", "id",
                "--output", str(q_nixl_out),
            ]
        ) == 0
        assert [p.name for p in q_nixl_out.parent.rglob("*") if p.is_file()] == ["nixl_read_cost.unverified_debug.json"]

        # dsa & dsv4_attn quarantine (missing parent evidence with --allow_unverified_runtime)
        from tests.unit.test_dsa_attention_profiling import PLAN_ARGS as DSA_PLAN_ARGS, _engine_record as dsa_eng
        from tests.unit.test_dsv4_attention_profiling import PLAN_ARGS as DSV4_PLAN_ARGS, _engine_record as dsv4_eng

        q_dsa_raw = tmp_path / "q_dsa_raw"
        q_dsa_raw.mkdir()
        (q_dsa_raw / "dsa_raw_e0.jsonl").write_text(
            json.dumps(dsa_eng(engine_index=0)) + "\n", encoding="utf-8"
        )
        q_dsa_out = tmp_path / "quar_dsa_out"
        dsa_main(
            [
                "aggregate",
                *DSA_PLAN_ARGS,
                "--allow_unverified_runtime",
                "--raw_dir", str(q_dsa_raw),
                "--output_root", str(q_dsa_out),
                "--device", "h800",
                "--source_revision", "abc1234",
                "--model_config_revision", "rev",
            ]
        )
        assert [p.name for p in q_dsa_out.rglob("*") if p.is_file()] == ["attention.unverified_debug.json"]

        q_dsv4_raw = tmp_path / "q_dsv4_raw"
        q_dsv4_raw.mkdir()
        (q_dsv4_raw / "dsv4_raw_e0.jsonl").write_text(
            json.dumps(dsv4_eng(engine_index=0)) + "\n", encoding="utf-8"
        )
        q_dsv4_out = tmp_path / "quar_dsv4_out"
        dsv4_main_mod.main(
            [
                "aggregate",
                *DSV4_PLAN_ARGS,
                "--allow_unverified_runtime",
                "--raw_dir", str(q_dsv4_raw),
                "--output_root", str(q_dsv4_out),
                "--device", "h800",
                "--source_revision", "abc1234",
                "--model_config_revision", "rev",
            ]
        )
        assert [p.name for p in q_dsv4_out.rglob("*") if p.is_file()] == ["attention.unverified_debug.json"]


def test_offline_provenance_rejects_mismatched_unbound_mixed_and_corrupt_inputs(monkeypatch, tmp_path):
    with _block_gpu_imports():
        from frontier.profiling.attention import main as attn_main
        from frontier.profiling.attention.dsa.main import (
            build_parser as dsa_build_parser,
            build_plan as dsa_build_plan,
            main as dsa_main,
        )
        from frontier.profiling.attention.dsa.plan import PHASE_PREFILL
        from frontier.profiling.attention.dsa.rows import CUDA_EVENT, KERNEL_ONLY
        from frontier.profiling.collectives import vllm_collective_benchmark as coll
        from frontier.profiling.cpu_overhead import vllm_cpu_probe
        from frontier.profiling.other_overhead.pp_stage_boundary import materialize as pp_mat
        from tests.unit.structural_pd_harness import bind_dsa_model_fixture
        from tests.unit.test_dsa_attention_profiling import (
            PLAN_ARGS as DSA_PLAN_ARGS,
            _engine_record as dsa_eng,
            _prefill_request,
            _step_records as dsa_steps,
        )
        from tests.unit.test_mla_vllm_profile_importer import _sample_rows

        bind_dsa_model_fixture(monkeypatch)

        # (i) Mismatched-filename parent_evidence binds unrelated file only -> fail closed
        mla_dir = tmp_path / "mismatched_mla"
        mla_dir.mkdir()
        mla_log = mla_dir / "cuda_ops.jsonl"
        mla_log.write_text("".join(json.dumps(r) + "\n" for r in _sample_rows()), encoding="utf-8")
        unrelated_file = mla_dir / "unrelated_log.jsonl"
        unrelated_file.write_text("unrelated\n", encoding="utf-8")
        mismatched_parent = mla_dir / "mismatched_parent.json"
        mismatched_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.28.0",
                    "installed_vllm_version": "0.28.0",
                    "runtime_versions": {"vllm": "0.28.0"},
                    "device_name": "NVIDIA H100",
                    "declared_instrumentation": {"kind": "cuda_event_hooks", "hooks": ["mla_scope"]},
                    "source_sha256": {"unrelated_log.jsonl": file_sha256(unrelated_file)},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(OfflineProvenanceError, match="unrelated files|matches zero consumed"):
            attn_main._run_vllm_mla_profile_import(
                SimpleNamespace(
                    vllm_version="v0.28.0",
                    parent_evidence=[mismatched_parent],
                    vllm_mla_cuda_op_log=mla_log,
                    models=["deepseek-ai/DeepSeek-V2-Lite"],
                    model_arch="deepseek_v2",
                    precision="BF16",
                    output_dir=str(mla_dir / "out"),
                    device="h100",
                    profile_method="cuda_event",
                    num_tensor_parallel_workers=[1],
                    max_model_len=163840,
                    attention_backend="FLASHINFER_MLA",
                    profile_only_prefill=False,
                    profile_only_decode=False,
                    enable_mixed_prefill=False,
                    enable_true_mixed=False,
                    model_architecture_profile="generic",
                )
            )

        # (ii) Manifest without digest_bindings cannot certify bare raw logs or pass as explicit parent_evidence
        unbound_manifest = mla_dir / "unbound_manifest.json"
        unbound_manifest.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.28.0",
                    "installed_vllm_version": "0.28.0",
                    "runtime_versions": {"vllm": "0.28.0"},
                    "tensor_parallel_size": 1,
                    "declared_instrumentation": {"kind": "cuda_event_hooks", "hooks": ["mla_scope"]},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(OfflineProvenanceError, match="lacks digest bindings|lacks verified parent provenance"):
            attn_main._run_vllm_mla_profile_import(
                SimpleNamespace(
                    vllm_version="v0.28.0",
                    parent_evidence=[unbound_manifest],
                    vllm_mla_cuda_op_log=mla_log,
                    models=["deepseek-ai/DeepSeek-V2-Lite"],
                    model_arch="deepseek_v2",
                    precision="BF16",
                    output_dir=str(mla_dir / "out_unbound"),
                    device="h100",
                    profile_method="cuda_event",
                    num_tensor_parallel_workers=[1],
                    max_model_len=163840,
                    attention_backend="FLASHINFER_MLA",
                    profile_only_prefill=False,
                    profile_only_decode=False,
                    enable_mixed_prefill=False,
                    enable_true_mixed=False,
                    model_architecture_profile="generic",
                )
            )

        attested_probe_eng, _ = _write_cpu_probe_pair(tmp_path / "attested_probe", vllm_version="v0.10.2")
        unbound_probe_parent = tmp_path / "unbound_probe_parent.json"
        unbound_probe_parent.write_text(
            json.dumps(
                {
                    "vllm_version_label": "v0.10.2",
                    "installed_vllm_version": "0.10.2",
                    "runtime_versions": {"vllm": "0.10.2"},
                    "declared_instrumentation": {
                        "kind": "cpu_probe",
                        "probe_schema": "vllm_cpu_probe.v1",
                        "engine_fingerprint": "fp-cpu-probe-1",
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(OfflineProvenanceError, match="lacks digest bindings"):
            vllm_cpu_probe.main(
                [
                    "--vllm_version", "v0.10.2",
                    "--cpu_probe_logs", str(attested_probe_eng),
                    "--parent_evidence", str(unbound_probe_parent),
                    "--model_name", "tiny",
                    "--tensor_parallel_degree", "1",
                    "--profiling_precision", "BF16",
                    "--scheduling_mode", "sync",
                    "--eager_output_file", str(tmp_path / "unbound_probe_out/e.csv"),
                    "--kernel_only_output_file", str(tmp_path / "unbound_probe_out/k.csv"),
                ]
            )

        # (iii.a) Mixed attested + unattested multi-file run in DSA (e0 attested, e1 unattested)
        dsa_plan = dsa_build_plan(dsa_build_parser().parse_args(["plan", *DSA_PLAN_ARGS]))
        assert len(dsa_plan.engines) >= 2
        mixed_dsa_dir = tmp_path / "mixed_dsa"
        mixed_dsa_dir.mkdir()
        for eng_spec in dsa_plan.engines:
            idx = eng_spec.engine_index
            base_eng = dsa_eng(engine_index=idx, chunk_budget=eng_spec.chunk_budget)
            if idx == 0:
                receipt = attest_worker_runtime(
                    vllm_version_label="v0.28.0",
                    op_family="dsa_attention",
                    mode="native",
                    executed_provider="vllm_dsa_native",
                    declared_instrumentation=DeclaredInstrumentation(kind="module_hooks", hooks=("scope",)),
                    platform="cuda",
                    device_name="NVIDIA H800",
                    device_capability="sm90",
                    runtime_versions={"vllm": "0.28.0", "torch": "2.9.0", "triton": "3.5.0", "flashinfer-python": "0.6.0"},
                    global_rank=0,
                    local_rank=0,
                    node_id="gpu-node-0",
                )
                eng_row = dict(
                    base_eng,
                    vllm_version_label="v0.28.0",
                    worker_receipts=[receipt.to_dict()],
                    launch_topology=build_single_process_topology().to_dict(),
                )
            else:
                # Even if an unattested engine carries self-declared version/status tags, it lacks worker receipts.
                eng_row = dict(
                    base_eng,
                    vllm_version_label="v0.28.0",
                    verification_status="verified",
                )
            recs = [eng_row]
            recs += dsa_steps(dsa_plan, CUDA_EVENT, 0, _prefill_request(1024, 0), f"e{idx}", PHASE_PREFILL, 1.0)
            recs += dsa_steps(dsa_plan, KERNEL_ONLY, 0, _prefill_request(1024, 0), f"e{idx}", PHASE_PREFILL, 0.5)
            for step_rec in recs[1:]:
                step_rec["engine_index"] = idx
            (mixed_dsa_dir / f"dsa_raw_e{idx}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8"
            )
        with pytest.raises(OfflineProvenanceError, match="lacks verified parent provenance binding"):
            dsa_main(
                [
                    "aggregate",
                    *DSA_PLAN_ARGS,
                    "--raw_dir", str(mixed_dsa_dir),
                    "--output_root", str(tmp_path / "mixed_dsa_out"),
                    "--device", "h800",
                    "--source_revision", "abc1234",
                    "--model_config_revision", "rev",
                ]
            )

        # (iii.b) Mixed attested + unattested multi-file run in vllm_cpu_probe (dp0 attested, dp1 unattested)
        dp0_eng, _ = _write_cpu_probe_pair(tmp_path / "mixed_probe/dp0", vllm_version="v0.10.2", include_metadata=True)
        dp1_eng, _ = _write_cpu_probe_pair(tmp_path / "mixed_probe/dp1", vllm_version="v0.10.2", include_metadata=False)
        with pytest.raises(OfflineProvenanceError, match="lacks verified parent provenance binding"):
            vllm_cpu_probe.main(
                [
                    "--vllm_version", "v0.10.2",
                    "--cpu_probe_logs", str(dp0_eng), str(dp1_eng),
                    "--model_name", "tiny",
                    "--tensor_parallel_degree", "1",
                    "--profiling_precision", "BF16",
                    "--scheduling_mode", "sync",
                    "--eager_output_file", str(tmp_path / "mixed_probe_out/e.csv"),
                    "--kernel_only_output_file", str(tmp_path / "mixed_probe_out/k.csv"),
                ]
            )

        # (iii.c) Mixed attested + unattested multi-file run in pp_stage_boundary
        mixed_pp_raw, _ = _write_pp_stage_traces(tmp_path / "mixed_pp", vllm_version="v0.28.0", with_metadata=True)
        _, unattested_pp_op = _write_pp_stage_traces(tmp_path / "mixed_pp_op_only", vllm_version="v0.28.0", with_metadata=False)
        with pytest.raises(OfflineProvenanceError, match="lacks verified parent provenance binding"):
            pp_mat.materialize_pp_stage_boundary_csv(
                raw_trace_jsonl=mixed_pp_raw,
                frontier_op_trace_jsonl=unattested_pp_op,
                output_csv=tmp_path / "mixed_pp_out/pp.csv",
                vllm_version="v0.28.0",
            )

        # (iv) Corrupt collective measurement file raises normally and quarantines under allow_unverified_runtime=True
        corrupt_coll = _write_collectives_run(tmp_path / "corrupt_coll", with_sidecar=True)
        prev_sidecar_bytes = (corrupt_coll / "summary_provenance.json").read_bytes()
        (corrupt_coll / "measurements.jsonl").write_text("{broken-json\n", encoding="utf-8")
        with pytest.raises(ValueError):
            coll.resummarize(corrupt_coll, vllm_version="v0.28.0")
        quar_path = coll.resummarize(corrupt_coll, vllm_version="v0.28.0", allow_unverified_runtime=True)
        assert quar_path is not None and quar_path.name == "summary.unverified_debug.json"
        assert quar_path.is_file()
        quar_payload = json.loads(quar_path.read_text(encoding="utf-8"))
        assert quar_payload["verification_status"] == "unverified_debug"
        assert (corrupt_coll / "summary_provenance.json").read_bytes() == prev_sidecar_bytes
        for suppressed_name in ("summary.csv", "forward_totals.csv", "all_reduce.csv"):
            assert not (corrupt_coll / suppressed_name).exists()

        corrupt_coll_no_sidecar = _write_collectives_run(tmp_path / "corrupt_coll_no_sidecar", with_sidecar=False)
        (corrupt_coll_no_sidecar / "measurements.jsonl").write_text("{broken-json\n", encoding="utf-8")
        quar_path2 = coll.resummarize(
            corrupt_coll_no_sidecar, vllm_version="v0.28.0", allow_unverified_runtime=True
        )
        assert quar_path2 is not None and quar_path2.name == "summary.unverified_debug.json"
        for suppressed_name in ("summary.csv", "forward_totals.csv", "all_reduce.csv", "summary_provenance.json"):
            assert not (corrupt_coll_no_sidecar / suppressed_name).exists()

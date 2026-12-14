"""Unit tests for ``tests/e2e/refactor_fidelity/reference_flag_tables.py``."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.e2e.refactor_fidelity import reference_flag_tables as flag_tables
from tests.e2e.refactor_fidelity.reference_cases import FIXTURE_NAME, FIXTURE_ROOT
from tests.e2e.refactor_fidelity.reference_flag_tables import (
    CLASS_2,
    CLASS_3,
    CLASS_VLLM_VERSION,
    DroppedBranchFlagRow,
    FlagTableValidationError,
    MergedFlagRow,
    generate_flag_tables,
    main,
    validate_flag_tables,
)


def _write_temp_v028_fixture(
    tmp_path: Path,
    case_ids: tuple[str, ...],
    transform=None,
) -> Path:
    return _write_temp_fixture(tmp_path, "v0.28.0", case_ids, transform)


def _write_temp_fixture(
    tmp_path: Path,
    version: str,
    case_ids: tuple[str, ...],
    transform=None,
) -> Path:
    source = json.loads((FIXTURE_ROOT / version / FIXTURE_NAME).read_text(encoding="utf-8"))
    selected = []
    for entry in source["cases"]:
        if entry["case_id"] in case_ids:
            copied = json.loads(json.dumps(entry))
            if transform is not None:
                transform(copied)
            selected.append(copied)
            if copied["inputs"]:
                src_dir = FIXTURE_ROOT / version / "inputs" / entry["case_id"]
                dst_dir = tmp_path / "inputs" / copied["case_id"]
                dst_dir.mkdir(parents=True, exist_ok=True)
                for name in copied["inputs"]:
                    (dst_dir / name).write_bytes((src_dir / name).read_bytes())
    fixture_path = tmp_path / FIXTURE_NAME
    fixture_path.write_text(
        json.dumps(
            {
                "vllm_version": source["vllm_version"],
                "source_revision": source["source_revision"],
                "source_branch": source["source_branch"],
                "cases": selected,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return fixture_path


def test_cli_generates_and_writes_tables_with_case_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "tables"
    rc = main([
        "--version",
        "v0.28.0",
        "--case-filter",
        "dsv4_",
        "--output-dir",
        str(out_dir),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "cases=6" in captured.out
    assert (out_dir / "merged_command_flags.md").is_file()
    assert (out_dir / "dropped_branch_flags.md").is_file()
    with (out_dir / "merged_command_flags.csv").open(encoding="utf-8", newline="") as handle:
        merged_csv_rows = list(csv.DictReader(handle))
    with (out_dir / "dropped_branch_flags.csv").open(encoding="utf-8", newline="") as handle:
        dropped_csv_rows = list(csv.DictReader(handle))

    assert len(merged_csv_rows) == 48 + 48 + 49 + 49 + 69 + 69
    assert len(dropped_csv_rows) == 2
    assert {row["case_id"] for row in dropped_csv_rows} == {
        "dsv4_pdd_offline_engine_step",
        "dsv4_pdd_online_engine_step",
    }


def test_attention_and_pdd_role_flags_are_classified_as_class3() -> None:
    report = generate_flag_tables(version="v0.28.0", case_filter="dsv4_pdd_offline_engine_step")
    by_flag = {row.flag: row for row in report.merged_rows}
    assert by_flag["--vllm_version"].flag_class == CLASS_VLLM_VERSION
    for class3_flag in (
        "--replica_config_attention_backend",
        "--replica_config_kv_cache_dtype",
        "--replica_config_indexer_kv_cache_dtype",
        "--cluster_config_prefill_replica_config_device",
        "--cluster_config_decode_replica_config_moe_expert_parallel_size",
    ):
        assert by_flag[class3_flag].flag_class == CLASS_3
        assert by_flag[class3_flag].resolved_value is None

    assert by_flag["--decode_cuda_graph_mode"].flag_class == CLASS_2
    assert by_flag["--decode_cuda_graph_mode"].value == "none"
    assert by_flag["--decode_cuda_graph_mode"].resolved_value == "full_and_piecewise"
    assert by_flag["--analytical_kv_cache_transfer_config_kv_connector"].flag_class == CLASS_2
    assert by_flag["--analytical_kv_cache_transfer_config_kv_connector"].value == "nixl"
    assert by_flag["--analytical_kv_cache_transfer_config_kv_connector"].resolved_value == "none"
    assert by_flag["--replica_config_moe_all2all_backend"].flag_class == CLASS_2
    assert by_flag["--replica_config_moe_all2all_backend"].value == "allgather_reducescatter"
    assert by_flag["--replica_config_moe_all2all_backend"].resolved_value is None


def test_case_filter_matching_nothing_fails(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--version", "v0.28.0", "--case-filter", "nonexistent_case_xyz"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "no cases selected" in captured.err


def test_failure_missing_row_through_cli_and_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    fixture_path = _write_temp_v028_fixture(tmp_path, ("dsv4_pdd_offline_engine_step",))
    orig_extract = flag_tables._extract_case_rows

    def drop_one_row(*args, **kwargs):
        merged, dropped = orig_extract(*args, **kwargs)
        return merged[:-1], dropped

    monkeypatch.setattr(flag_tables, "_extract_case_rows", drop_one_row)
    rc = main(["--fixture", str(fixture_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "missing merged flag row" in captured.err

    monkeypatch.undo()
    report = generate_flag_tables(fixture_path=fixture_path)
    with pytest.raises(FlagTableValidationError, match="missing merged flag row"):
        validate_flag_tables(report.cases, report.merged_rows[:-1], report.dropped_rows)
    with pytest.raises(FlagTableValidationError, match="missing dropped branch flag row"):
        validate_flag_tables(report.cases, report.merged_rows, report.dropped_rows[:-1])


@pytest.mark.parametrize(
    "extra_tokens",
    [
        ["--seed", "43"],
        ["--no-metrics_config_write_metrics"],
    ],
)
def test_failure_duplicate_row_via_fixture_cli(
    tmp_path: Path, extra_tokens: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    def add_duplicate(entry: dict) -> None:
        entry["args"].extend(extra_tokens)

    fixture_path = _write_temp_v028_fixture(
        tmp_path, ("dsv4_colocation_offline_dp4",), transform=add_duplicate,
    )
    rc = main(["--fixture", str(fixture_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "duplicate" in captured.err

    clean_fixture = _write_temp_v028_fixture(
        tmp_path / "clean", ("dsv4_pdd_offline_engine_step",),
    )
    report = generate_flag_tables(fixture_path=clean_fixture)
    with pytest.raises(FlagTableValidationError, match="duplicate merged flag row"):
        validate_flag_tables(
            report.cases,
            (*report.merged_rows, report.merged_rows[0]),
            report.dropped_rows,
        )
    with pytest.raises(FlagTableValidationError, match="duplicate dropped branch flag row"):
        validate_flag_tables(
            report.cases,
            report.merged_rows,
            (*report.dropped_rows, report.dropped_rows[0]),
        )


def test_failure_unclassified_flag_via_cli_and_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def add_unknown_branch_flag(entry: dict) -> None:
        entry["branch_args"] = ["--unknown_branch_variant", "value"]

    branch_fixture = _write_temp_v028_fixture(
        tmp_path / "branch_unknown",
        ("dsv4_colocation_offline_dp4",),
        transform=add_unknown_branch_flag,
    )
    rc = main(["--fixture", str(branch_fixture)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "unclassified dropped branch_args flag" in captured.err

    clean_fixture = _write_temp_v028_fixture(
        tmp_path / "merged_unclassified", ("dsv4_colocation_offline_dp4",),
    )
    orig_classify = flag_tables.classify_merged_flag
    monkeypatch.setattr(
        flag_tables,
        "classify_merged_flag",
        lambda ff, c2, schema: None if ff == "seed" else orig_classify(ff, c2, schema),
    )
    rc = main(["--fixture", str(clean_fixture)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "has no valid class" in captured.err

    monkeypatch.undo()
    report = generate_flag_tables(fixture_path=clean_fixture)
    bad_rows = [
        replace(row, flag_class=None) if row.flag == "--seed" else row
        for row in report.merged_rows
    ]
    with pytest.raises(FlagTableValidationError, match="has no valid class"):
        validate_flag_tables(report.cases, bad_rows, report.dropped_rows)


def test_failure_class2_flag_equal_to_resolved_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    def set_resolved_graph_mode(entry: dict) -> None:
        idx = entry["args"].index("--decode_cuda_graph_mode")
        entry["args"][idx + 1] = "full_and_piecewise"

    graph_fixture = _write_temp_v028_fixture(
        tmp_path / "graph_default",
        ("dsv4_colocation_offline_dp4",),
        transform=set_resolved_graph_mode,
    )
    rc = main(["--fixture", str(graph_fixture)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "class 2 flag --decode_cuda_graph_mode" in captured.err
    assert "equal to its resolved value" in captured.err

    def set_resolved_kv_connector(entry: dict) -> None:
        idx = entry["args"].index("--analytical_kv_cache_transfer_config_kv_connector")
        entry["args"][idx + 1] = "none"

    pdd_fixture = _write_temp_v028_fixture(
        tmp_path / "kv_default",
        ("dsv4_pdd_offline_engine_step",),
        transform=set_resolved_kv_connector,
    )
    rc = main(["--fixture", str(pdd_fixture)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "class 2 flag --analytical_kv_cache_transfer_config_kv_connector" in captured.err
    assert "equal to its resolved value" in captured.err

    clean_fixture = _write_temp_v028_fixture(
        tmp_path / "clean_c2", ("dsv4_colocation_offline_dp4",),
    )
    report = generate_flag_tables(fixture_path=clean_fixture)
    bad_rows = [
        replace(row, value=row.resolved_value)
        if row.flag_class == CLASS_2
        else row
        for row in report.merged_rows
    ]
    with pytest.raises(FlagTableValidationError, match="equal to its resolved value"):
        validate_flag_tables(report.cases, bad_rows, report.dropped_rows)


STEP_WORKLOAD_CASES = ("step5_workload_h200_32", "step5_workload_h200_32_measured_collectives")


def test_step_workload_commands_drop_the_flags_the_merged_side_states_otherwise() -> None:
    report = generate_flag_tables(version="step-5-preview", case_filter="step5_workload")
    dropped = {
        (row.case_id, row.branch_flag): (row.branch_value, row.variant_component, row.resolved_value)
        for row in report.dropped_rows
    }

    assert len(dropped) == 5 * len(STEP_WORKLOAD_CASES)
    for case_id in STEP_WORKLOAD_CASES:
        assert dropped[(case_id, "--decode_cuda_graph_mode")] == (
            "full_and_piecewise", "decode_cuda_graph_mode", "full_and_piecewise",
        )
        for role in ("prefill", "decode"):
            assert dropped[
                (case_id, f"--cluster_config_{role}_replica_scheduler_config_max_concurrent_batches")
            ] == ("2", f"cluster_config_{role}_replica_scheduler_config_async_scheduling", True)
    merged_flags = {row.flag for row in report.merged_rows}
    assert "--decode_cuda_graph_mode" not in merged_flags
    assert "--cluster_config_decode_replica_scheduler_config_async_scheduling" in merged_flags


@pytest.mark.parametrize("flag, value", [
    ("--cluster_config_decode_replica_scheduler_config_max_concurrent_batches", "3"),
    ("--decode_cuda_graph_mode", "none"),
])
def test_failure_dropped_flag_that_does_not_stand_for_the_merged_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, value: str,
) -> None:
    def set_branch_value(entry: dict) -> None:
        entry["branch_args"][entry["branch_args"].index(flag) + 1] = value

    fixture_path = _write_temp_fixture(
        tmp_path, "step-5-preview", STEP_WORKLOAD_CASES[:1], transform=set_branch_value,
    )
    rc = main(["--fixture", str(fixture_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert f"branch_args flag {flag!r} with value {value!r} does not stand for the merged value" in captured.err


def test_failure_replaced_flag_without_its_replacing_merged_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    def drop_merged_flag(entry: dict) -> None:
        entry["merged_args"].remove("--cluster_config_decode_replica_scheduler_config_async_scheduling")

    fixture_path = _write_temp_fixture(
        tmp_path, "step-5-preview", STEP_WORKLOAD_CASES[:1], transform=drop_merged_flag,
    )
    rc = main(["--fixture", str(fixture_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "does not stand for the merged value None" in captured.err

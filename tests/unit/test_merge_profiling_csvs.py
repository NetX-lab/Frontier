"""Merge rules of `tests/comparison/calibration/merge_profiling_csvs.py`."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from tests.comparison.calibration.merge_profiling_csvs import main


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish_run(run_dir: Path, sources: dict[str, list[dict]], status: int = 0) -> None:
    """Lay out a run the way `run_profiling_plan.py` publishes one."""

    for source, rows in sources.items():
        write_csv(run_dir / source, rows)
    run_dir.joinpath("manifest.json").write_text(json.dumps({"invocations": [{
        "csvs": [
            {"path": source, "sha256": hashlib.sha256((run_dir / source).read_bytes()).hexdigest()}
            for source in sources
        ],
    }]}))
    run_dir.joinpath("COMPLETE").write_text(f"status={status}\n")


STANDARD = [
    {"batch_size": "1", "kv_cache_size": "0", "time_stats.attn_prefill.median": "0.05"},
    {"batch_size": "2", "kv_cache_size": "64", "time_stats.attn_prefill.median": "0.07"},
]
TRUE_MIXED = [
    {"batch_size": "1", "is_true_mixed_batch": "True", "time_stats.attn_prefill.median": "0.09"},
]


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def test_a_table_takes_every_source_row_under_the_union_of_columns(tmp_path):
    run = tmp_path / "run"
    publish_run(run, {"out/a/standard.csv": STANDARD, "out/a/true_mixed.csv": TRUE_MIXED})
    output = tmp_path / "supplement"

    assert main([
        "--run-dir", str(run), "--output-dir", str(output),
        "--table", "attention.csv", "out/a/standard.csv", "out/a/true_mixed.csv",
    ]) == 0

    columns, rows = read_rows(output / "attention.csv")
    assert columns == [
        "batch_size", "kv_cache_size", "time_stats.attn_prefill.median", "is_true_mixed_batch",
    ]
    assert [row["time_stats.attn_prefill.median"] for row in rows] == ["0.05", "0.07", "0.09"]
    assert rows[0]["is_true_mixed_batch"] == "" and rows[2]["kv_cache_size"] == ""
    receipt = json.loads((output / "merge_receipt.json").read_text())["tables"]["attention.csv"]
    assert [source["output_rows"] for source in receipt["sources"]] == [[0, 2], [2, 3]]
    assert receipt["sha256"] == hashlib.sha256((output / "attention.csv").read_bytes()).hexdigest()
    assert (output / "COMPLETE").read_text() == "status=0\n"
    assert not (tmp_path / "supplement.partial").exists()


@pytest.mark.parametrize("second, message", [
    ([{**STANDARD[0], "time_stats.attn_prefill.median": "0.06"}], "repeats the identity"),
    ([{"batch_size": "4", "kv_cache_size": "0", "time_stats.attn_prefill.median": ""}],
     "has no measurement"),
])
def test_a_contradicting_or_unmeasured_row_rejects_the_merge(tmp_path, second, message):
    run = tmp_path / "run"
    publish_run(run, {"out/first.csv": STANDARD, "out/second.csv": second})

    with pytest.raises(ValueError, match=message):
        main([
            "--run-dir", str(run), "--output-dir", str(tmp_path / "supplement"),
            "--table", "attention.csv", "out/first.csv", "out/second.csv",
        ])
    assert not (tmp_path / "supplement.partial").exists()


def test_only_the_files_a_passing_run_published_are_merged(tmp_path):
    changed = tmp_path / "changed"
    publish_run(changed, {"out/first.csv": STANDARD})
    write_csv(changed / "out/first.csv", STANDARD[:1])
    failed = tmp_path / "failed"
    publish_run(failed, {"out/first.csv": STANDARD}, status=4)

    with pytest.raises(ValueError, match="not the file the run published"):
        main(["--run-dir", str(changed), "--output-dir", str(tmp_path / "a"),
              "--table", "attention.csv", "out/first.csv"])
    with pytest.raises(ValueError, match="not a passing run"):
        main(["--run-dir", str(failed), "--output-dir", str(tmp_path / "b"),
              "--table", "attention.csv", "out/first.csv"])


def test_a_table_named_twice_is_refused(tmp_path, capsys):
    run = tmp_path / "run"
    publish_run(run, {"out/first.csv": STANDARD, "out/second.csv": TRUE_MIXED})

    with pytest.raises(SystemExit):
        main([
            "--run-dir", str(run), "--output-dir", str(tmp_path / "supplement"),
            "--table", "attention.csv", "out/first.csv",
            "--table", "attention.csv", "out/second.csv",
        ])
    assert "--table attention.csv is given more than once" in capsys.readouterr().err
    assert not (tmp_path / "supplement").exists()


def test_an_existing_output_is_never_written_over(tmp_path):
    run = tmp_path / "run"
    publish_run(run, {"out/first.csv": STANDARD})
    output = tmp_path / "supplement"
    output.mkdir()

    assert main([
        "--run-dir", str(run), "--output-dir", str(output),
        "--table", "attention.csv", "out/first.csv",
    ]) == 2
    assert list(output.iterdir()) == []


def build_base(tmp_path: Path) -> Path:
    first = tmp_path / "first"
    publish_run(first, {"out/first.csv": STANDARD, "out/linear.csv": [
        {"num_tokens": "8", "time_stats.mlp_up_proj.median": "0.01"},
    ]})
    base = tmp_path / "base"
    assert main([
        "--run-dir", str(first), "--output-dir", str(base),
        "--table", "attention.csv", "out/first.csv",
        "--table", "linear_op.csv", "out/linear.csv",
    ]) == 0
    return base


def test_a_base_keeps_its_rows_and_a_repeated_identity_is_recorded_not_added(tmp_path):
    base = build_base(tmp_path)
    run = tmp_path / "run"
    remeasured = {**STANDARD[1], "time_stats.attn_prefill.median": "0.08"}
    extended = {"batch_size": "4", "kv_cache_size": "0", "time_stats.attn_prefill.median": "0.12"}
    publish_run(run, {"out/extension.csv": [remeasured, extended]})
    output = tmp_path / "supplement"

    assert main([
        "--run-dir", str(run), "--output-dir", str(output), "--base-dir", str(base),
        "--table", "attention.csv", "out/extension.csv",
    ]) == 0

    _, rows = read_rows(output / "attention.csv")
    assert [row["time_stats.attn_prefill.median"] for row in rows] == ["0.05", "0.07", "0.12"]
    assert (output / "linear_op.csv").read_bytes() == (base / "linear_op.csv").read_bytes()
    receipt = json.loads((output / "merge_receipt.json").read_text())
    assert receipt["base_dir"] == str(base)
    attention = receipt["tables"]["attention.csv"]
    assert attention["base"]["output_rows"] == [0, 2]
    assert attention["sources"][0]["output_rows"] == [2, 3]
    assert attention["repeated_base_rows"] == [{
        "location": "out/extension.csv:2", "base_row": 1,
        "measurements": {"time_stats.attn_prefill.median": "0.08"},
    }]
    assert receipt["tables"]["linear_op.csv"]["sources"] == []


def test_only_a_complete_unchanged_base_is_extended(tmp_path):
    run = tmp_path / "run"
    publish_run(run, {"out/extension.csv": TRUE_MIXED})
    changed = build_base(tmp_path).rename(tmp_path / "changed")
    write_csv(changed / "attention.csv", STANDARD[:1])
    incomplete = build_base(tmp_path)
    incomplete.joinpath("COMPLETE").write_text("status=1\n")

    with pytest.raises(ValueError, match="not the table its supplement recorded"):
        main(["--run-dir", str(run), "--output-dir", str(tmp_path / "a"), "--base-dir", str(changed),
              "--table", "attention.csv", "out/extension.csv"])
    with pytest.raises(ValueError, match="not a complete supplement"):
        main(["--run-dir", str(run), "--output-dir", str(tmp_path / "b"), "--base-dir", str(incomplete),
              "--table", "attention.csv", "out/extension.csv"])


COLLECTIVE = {
    "pass": "0", "scenario": "eager_uniform_t8_r1", "call": "moe_dispatch_all_gatherv",
    "op": "all_gatherv", "group": "ep", "group_size": "16", "max_input_bytes": "12352",
    "median_us": "12.5", "mean_us": "13", "std_us": "1", "min_us": "11", "max_us": "15",
    "p10_us": "11", "p90_us": "15", "launch_median_us": "99", "queue_held_fraction": "1",
    "last_entry_median_us": "12",
}


def test_collective_summary_uses_existing_merge_and_base_receipts(tmp_path):
    run = tmp_path / "run"
    publish_run(run, {"ep16.csv": [COLLECTIVE]})
    base = tmp_path / "base"
    assert main(["--run-dir", str(run), "--output-dir", str(base),
                 "--table", "summary.csv", "ep16.csv"]) == 0
    next_run = tmp_path / "next"
    measured = {**COLLECTIVE, "median_us": "14", "launch_median_us": "103"}
    added = {**COLLECTIVE, "group_size": "32", "median_us": "20"}
    publish_run(next_run, {"ep.csv": [measured, added]})
    output = tmp_path / "extended"
    assert main(["--run-dir", str(next_run), "--output-dir", str(output), "--base-dir", str(base),
                 "--table", "summary.csv", "ep.csv"]) == 0
    assert read_rows(output / "summary.csv")[1] == [COLLECTIVE, added]
    receipt = json.loads((output / "merge_receipt.json").read_text())
    repeated = receipt["tables"]["summary.csv"]["repeated_base_rows"]
    assert repeated[0]["measurements"]["median_us"] == "14"
    assert repeated[0]["base_row"] == 0


def test_collective_timing_change_is_not_a_new_identity(tmp_path):
    run = tmp_path / "run"
    publish_run(run, {"a.csv": [COLLECTIVE],
                      "b.csv": [{**COLLECTIVE, "median_us": "14", "last_entry_median_us": "13"}]})
    with pytest.raises(ValueError, match="repeats the identity"):
        main(["--run-dir", str(run), "--output-dir", str(tmp_path / "output"),
              "--table", "summary.csv", "a.csv", "b.csv"])

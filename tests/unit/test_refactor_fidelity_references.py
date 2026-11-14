"""The vLLM version reference fixtures and the gate that compares them.

Each fixture under ``tests/fixtures/vllm_versions/<version>/`` holds the
``frontier.main`` arguments of the structural runs its source branch used as
its own evidence.  The checks below cover what the gate relies on: the
fixtures load with the inputs they declare, only the merged side selects the
version and passes the fields its branch lacks, only the branch side passes
the config fields the version table replaced, and the two templates resolve
on both sides.

The comparison checks cover the bookkeeping of ``compare_labels``: a branch
checkout at another revision is refused before anything runs, and a case id
whose definition changed between the two sides is reported instead of being
compared as one case.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pytest

from tests.e2e.refactor_fidelity.config_schema_maps import CONFIG_SCHEMA_MAPS
from tests.e2e.refactor_fidelity.reference_cases import (
    ReferenceCase,
    available_versions,
    build_cases,
)
from tests.e2e.refactor_fidelity.run_references import branch_side_findings, compare_labels


VERSIONS = available_versions()

#: The config fields the version table replaced with a variant (D4), which
#: only the source branches still accept.
VARIANT_FLAGS = frozenset({
    "--vllm_load_balancing_cluster_scheduler_config_policy_version",
    "--analytical_kv_cache_transfer_config_nixl_read_completion",
})

ARTIFACT = "system_metrics.json"
HARNESS_REVISION = "h" * 40

#: The version the comparison checks below use.  Its schema map adds no
#: artifact column, so a synthetic side needs one artifact and no config.json;
#: the column itself is covered by the schema-map tests, which write the real
#: ``request_metrics.csv`` headers.
COMPARE_VERSION = "step-5-preview"


@pytest.fixture(params=VERSIONS)
def version(request: pytest.FixtureRequest) -> str:
    return request.param


def test_every_fixture_describes_at_least_one_case(version: str) -> None:
    assert build_cases(version)


def test_the_versions_with_a_fixture_are_the_merged_branches() -> None:
    assert VERSIONS == ["step-5-preview", "v0.28.0"]


def test_each_case_id_names_one_definition(version: str) -> None:
    cases = build_cases(version)

    digests = {case.case_id: case.definition_digest() for case in cases}

    assert len(digests) == len(cases)
    assert len(set(digests.values())) == len(cases)


def test_the_branch_revision_of_every_case_has_a_config_schema_map(version: str) -> None:
    revisions = {case.source_revision for case in build_cases(version)}

    assert revisions <= set(CONFIG_SCHEMA_MAPS)


def test_only_the_merged_side_selects_the_version(version: str) -> None:
    for case in build_cases(version):
        assert case.merged_args[:2] == ("--vllm_version", version)
        assert "--vllm_version" not in case.args
        assert "--vllm_version" not in case.branch_args


def test_the_merged_side_adds_only_fields_its_branch_lacks(version: str) -> None:
    for case in build_cases(version):
        schema_map = CONFIG_SCHEMA_MAPS[case.source_revision]
        flags = {token[2:] for token in case.merged_args[2:] if token.startswith("--")}
        added = {entry.flat_field for entry in schema_map.added}
        assert flags <= added - schema_map.source_flat_fields(), case.case_id


def test_the_branch_side_only_adds_the_version_replaced_fields(version: str) -> None:
    for case in build_cases(version):
        flags = {token for token in case.branch_args if token.startswith("--")}
        assert flags <= VARIANT_FLAGS, case.case_id
        assert not VARIANT_FLAGS & set(case.args), case.case_id


def test_the_templates_resolve_to_the_checkout_and_the_case_inputs(version: str) -> None:
    repo_root = Path("/checkout")
    inputs_dir = Path("/label/inputs/case")

    for case in build_cases(version):
        branch = case.arguments("branch", repo_root, inputs_dir)
        merged = case.arguments("merged", repo_root, inputs_dir)
        unresolved = [
            token for token in (*branch, *merged)
            if "{repo}" in token or "{inputs}" in token
        ]
        assert unresolved == [], case.case_id
        for name in case.inputs:
            assert str(inputs_dir / name) in branch
        if not case.inputs:
            # A case that reads no input must not point at the inputs
            # directory, which it would not have a file in.
            assert "{inputs}" not in "".join(case.args), case.case_id


def test_an_unknown_side_is_rejected() -> None:
    case = build_cases(VERSIONS[0])[0]

    with pytest.raises(ValueError, match="side must be one of"):
        case.arguments("reference", Path("/checkout"), Path("/inputs"))


def test_an_unknown_version_names_the_versions_that_have_a_fixture() -> None:
    with pytest.raises(FileNotFoundError, match=VERSIONS[0]):
        build_cases("v0.9.0")


def test_a_branch_checkout_at_another_revision_is_refused() -> None:
    cases = build_cases(VERSIONS[0])
    provenance = {"source_revision": "f" * 40, "source_dirty": False}

    findings = branch_side_findings(cases, Path("/checkout"), provenance)

    assert len(findings) == 1
    assert cases[0].source_revision in findings[0]


def test_a_modified_branch_checkout_is_refused() -> None:
    cases = build_cases(VERSIONS[0])
    provenance = {"source_revision": cases[0].source_revision, "source_dirty": True}

    findings = branch_side_findings(cases, Path("/checkout"), provenance)

    assert len(findings) == 1
    assert "uncommitted changes" in findings[0]


def _write_side(
    output_root: Path,
    label: str,
    *,
    side: str,
    cases: Sequence[ReferenceCase],
    content: str = '{"requests": 1}',
    digest_overrides: dict[str, str] | None = None,
) -> None:
    """Write one synthetic label directory shaped like a real reference run."""

    label_root = output_root / label
    label_root.mkdir(parents=True, exist_ok=True)
    records = []
    for case in cases:
        artifact_dir = f"cases/{case.case_id}/metrics/run"
        directory = label_root / artifact_dir
        directory.mkdir(parents=True)
        (directory / ARTIFACT).write_text(content, encoding="utf-8")
        record = {
            **case.as_record(),
            "returncode": 0,
            "duration_seconds": 0.1,
            "artifact_dir": artifact_dir,
            "artifacts": [{"name": ARTIFACT, "bytes": len(content)}],
            "error": None,
            "log_tail": None,
            "source_revision": case.source_revision if side == "branch" else "c" * 40,
            "source_dirty": False,
            "harness_revision": HARNESS_REVISION,
        }
        if digest_overrides and case.case_id in digest_overrides:
            record["case_digest"] = digest_overrides[case.case_id]
        records.append(record)
    (label_root / "results.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    (label_root / "manifest.json").write_text(
        json.dumps({
            "label": label,
            "side": side,
            "vllm_version": cases[0].vllm_version,
            "repo_root": str(output_root / f"{label}-checkout"),
            "git_head": cases[0].source_revision if side == "branch" else "c" * 40,
            "source_branch": cases[0].source_branch,
            "case_count": len(records),
            "cases_executed": [case.case_id for case in cases],
            "case_filter": None,
        }, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _compare(output_root: Path, version: str) -> tuple[int, dict]:
    exit_code = compare_labels(argparse.Namespace(
        output_root=str(output_root), branch_label="branch", merged_label="merged",
    ))
    report = json.loads(
        (output_root / f"comparison_{version}.json").read_text(encoding="utf-8")
    )
    return exit_code, report


def test_two_sides_of_the_same_runs_compare_clean(tmp_path: Path) -> None:
    version = COMPARE_VERSION
    cases = build_cases(version)
    for side in ("branch", "merged"):
        _write_side(tmp_path, side, side=side, cases=cases)

    exit_code, report = _compare(tmp_path, version)

    assert exit_code == 0
    assert report["identical_cases"] == sorted(case.case_id for case in cases)
    assert report["cases_not_compared"] == []


def test_a_case_whose_definition_changed_is_not_compared(tmp_path: Path) -> None:
    version = COMPARE_VERSION
    cases = build_cases(version)
    changed = cases[0].case_id
    _write_side(tmp_path, "branch", side="branch", cases=cases)
    _write_side(
        tmp_path, "merged", side="merged", cases=cases,
        digest_overrides={changed: "0" * 16},
    )

    exit_code, report = _compare(tmp_path, version)

    assert exit_code == 1
    assert [entry["case_id"] for entry in report["cases_with_differing_definitions"]] == [changed]
    assert report["cases_not_compared"] == [changed]


def test_a_difference_in_one_artifact_fails_the_comparison(tmp_path: Path) -> None:
    version = COMPARE_VERSION
    cases = build_cases(version)
    _write_side(tmp_path, "branch", side="branch", cases=cases)
    _write_side(tmp_path, "merged", side="merged", cases=cases, content='{"requests": 2}')

    exit_code, report = _compare(tmp_path, version)

    assert exit_code == 1
    assert report["identical_cases"] == []
    assert [entry["case_id"] for entry in report["mismatched_cases"]] == sorted(
        case.case_id for case in cases
    )


@pytest.mark.parametrize("skip", [False, True])
def test_reference_compare_passes_command_arguments_to_default_migration(tmp_path, monkeypatch, skip):
    from dataclasses import replace

    cases = build_cases(COMPARE_VERSION)
    flag = "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling"
    cases = [replace(case, args=(*case.args, flag)) if skip else case for case in cases]
    monkeypatch.setattr("tests.e2e.refactor_fidelity.run_references.build_cases", lambda _version: cases)
    for side in ("branch", "merged"):
        _write_side(tmp_path, side, side=side, cases=cases)
        results_path = tmp_path / side / "results.jsonl"
        records = [json.loads(line) for line in results_path.read_text().splitlines()]
        for record in records:
            directory = tmp_path / side / record["artifact_dir"]
            value = True if side == "branch" else skip
            config = {
                "sys_arch": "co-location",
                "cluster_config": {
                    "cluster_scheduler_config": {},
                    "execution_time_predictor_config": {
                        "name": "random_forrest", "skip_cpu_overhead_modeling": value,
                    },
                },
                "kv_cache_transfer_config": {"kv_connector": "none"},
            }
            if side == "merged":
                config.update(vllm_version=COMPARE_VERSION, request_ingress_delay_ms=0.0)
                config["kv_cache_transfer_config"]["request_handoff_delay_ms"] = 0.0
            text = json.dumps(config)
            (directory / "config.json").write_text(text)
            record["artifacts"].append({"name": "config.json", "bytes": len(text)})
        results_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    exit_code, report = _compare(tmp_path, COMPARE_VERSION)
    assert exit_code == 0
    assert report["mismatched_cases"] == []

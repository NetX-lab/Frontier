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

from tests.unit.refactor_fidelity_fixtures import engine_step_defaults

from tests.e2e.refactor_fidelity.config_schema_maps import CONFIG_SCHEMA_MAPS, START_F0AEDACB
from tests.e2e.refactor_fidelity.reference_cases import (
    ReferenceCase,
    available_versions,
    build_cases,
)
from tests.e2e.refactor_fidelity.reference_flag_tables import (
    CLASS_2,
    generate_flag_tables,
)
from tests.e2e.refactor_fidelity.run_references import (
    branch_side_findings,
    compare_labels,
    main,
)


VERSIONS = available_versions()

#: The config fields the version table replaced with a variant (D4), which
#: only the source branches still accept.
VARIANT_FLAGS = frozenset({
    "--vllm_load_balancing_cluster_scheduler_config_policy_version",
    "--analytical_kv_cache_transfer_config_nixl_read_completion",
})
#: The setting a branch command has to name where this branch takes the same
#: value from the version table.
VERSION_TABLE_FLAGS = frozenset({"--decode_cuda_graph_mode"})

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
        replacing = {entry.new_flat_field for entry in schema_map.replaced}
        assert flags <= (added | replacing) - schema_map.source_flat_fields(), case.case_id


def test_the_branch_side_only_adds_the_version_replaced_fields(version: str) -> None:
    for case in build_cases(version):
        flags = {token for token in case.branch_args if token.startswith("--")}
        replaced = {f"--{entry.flat_field}" for entry in CONFIG_SCHEMA_MAPS[case.source_revision].replaced}
        assert flags <= VARIANT_FLAGS | replaced | VERSION_TABLE_FLAGS, case.case_id
        assert not (VARIANT_FLAGS | replaced | flags) & set(case.args), case.case_id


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
    revision: str | None = None,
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
            "source_revision": revision or (case.source_revision if side == "branch" else "c" * 40),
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
            "git_head": revision or (cases[0].source_revision if side == "branch" else "c" * 40),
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
                    "replica_scheduler_config": {"name": "vllm_v1"},
                },
                "kv_cache_transfer_config": {"kv_connector": "none"},
            }
            if side == "merged":
                config["cluster_config"]["execution_time_predictor_config"].update(engine_step_defaults())
                config["cluster_config"]["replica_scheduler_config"]["async_scheduling"] = False
                config.update(vllm_version=COMPARE_VERSION, request_ingress_delay_ms=0.0)
                config["kv_cache_transfer_config"]["request_handoff_delay_ms"] = 0.0
            text = json.dumps(config)
            (directory / "config.json").write_text(text)
            record["artifacts"].append({"name": "config.json", "bytes": len(text)})
        results_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    exit_code, report = _compare(tmp_path, COMPARE_VERSION)
    assert exit_code == 0
    assert report["mismatched_cases"] == []


SAME_SIDE_LABELS = ("baseline", "candidate")


def _same_side_runs(
    output_root: Path, *, version: str = COMPARE_VERSION, side: str = "merged",
) -> list[ReferenceCase]:
    cases = build_cases(version)
    for label, revision in zip(SAME_SIDE_LABELS, ("a" * 40, "b" * 40)):
        _write_side(output_root, label, side=side, cases=cases, revision=revision)
    return cases


def _read_records(output_root: Path, label: str) -> list[dict]:
    return [json.loads(line) for line in
            (output_root / label / "results.jsonl").read_text(encoding="utf-8").splitlines()]


def _write_records(output_root: Path, label: str, records: Sequence[dict]) -> None:
    (output_root / label / "results.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
    )


def _write_artifact(
    output_root: Path, label: str, case_id: str, name: str, content: bytes,
) -> None:
    """Keep the recorded inventory consistent with an intentionally different run."""

    records = _read_records(output_root, label)
    record = next(record for record in records if record["case_id"] == case_id)
    (output_root / label / record["artifact_dir"] / name).write_bytes(content)
    record["artifacts"] = [entry for entry in record["artifacts"] if entry["name"] != name]
    record["artifacts"].append({"name": name, "bytes": len(content)})
    _write_records(output_root, label, records)


def _compare_same_side(output_root: Path, *options: str) -> tuple[int, dict]:
    exit_code = main([
        "compare-same-side", "--output-root", str(output_root),
        "--baseline-label", "baseline", "--candidate-label", "candidate", *options,
    ])
    return exit_code, json.loads(
        (output_root / "comparison_same_side_baseline_vs_candidate.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("side", ["branch", "merged"])
@pytest.mark.parametrize("version", VERSIONS)
def test_same_side_copies_compare_without_a_schema_map(tmp_path: Path, side: str, version: str) -> None:
    cases = _same_side_runs(tmp_path, version=version, side=side)
    for label in SAME_SIDE_LABELS:
        for case in cases:
            _write_artifact(tmp_path, label, case.case_id, "config.json", b'{"runtime": {"limit": 1}}')
    legacy_report = tmp_path / f"comparison_{version}.json"
    legacy_report.write_bytes(b"existing branch-versus-merged report\n")

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 0
    assert report["identical_cases"] == sorted(case.case_id for case in cases)
    assert report["cases_compared"] == report["case_table_size"] == len(cases)
    assert report["cases_not_compared"] == []
    assert report["config_schema_map"] is None
    assert report["schema_map_findings"] == []
    for name, revision in zip(SAME_SIDE_LABELS, ("a" * 40, "b" * 40)):
        assert report[name]["label"] == name
        assert report[name]["git_head"] == revision
        assert report[name]["side"] == side
        assert report[name]["vllm_version"] == version
    assert legacy_report.read_bytes() == b"existing branch-versus-merged report\n"


def test_same_side_preserves_path_and_volatile_field_handling(tmp_path: Path) -> None:
    cases = _same_side_runs(tmp_path)
    for label in SAME_SIDE_LABELS:
        config = {
            "repo": str(tmp_path / f"{label}-checkout" / "data"),
            "output": str(tmp_path / label / "metrics"),
            "input": str(tmp_path / label / "inputs" / "trace.csv"),
        }
        _write_artifact(tmp_path, label, cases[0].case_id, "config.json", json.dumps(config).encode())
        trace = json.dumps({"meta": {"timestamp": label}, "step": 1}) + "\n"
        _write_artifact(tmp_path, label, cases[0].case_id, "op_traces.jsonl", trace.encode())

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 0
    assert report["mismatched_cases"] == []


@pytest.mark.parametrize("artifact,baseline,candidate", [
    ("opaque.bin", b"abc", b"abd"),
    (ARTIFACT, b'{"requests": 1}', b'{"requests": 2}'),
    ("op_traces.jsonl", b'{"meta": {"timestamp": "old"}, "step": 1}\n',
     b'{"meta": {"timestamp": "new"}, "step": 2}\n'),
])
def test_same_side_fails_on_a_non_config_artifact_change(
    tmp_path: Path, artifact: str, baseline: bytes, candidate: bytes,
) -> None:
    cases = _same_side_runs(tmp_path)
    case_id = cases[0].case_id
    _write_artifact(tmp_path, "baseline", case_id, artifact, baseline)
    _write_artifact(tmp_path, "candidate", case_id, artifact, candidate)

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert [entry["case_id"] for entry in report["mismatched_cases"]] == [case_id]
    assert report["mismatched_cases"][0]["differences"][0]["artifact"] == artifact


@pytest.mark.parametrize("side", ["branch", "merged"])
def test_same_side_fails_on_a_changed_config_leaf(tmp_path: Path, side: str) -> None:
    cases = _same_side_runs(tmp_path, side=side)
    case_id = cases[0].case_id
    for label, value in zip(SAME_SIDE_LABELS, (1, 2)):
        content = json.dumps({"runtime": {"limit": value}}).encode()
        _write_artifact(tmp_path, label, case_id, "config.json", content)

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert [entry["case_id"] for entry in report["mismatched_cases"]] == [case_id]
    difference = report["mismatched_cases"][0]["differences"][0]
    assert difference["artifact"] == "config.json"
    assert difference["kind"] == "content"
    assert "/runtime/limit" in difference["detail"]


@pytest.mark.parametrize("label,kind", [
    ("baseline", "missing_in_candidate"), ("candidate", "missing_in_baseline"),
])
def test_same_side_fails_on_an_artifact_present_on_one_side(
    tmp_path: Path, label: str, kind: str,
) -> None:
    cases = _same_side_runs(tmp_path)
    _write_artifact(tmp_path, label, cases[0].case_id, "extra.csv", b"count\n1\n")

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert report["cases_with_missing_evidence"] == []
    assert report["mismatched_cases"] == [{
        "case_id": cases[0].case_id,
        "differences": [{"artifact": "extra.csv", "kind": kind,
                         "detail": "produced only by the " + label}],
    }]


@pytest.mark.parametrize("labels", [("baseline",), ("candidate",), SAME_SIDE_LABELS])
def test_same_side_requires_the_complete_checkout_case_table(tmp_path: Path, labels: tuple[str, ...]) -> None:
    cases = _same_side_runs(tmp_path)
    for label in labels:
        records = _read_records(tmp_path, label)
        _write_records(tmp_path, label, records[1:])

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert report["cases_missing_from_one_side"] == [cases[0].case_id]
    assert report["cases_not_compared"] == [cases[0].case_id]
    assert report["case_table_size"] == len(cases)


@pytest.mark.parametrize("labels", [("baseline",), ("candidate",), SAME_SIDE_LABELS])
def test_same_side_requires_both_digests_to_match_the_checkout(tmp_path: Path, labels: tuple[str, ...]) -> None:
    cases = _same_side_runs(tmp_path)
    for label in labels:
        records = _read_records(tmp_path, label)
        records[0]["case_digest"] = "0" * 16
        _write_records(tmp_path, label, records)

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert [entry["case_id"] for entry in report["cases_with_differing_definitions"]] == [cases[0].case_id]
    assert report["cases_with_differing_definitions"][0]["fixture"] == cases[0].definition_digest()
    assert report["cases_not_compared"] == [cases[0].case_id]


@pytest.mark.parametrize("returncode,error", [(1, None), (0, "capture failed")])
def test_same_side_fails_on_a_failed_case(tmp_path: Path, returncode: int, error: str | None) -> None:
    cases = _same_side_runs(tmp_path)
    records = _read_records(tmp_path, "candidate")
    records[0].update(returncode=returncode, error=error, log_tail="failure detail")
    _write_records(tmp_path, "candidate", records)

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert report["cases_that_failed_to_run"] == [{
        "case_id": cases[0].case_id,
        "candidate": {"returncode": returncode, "error": error, "log_tail": "failure detail"},
    }]
    assert report["cases_not_compared"] == [cases[0].case_id]


@pytest.mark.parametrize("missing", ["artifact_dir", "artifacts", "file"])
def test_same_side_fails_on_missing_evidence(tmp_path: Path, missing: str) -> None:
    cases = _same_side_runs(tmp_path)
    records = _read_records(tmp_path, "candidate")
    if missing == "file":
        (tmp_path / "candidate" / records[0]["artifact_dir"] / ARTIFACT).unlink()
    else:
        records[0][missing] = None if missing == "artifact_dir" else []
        _write_records(tmp_path, "candidate", records)

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert [entry["case_id"] for entry in report["cases_with_missing_evidence"]] == [cases[0].case_id]
    assert "candidate" in report["cases_with_missing_evidence"][0]
    assert report["cases_not_compared"] == [cases[0].case_id]


@pytest.mark.parametrize("key", ["side", "vllm_version"])
def test_same_side_fails_on_different_sides_or_versions(tmp_path: Path, key: str) -> None:
    _same_side_runs(tmp_path)
    manifest_path = tmp_path / "candidate" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[key] = "branch" if key == "side" else "v0.28.0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert len(report["side_findings"]) == 1
    assert ("different sides" if key == "side" else "different versions") in report["side_findings"][0]
    assert report["candidate"][key] == manifest[key]


@pytest.mark.parametrize("problem", ["missing", "mixed", "dirty"])
def test_same_side_checks_source_provenance(tmp_path: Path, problem: str) -> None:
    _same_side_runs(tmp_path)
    records = _read_records(tmp_path, "candidate")
    if problem == "missing":
        del records[0]["source_revision"]
    elif problem == "mixed":
        records[0]["source_revision"] = "d" * 40
    else:
        for record in records:
            record["source_dirty"] = True
    _write_records(tmp_path, "candidate", records)

    exit_code, report = _compare_same_side(tmp_path)

    assert exit_code == 1
    assert report["provenance_findings"]
    assert "candidate" in report["provenance_findings"][0]


REWRITTEN_CASES = {change.case_id: change for change in START_F0AEDACB.case_definition_changes}
ROLE_CAPACITY = "{role}_replica_scheduler_config_max_concurrent_batches"
ROLE_ASYNC_SCHEDULING = "{role}_replica_scheduler_config_async_scheduling"


def _scheduler_configs(case: ReferenceCase) -> dict[str, dict]:
    """The scheduler part of one case's config at the head the Step port starts from, and after the port."""

    roles = ("prefill", "decode") if case.case_id in REWRITTEN_CASES else ()
    predictor = {"execution_time_predictor_config": {"name": "random_forrest"}}
    return {
        "baseline": {"cluster_config": {
            **predictor,
            "replica_scheduler_config": {"name": "vllm_v1"},
            **{ROLE_CAPACITY.format(role=role): 2 for role in roles},
        }},
        "candidate": {"cluster_config": {
            **predictor,
            "replica_scheduler_config": {"name": "vllm_v1", "async_scheduling": False},
            **{ROLE_ASYNC_SCHEDULING.format(role=role): True for role in roles},
        }},
    }


def _step_port_runs(
    output_root: Path, *, baseline_revision: str = START_F0AEDACB.source_revision,
    baseline_digests: dict[str, str] | None = None, edit=None,
) -> list[ReferenceCase]:
    """Write two merged captures of the Step cases: the head the Step port starts from, and the port."""

    cases = build_cases(COMPARE_VERSION)
    digests = {case_id: change.source_digest for case_id, change in REWRITTEN_CASES.items()}
    _write_side(output_root, "baseline", side="merged", cases=cases, revision=baseline_revision,
                digest_overrides={**digests, **(baseline_digests or {})})
    _write_side(output_root, "candidate", side="merged", cases=cases, revision="b" * 40)
    for case in cases:
        configs = _scheduler_configs(case)
        if edit is not None and case == cases[0]:
            edit(configs)
        for label, config in configs.items():
            _write_artifact(output_root, label, case.case_id, "config.json", json.dumps(config).encode())
    return cases


def test_every_declared_case_definition_change_ends_at_the_fixture_definition() -> None:
    digests = {case.case_id: case.definition_digest() for name in VERSIONS for case in build_cases(name)}
    changes = [change for schema in CONFIG_SCHEMA_MAPS.values() for change in schema.case_definition_changes]

    assert {change.case_id for change in changes} == set(REWRITTEN_CASES)
    for change in changes:
        assert change.digest == digests[change.case_id], change.case_id
        assert change.source_digest != change.digest, change.case_id


def test_same_side_migration_compares_through_the_map_of_the_baseline_revision(tmp_path: Path) -> None:
    cases = _step_port_runs(tmp_path)

    strict_exit_code, strict = _compare_same_side(tmp_path)
    exit_code, report = _compare_same_side(tmp_path, "--migrate-config")

    assert strict_exit_code == 1
    assert strict["config_schema_map"] is None
    assert {entry["case_id"] for entry in strict["cases_with_differing_definitions"]} == set(REWRITTEN_CASES)
    assert {entry["case_id"] for entry in strict["mismatched_cases"]} == (
        {case.case_id for case in cases} - set(REWRITTEN_CASES)
    )
    assert exit_code == 0
    assert report["config_schema_map"] == START_F0AEDACB.source_revision
    assert report["schema_map_findings"] == []
    assert report["identical_cases"] == sorted(case.case_id for case in cases)


def test_same_side_migration_needs_a_map_of_the_baseline_revision(tmp_path: Path) -> None:
    _step_port_runs(tmp_path, baseline_revision="a" * 40)

    exit_code, report = _compare_same_side(tmp_path, "--migrate-config")

    assert exit_code == 1
    assert report["config_schema_map"] is None
    assert [finding for finding in report["side_findings"] if "no config schema map" in finding]


@pytest.mark.parametrize("rewritten", [True, False])
def test_same_side_migration_rejects_an_undeclared_case_definition(tmp_path: Path, rewritten: bool) -> None:
    case_id = next(
        case.case_id for case in build_cases(COMPARE_VERSION) if (case.case_id in REWRITTEN_CASES) == rewritten
    )
    _step_port_runs(tmp_path, baseline_digests={case_id: "0" * 16})

    exit_code, report = _compare_same_side(tmp_path, "--migrate-config")

    assert exit_code == 1
    assert [entry["case_id"] for entry in report["cases_with_differing_definitions"]] == [case_id]
    assert report["cases_with_differing_definitions"][0]["baseline"] == "0" * 16
    assert report["cases_not_compared"] == [case_id]


def _set(side: str, key: str, value) -> object:
    return lambda configs: configs[side]["cluster_config"].update({key: value})


@pytest.mark.parametrize("edit", [
    pytest.param(_set("candidate", "extra_key", 1), id="extra_key"),
    pytest.param(_set("baseline", ROLE_CAPACITY.format(role="decode"), 3), id="wrong_value"),
    pytest.param(_set("candidate", ROLE_ASYNC_SCHEDULING.format(role="prefill"), True), id="wrong_role"),
    pytest.param(_set("baseline", "unregistered_parameter", 1), id="unregistered_parameter"),
    pytest.param(
        lambda configs: configs["baseline"]["cluster_config"]["replica_scheduler_config"].update(
            max_forwards_in_flight=19
        ), id="active_removed_setting",
    ),
])
def test_same_side_migration_rejects_a_config_outside_the_declared_migrations(tmp_path: Path, edit) -> None:
    cases = _step_port_runs(tmp_path, edit=edit)
    assert cases[0].case_id not in REWRITTEN_CASES

    exit_code, report = _compare_same_side(tmp_path, "--migrate-config")

    assert exit_code == 1
    assert [entry["case_id"] for entry in report["mismatched_cases"]] == [cases[0].case_id]


def test_v028_includes_the_four_dsv4_replacement_cases() -> None:
    case_ids = {case.case_id for case in build_cases("v0.28.0")}
    assert {
        "dsv4_colocation_online_piecewise",
        "dsv4_colocation_offline_full_decode_only",
        "dsv4_pdd_offline_engine_step",
        "dsv4_pdd_online_engine_step",
    } <= case_ids


def test_every_case_input_file_exists_and_matches_its_inputs_list(version: str) -> None:
    for case in build_cases(version):
        if not case.inputs:
            assert not case.fixture_input_dir.exists(), case.case_id
            continue
        assert case.fixture_input_dir.is_dir(), case.case_id
        actual_files = sorted(path.name for path in case.fixture_input_dir.iterdir())
        assert actual_files == sorted(case.inputs), case.case_id
        for name in case.inputs:
            assert (case.fixture_input_dir / name).is_file(), f"{case.case_id}: {name}"


def test_reference_commands_have_no_class2_flag_equal_to_resolved_value(version: str) -> None:
    report = generate_flag_tables(version=version)
    class2_rows = [row for row in report.merged_rows if row.flag_class == CLASS_2]
    assert class2_rows
    for row in class2_rows:
        assert row.value != row.resolved_value, f"{row.case_id}: {row.flag}"


def test_v028_reference_commands_drop_only_the_read_completion_flag() -> None:
    report = generate_flag_tables(version="v0.28.0")
    dropped_by_case = {row.case_id: row for row in report.dropped_rows}
    assert set(dropped_by_case) == {
        "dsv4_pdd_offline_engine_step",
        "dsv4_pdd_online_engine_step",
    }
    for row in report.dropped_rows:
        assert row.resolved_value == "engine_step"



# These are the identities measured on the two private configs in I-01, not
# values taken from the transform under test.
_I01_OLD = "3f6ef3d32d9e2c99450f505dc0246d07729a625fda4d17abd5d42d0d21893d06"
_I01_NEW = "10c7602b15940e67ac7882a927ca9c2b8d0f77eb0d4893b060fbb77fb692c25d"
_I01_ROWS = ("attn_pre_proj", "attn_post_proj", "mlp_up_proj", "mlp_down_proj",
             "share_expert_up_proj", "share_expert_down_proj")


def _i01_artifacts(*, old: bool):
    rows = [[op, "FP8" if old else "BF16", "profiling", ""] for op in _I01_ROWS]
    rows.append(["moe_grouped_gemm", "FP8", "profiling", ""])
    system = {"requests": 1, "quantization_config": {
        "custom_operation_count": 7 if old else 1, "config_hash": _I01_OLD if old else _I01_NEW,
    }}
    return rows, system


def _write_precision_pair(root, case, label, *, old, fault=None):
    rows, system = _i01_artifacts(old=old)
    config = {"precision": "original"}
    if fault == "missing_row":
        rows.pop(0)
    elif fault == "repeated_row":
        rows.append(rows[0])
    elif fault in ("precision", "data_source", "approximation_factor"):
        rows[0][{"precision": 1, "data_source": 2, "approximation_factor": 3}[fault]] = "wrong"
    elif fault == "other_row":
        rows[-1][1] = "BF16"
    elif fault in ("config_hash", "custom_operation_count", "boolean_count"):
        key = "custom_operation_count" if fault == "boolean_count" else fault
        system["quantization_config"][key] = {"config_hash": "wrong", "custom_operation_count": 5,
                                              "boolean_count": True}[fault]
    elif fault == "other_key":
        system["requests"] += 1
    elif fault == "config":
        config["precision"] = "different"
    csv_text = "operation,precision,data_source,approximation_factor\n" + "".join(
        ",".join(row) + "\n" for row in rows
    )
    for name, content in (("op_precision_metadata.csv", csv_text), (ARTIFACT, json.dumps(system)),
                          ("config.json", json.dumps(config))):
        _write_artifact(root, label, case.case_id, name, content.encode())


def _compare_i01(root):
    rc = main(["compare-same-side", "--output-root", str(root), "--baseline-label", "baseline",
               "--candidate-label", "candidate", "--apply-i01"])
    return rc, json.loads((root / "comparison_same_side_baseline_vs_candidate.json").read_text())


def test_i01_rewrites_only_the_baseline_of_each_step_fixture(tmp_path):
    cases = _same_side_runs(tmp_path)
    for case in cases:
        for label in SAME_SIDE_LABELS:
            _write_precision_pair(tmp_path, case, label, old=label == "baseline")
    assert _compare_same_side(tmp_path)[0] == 1
    rc, report = _compare_i01(tmp_path)
    assert rc == 0 and report["identical_cases"] == sorted(case.case_id for case in cases)
    assert _compare_same_side(tmp_path)[0] == 1  # original files still differ


@pytest.mark.parametrize("side,fault", [
    ("both", "missing_row"), ("both", "repeated_row"),
    ("candidate", "missing_row"), ("candidate", "repeated_row"),
    ("baseline", "precision"), ("baseline", "custom_operation_count"), ("baseline", "config_hash"),
    ("candidate", "precision"), ("candidate", "custom_operation_count"), ("candidate", "boolean_count"),
    ("candidate", "config_hash"), ("candidate", "data_source"), ("candidate", "approximation_factor"),
    ("candidate", "other_row"), ("candidate", "other_key"), ("candidate", "config"),
    ("both", "reversed"),
])
def test_i01_rejects_changes_outside_its_exact_transition(tmp_path, side, fault):
    cases = _same_side_runs(tmp_path)
    for case in cases:
        for label in SAME_SIDE_LABELS:
            corrupt = case == cases[0] and side in (label, "both")
            _write_precision_pair(tmp_path, case, label,
                                  old=(label == "baseline") != (corrupt and fault == "reversed"),
                                  fault=fault if corrupt else None)
    rc, report = _compare_i01(tmp_path)
    assert rc == 1
    assert [entry["case_id"] for entry in report["mismatched_cases"]] == [cases[0].case_id]


def test_i01_is_scoped_to_the_fixture_version(tmp_path):
    cases = _same_side_runs(tmp_path, version="v0.28.0")
    for case in cases:
        for label in SAME_SIDE_LABELS:
            _write_precision_pair(tmp_path, case, label, old=label == "baseline" or case != cases[0])
    rc, report = _compare_i01(tmp_path)
    assert rc == 1
    assert [entry["case_id"] for entry in report["mismatched_cases"]] == [cases[0].case_id]
    assert {d["artifact"] for d in report["mismatched_cases"][0]["differences"]} == {
        ARTIFACT, "op_precision_metadata.csv",
    }


def test_branch_comparison_rejects_i01_changes(tmp_path):
    cases = build_cases(COMPARE_VERSION)
    for label in ("branch", "merged"):
        _write_side(tmp_path, label, side=label, cases=cases)
        _, system = _i01_artifacts(old=label == "branch")
        for case in cases:
            _write_artifact(tmp_path, label, case.case_id, ARTIFACT, json.dumps(system).encode())
    rc, report = _compare(tmp_path, COMPARE_VERSION)
    assert rc == 1
    assert len(report["mismatched_cases"]) == len(cases)
    for entry in report["mismatched_cases"]:
        assert {d["detail"].split(":")[0] for d in entry["differences"]} == {
            "/quantization_config/config_hash", "/quantization_config/custom_operation_count",
        }

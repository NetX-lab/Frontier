#!/usr/bin/env python3
"""Driver for the vLLM version reference cases.

Capture the source branch of one version, then this branch, then compare:

    PYTHONPATH=$PWD python tests/e2e/refactor_fidelity/run_references.py run \\
        --repo-root /path/to/source/branch/worktree --side branch \\
        --version v0.28.0 --label branch-v0.28.0 \\
        --output-root "$FRONTIER_TMP_ROOT/vllm-version-references"
    PYTHONPATH=$PWD python tests/e2e/refactor_fidelity/run_references.py run \\
        --repo-root "$PWD" --side merged \\
        --version v0.28.0 --label merged-v0.28.0 \\
        --output-root "$FRONTIER_TMP_ROOT/vllm-version-references"
    PYTHONPATH=$PWD python tests/e2e/refactor_fidelity/run_references.py compare \\
        --output-root "$FRONTIER_TMP_ROOT/vllm-version-references" \\
        --branch-label branch-v0.28.0 --merged-label merged-v0.28.0

The driver and the fixtures always come from the checkout it is invoked in,
while ``--repo-root`` selects the simulator under test, so both sides run one
case table against one copy of the request traces.

The branch side has to be a clean checkout at the revision its fixture
records, because the arguments were taken from that revision's runners.  The
comparison then migrates the branch ``config.json`` through the config schema
map of that same revision (``config_schema_maps.py``), which is what accounts
for the config fields the version table replaced.

Every reference case uses the dummy execution-time predictor, so neither side
trains a predictor and there is no predictor cache to compare.  Both sides
write their metrics and their (unused) cache directory inside the case
directory, which keeps the checkout under test untouched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path
from typing import Sequence

from frontier.config.config import SimulationConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from tests.e2e.refactor_fidelity.compare import (
    compare_artifact_directories,
    substitutions_for,
)
from tests.e2e.refactor_fidelity.config_schema_maps import CONFIG_SCHEMA_MAPS
from tests.e2e.refactor_fidelity.reference_cases import (
    ReferenceCase,
    available_versions,
    build_cases,
)
from tests.e2e.refactor_fidelity.run_matrix import (
    CaseOutcome,
    DEFAULT_TIMEOUT_SECONDS,
    case_root_of,
    load_side,
    missing_evidence_for,
    run_command,
    side_provenance_findings,
    source_provenance,
)


def branch_side_findings(
    cases: Sequence[ReferenceCase], repo_root: Path, provenance: dict
) -> list[str]:
    """Report anything that stops this checkout from being the source branch."""

    findings: list[str] = []
    head = provenance["source_revision"]
    expected = sorted({case.source_revision for case in cases})
    if [head] != expected:
        findings.append(
            f"{repo_root} is at {head or '<no revision>'}, and the selected "
            f"cases were taken from {', '.join(expected)}"
        )
    if provenance["source_dirty"]:
        findings.append(
            f"{repo_root} has uncommitted changes, so its runs would not "
            "describe the recorded revision"
        )
    return findings


def _run_case(
    case: ReferenceCase,
    side: str,
    repo_root: Path,
    label_root: Path,
    python_bin: str,
    timeout_seconds: int,
) -> CaseOutcome:
    """Give the case its own copy of the fixture inputs, then run one side."""

    inputs_dir = label_root / "inputs" / case.case_id
    if inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    inputs_dir.mkdir(parents=True)
    for name in case.inputs:
        shutil.copy2(case.fixture_input_dir / name, inputs_dir / name)

    case_root = case_root_of(label_root, case.case_id)
    command = [
        python_bin, "-m", "frontier.main",
        *case.arguments(side, repo_root, inputs_dir),
        "--metrics_config_output_dir", str(case_root / "metrics"),
        "--metrics_config_cache_dir", str(case_root / "cache"),
        "--metrics_config_run_id", case.case_id,
    ]
    return run_command(
        case, command, {}, repo_root, label_root, python_bin, timeout_seconds,
    )


def run_label(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    output_root = Path(args.output_root).resolve()
    label_root = output_root / args.label
    label_root.mkdir(parents=True, exist_ok=True)

    cases = [
        case for case in build_cases(args.version)
        if not args.case_filter or args.case_filter in case.case_id
    ]
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2

    provenance = source_provenance(repo_root)
    if args.side == "branch":
        findings = branch_side_findings(cases, repo_root, provenance)
        if findings:
            print("refusing to run the branch side:", file=sys.stderr)
            for finding in findings:
                print(f"  {finding}", file=sys.stderr)
            return 2

    print(f"label={args.label} side={args.side} version={args.version} "
          f"repo_root={repo_root} cases={len(cases)}")
    print(f"source {provenance['source_revision'][:12]} "
          f"dirty={provenance['source_dirty']} "
          f"harness {provenance['harness_revision'][:12]}")

    outcomes: dict[str, CaseOutcome] = {}

    def record(outcome: CaseOutcome) -> None:
        outcomes[outcome.case.case_id] = outcome
        status = "ok" if outcome.returncode == 0 and outcome.error is None else "FAIL"
        detail = f" ({outcome.error})" if outcome.error else ""
        print(
            f"  [{status:>4}] {outcome.case.case_id} rc={outcome.returncode} "
            f"{outcome.duration_seconds:.1f}s artifacts={len(outcome.artifacts)}{detail}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [
            pool.submit(
                _run_case, case, args.side, repo_root, label_root,
                args.python_bin, args.timeout_seconds,
            )
            for case in cases
        ]
        for future in futures:
            record(future.result())

    ordered = [outcomes[case.case_id] for case in cases]
    results_path = label_root / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        for outcome in ordered:
            handle.write(json.dumps({**outcome.as_record(), **provenance}, sort_keys=True) + "\n")

    manifest = {
        "label": args.label,
        "side": args.side,
        "vllm_version": args.version,
        "repo_root": str(repo_root),
        "git_head": provenance["source_revision"],
        # The source branch comes from the fixture, not from the checkout: a
        # reference worktree is normally on a detached HEAD and has no branch.
        "source_branch": cases[0].source_branch,
        "python_bin": args.python_bin,
        "case_count": len(ordered),
        "cases_executed": [case.case_id for case in cases],
        "case_filter": args.case_filter,
        **provenance,
        "driver_checkout": str(Path(__file__).resolve().parents[3]),
    }
    (label_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    failures = [o for o in ordered if o.returncode != 0 or o.error is not None]
    print(f"\n{len(ordered) - len(failures)}/{len(ordered)} cases produced artifacts")
    for outcome in failures:
        print(f"  {outcome.case.case_id}: rc={outcome.returncode} {outcome.error or ''}")
    print(f"results: {results_path}")
    return 0 if not failures or args.continue_on_failure else 1


def compare_labels(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root).resolve()
    branch_manifest, branch_results = load_side(output_root, args.branch_label)
    merged_manifest, merged_results = load_side(output_root, args.merged_label)

    branch_root = output_root / args.branch_label
    merged_root = output_root / args.merged_label
    branch_subs = substitutions_for(
        Path(branch_manifest["repo_root"]), output_root, args.branch_label
    )
    merged_subs = substitutions_for(
        Path(merged_manifest["repo_root"]), output_root, args.merged_label
    )

    side_findings: list[str] = []
    for label, manifest, expected_side in (
        (args.branch_label, branch_manifest, "branch"),
        (args.merged_label, merged_manifest, "merged"),
    ):
        if manifest.get("side") != expected_side:
            side_findings.append(
                f"{label} holds the {manifest.get('side')!r} side, not {expected_side!r}"
            )
    version = branch_manifest["vllm_version"]
    if merged_manifest["vllm_version"] != version:
        side_findings.append(
            f"the two labels describe different versions: {version!r} and "
            f"{merged_manifest['vllm_version']!r}"
        )
        return _report_side_findings(side_findings)

    cases = {case.case_id: case for case in build_cases(version)}
    schema_map = CONFIG_SCHEMA_MAPS.get(branch_manifest["git_head"])
    if schema_map is None:
        side_findings.append(
            f"no config schema map for the branch revision "
            f"{branch_manifest['git_head']}, so its config.json cannot be "
            "migrated into the current schema"
        )
    schema_map_findings = (
        schema_map.flat_field_findings(
            field.name for field in fields(create_flat_dataclass(SimulationConfig))
        )
        if schema_map is not None
        else []
    )

    identical: list[str] = []
    mismatched: list[dict] = []
    failures: list[dict] = []
    missing: list[str] = []
    missing_evidence: list[dict] = []
    definition_mismatches: list[dict] = []

    for case_id in sorted(set(branch_results) | set(merged_results) | set(cases)):
        branch_record = branch_results.get(case_id)
        merged_record = merged_results.get(case_id)
        if branch_record is None or merged_record is None:
            missing.append(case_id)
            continue

        # The two sides are joined by case id, so the id has to have meant the
        # same case definition on both of them, and the one the fixture holds
        # now.  Otherwise the comparison reports on two different runs.
        digests = {
            "branch": branch_record.get("case_digest"),
            "merged": merged_record.get("case_digest"),
            "fixture": cases[case_id].definition_digest() if case_id in cases else None,
        }
        if len(set(digests.values())) != 1:
            definition_mismatches.append({"case_id": case_id, **digests})
            continue

        side_status = {
            side: (record["returncode"], record["error"], record.get("log_tail"))
            for side, record in (("branch", branch_record), ("merged", merged_record))
            if record["returncode"] != 0 or record["error"]
        }
        if side_status:
            failures.append({"case_id": case_id, **{
                side: {"returncode": code, "error": error, "log_tail": tail}
                for side, (code, error, tail) in side_status.items()
            }})
            continue

        evidence_problems = {
            side: reason
            for side, reason in (
                ("branch", missing_evidence_for(branch_record, branch_root)),
                ("merged", missing_evidence_for(merged_record, merged_root)),
            )
            if reason is not None
        }
        if evidence_problems:
            missing_evidence.append({"case_id": case_id, **evidence_problems})
            continue

        differences = compare_artifact_directories(
            branch_root / branch_record["artifact_dir"],
            merged_root / merged_record["artifact_dir"],
            branch_subs,
            merged_subs,
            config_schema_map=schema_map,
            command_args=(*branch_record.get("args", ()), *branch_record.get("branch_args", ())),
        )
        if differences:
            mismatched.append({
                "case_id": case_id,
                "differences": [difference.as_record() for difference in differences],
            })
        else:
            identical.append(case_id)

    compared_ids = set(identical) | {entry["case_id"] for entry in mismatched}
    not_compared = sorted(set(cases) - compared_ids)
    provenance_findings = (
        side_provenance_findings(args.branch_label, branch_results)
        + side_provenance_findings(args.merged_label, merged_results)
    )

    report = {
        "vllm_version": version,
        "branch": {
            "label": args.branch_label,
            "repo_root": branch_manifest["repo_root"],
            "git_head": branch_manifest["git_head"],
            "source_branch": branch_manifest.get("source_branch"),
        },
        "merged": {
            "label": args.merged_label,
            "repo_root": merged_manifest["repo_root"],
            "git_head": merged_manifest["git_head"],
        },
        "config_schema_map": schema_map.source_revision if schema_map is not None else None,
        "schema_map_findings": schema_map_findings,
        "side_findings": side_findings,
        "identical_cases": identical,
        "mismatched_cases": mismatched,
        "cases_that_failed_to_run": failures,
        "cases_missing_from_one_side": missing,
        "cases_with_missing_evidence": missing_evidence,
        "cases_with_differing_definitions": definition_mismatches,
        "cases_not_compared": not_compared,
        "provenance_findings": provenance_findings,
        "cases_compared": len(compared_ids),
        "case_table_size": len(cases),
    }
    report_path = output_root / f"comparison_{version}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"version {version}")
    print(f"branch {args.branch_label} @ {branch_manifest['git_head'][:12]} "
          f"({branch_manifest.get('source_branch')})")
    print(f"merged {args.merged_label} @ {merged_manifest['git_head'][:12]}")
    if schema_map is not None:
        print(f"config schema map of {schema_map.source_revision[:12]}: "
              f"{len(schema_map_findings)} findings")
        for finding in schema_map_findings:
            print(f"  SCHEMA MAP {finding}")
    print(f"cases compared: {len(compared_ids)} of {len(cases)}")
    print(f"identical: {len(identical)}")
    print(f"mismatched: {len(mismatched)}")
    print(f"cases that failed to run: {len(failures)}")
    print(f"cases missing from one side: {len(missing)}")
    print(f"cases with missing evidence: {len(missing_evidence)}")
    print(f"cases with differing definitions: {len(definition_mismatches)}")
    for entry in mismatched:
        print(f"\nMISMATCH {entry['case_id']}")
        for difference in entry["differences"]:
            print(f"  {difference['artifact']} [{difference['kind']}] {difference['detail']}")
    for entry in failures:
        print(f"\nFAILED {entry['case_id']}")
        for side in ("branch", "merged"):
            if side in entry:
                print(f"  {side}: rc={entry[side]['returncode']} {entry[side]['error'] or ''}")
                for line in (entry[side]["log_tail"] or "").splitlines():
                    print(f"    {line}")
    for entry in missing_evidence:
        sides = ", ".join(f"{side}: {reason}" for side, reason in entry.items()
                          if side != "case_id")
        print(f"\nMISSING EVIDENCE {entry['case_id']}: {sides}")
    for entry in definition_mismatches:
        print(f"\nDIFFERENT DEFINITION {entry['case_id']}: "
              f"branch {entry['branch']} merged {entry['merged']} "
              f"fixture {entry['fixture']}")
    for finding in provenance_findings + side_findings:
        print(f"\nFINDING {finding}")
    if not_compared:
        print(f"\nINCOMPLETE: {len(not_compared)} case(s) of the {version} table "
              f"were not compared: {', '.join(not_compared)}")
    print(f"\nreport: {report_path}")

    failed = bool(
        schema_map_findings
        or side_findings
        or mismatched
        or failures
        or missing
        or missing_evidence
        or definition_mismatches
        or not_compared
        or provenance_findings
    )
    return 1 if failed else 0


def _report_side_findings(findings: Sequence[str]) -> int:
    for finding in findings:
        print(f"FINDING {finding}", file=sys.stderr)
    return 1


def list_cases(args: argparse.Namespace) -> int:
    for version in ([args.version] if args.version else available_versions()):
        cases = build_cases(version)
        print(f"{version}: {len(cases)} cases from "
              f"{cases[0].source_branch} @ {cases[0].source_revision[:12]}")
        for case in cases:
            print(f"  {case.case_id:<44} {case.purpose}")
            print(f"  {'':<44} {case.runner}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="capture one side of one version")
    run_parser.add_argument("--repo-root", required=True, help="checkout of the simulator under test")
    run_parser.add_argument("--side", required=True, choices=("branch", "merged"))
    run_parser.add_argument("--version", required=True, help="vLLM version label of the fixture")
    run_parser.add_argument("--label", required=True, help="name of this side")
    run_parser.add_argument("--output-root", required=True)
    run_parser.add_argument("--python-bin", default=sys.executable)
    run_parser.add_argument("--jobs", type=int, default=4)
    run_parser.add_argument("--case-filter", default=None, help="substring of case_id")
    run_parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    run_parser.add_argument("--continue-on-failure", action="store_true",
                            help="exit 0 even when some cases produced no artifacts")
    run_parser.set_defaults(func=run_label)

    compare_parser = subparsers.add_parser("compare", help="compare two captured sides")
    compare_parser.add_argument("--output-root", required=True)
    compare_parser.add_argument("--branch-label", required=True)
    compare_parser.add_argument("--merged-label", required=True)
    compare_parser.set_defaults(func=compare_labels)

    list_parser = subparsers.add_parser("list", help="print the reference case table")
    list_parser.add_argument("--version", default=None)
    list_parser.set_defaults(func=list_cases)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

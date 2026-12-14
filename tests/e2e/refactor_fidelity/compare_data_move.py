#!/usr/bin/env python3
"""One-time comparison for the step-2 profiling data move.

Step 2 of the vLLM version merge moves the checked-in profiling data from
``data/profiling/`` to ``data/profiling/vllm/v0.10.2/``, removes the D7
directories and adds ``--vllm_version``.  No simulated number changes, but
three things that ``run_matrix.py compare`` reads as differences do:

- ``config.json`` holds the moved profiling paths and the new key;
- the two trained smoke cases pass ``DATA_DIR_BASE``, so their definitions
  change;
- predictor cache names carry a hash of the predictor config, which includes
  the input path templates, and model pickles store that hash.

This script accepts exactly those changes.  Capture both sides with
``--clean-cache``, copy each side's ``<repo-root>/cache`` to
``<output-root>/<label>/predictor_cache``, then run it from the candidate
checkout:

    PYTHONPATH=$PWD python tests/e2e/refactor_fidelity/compare_data_move.py \\
        --output-root "$FRONTIER_TMP_ROOT/refactor-fidelity" \\
        --baseline-label main_7fdafcfb --candidate-label step2_data_move

The checks run in this order and all of them run every time:

1. The schema map: this checkout's flat config fields equal the baseline
   fields plus the added keys, and every template entry is the path move.
2. The data inventory, read from the two commits: every baseline file is
   either removed under D7 or moved with equal sha256, and nothing else
   appears under ``data/profiling/``.  Every file entry of the map is one of
   the moved pairs.
3. Every case: equal definition (apart from the two smoke cases), success on
   both sides, artifacts on disk, and equal artifacts after the baseline
   ``config.json`` is migrated through the schema map.
4. The predictor caches: equal listings to the manifests, and per name group
   equal file contents once each file's own hash is masked in its name and
   bytes.

The report goes to ``<output-root>/comparison_data_move.json``.  The exit
status is 0 only when no check has a finding.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Sequence

from frontier.config.config import SimulationConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from frontier.config.vllm_versions import DEFAULT_VLLM_VERSION, profiling_data_dir
from tests.e2e.refactor_fidelity.cases import build_cases
from tests.e2e.refactor_fidelity.compare import (
    compare_artifact_directories,
    list_artifacts,
    split_cache_name,
    substitutions_for,
)
from tests.e2e.refactor_fidelity.config_schema_maps import CONFIG_SCHEMA_MAPS, ConfigSchemaMap
from tests.e2e.refactor_fidelity.run_matrix import (
    load_side,
    missing_evidence_for,
    populated_by_one_clean_full_run,
    side_provenance_findings,
)


OLD_ROOT = "data/profiling"
NEW_ROOT = profiling_data_dir(DEFAULT_VLLM_VERSION)
TEMPLATE_ROOT = profiling_data_dir("{VLLM_VERSION}")

#: D7: the Vidur-format data that step 2 removes instead of moving, relative
#: to ``OLD_ROOT``.
D7_REMOVED_DIRS = (
    "compute/a100",
    "compute/a40",
    "compute/a800/meta-llama",
    "compute/h100",
    "network/a100_dgx",
    "network/a100_pairwise_nvlink",
    "network/a40_pairwise_nvlink",
    "network/a800_dgx",
    "network/a800_pairwise_nvlink",
    "network/h100_dgx",
    "network/h100_pairwise_nvlink",
)

#: Baseline and candidate definition digests of the cases whose
#: ``DATA_DIR_BASE`` moves with the data.
DEFINITION_CHANGES = {
    "trained_dense_csv_smoke": ("b194c87557c20493", "ec9fa3c9a12d9a25"),
    "trained_moe_csv_smoke": ("68fbc76e30ad625f", "cb291a281026e408"),
}

CACHE_COPY = "predictor_cache"
#: Each lock file suffix and the suffix of the artifact it guards.
LOCK_SUFFIXES = {"_model_lock.file": ".pkl", "_prediction_lock.file": "_predictions.pkl"}


def schema_map_findings(schema_map: ConfigSchemaMap, current_fields: Sequence[str]) -> list[str]:
    findings = schema_map.flat_field_findings(current_fields)
    for entry in schema_map.templates:
        moved = entry.old.replace(f"{OLD_ROOT}/", f"{TEMPLATE_ROOT}/", 1)
        if entry.new != moved:
            findings.append(f"{entry.field}: template {entry.old!r} moves to {moved!r}, not {entry.new!r}")
    return findings


def profiling_inventory(repo_root: Path, revision: str) -> dict[str, str]:
    """Return the sha256 of every file under ``OLD_ROOT`` at ``revision``."""

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args], capture_output=True, check=True,
        ).stdout

    names = git("ls-tree", "-r", "-z", "--name-only", revision, "--", OLD_ROOT).decode().split("\0")
    return {
        name: hashlib.sha256(git("show", f"{revision}:{name}")).hexdigest()
        for name in names
        if name
    }


def _removed_by_d7(relative: str) -> bool:
    return any(relative.startswith(f"{directory}/") for directory in D7_REMOVED_DIRS)


def data_move_findings(
    baseline: dict[str, str], candidate: dict[str, str]
) -> tuple[list[str], dict[str, int]]:
    """Check that the candidate inventory is the baseline one, moved and pruned."""

    old = {path.removeprefix(f"{OLD_ROOT}/"): digest for path, digest in baseline.items()}
    moved = {
        path.removeprefix(f"{NEW_ROOT}/"): digest
        for path, digest in candidate.items()
        if path.startswith(f"{NEW_ROOT}/")
    }
    findings = [
        f"{path}: outside {NEW_ROOT}/" for path in sorted(candidate) if not path.startswith(f"{NEW_ROOT}/")
    ]
    removed = 0
    for relative, digest in sorted(old.items()):
        if _removed_by_d7(relative):
            removed += 1
            if relative in moved:
                findings.append(f"{relative}: removed by D7 but still present under {NEW_ROOT}/")
        elif relative not in moved:
            findings.append(f"{relative}: missing from {NEW_ROOT}/ and not removed by D7")
        elif moved[relative] != digest:
            findings.append(f"{relative}: sha256 {digest[:16]} became {moved[relative][:16]}")
    findings.extend(f"{relative}: new under {NEW_ROOT}/ without a source" for relative in sorted(set(moved) - set(old)))
    findings.extend(
        f"{directory}: D7 directory has no file at the baseline"
        for directory in D7_REMOVED_DIRS
        if not any(relative.startswith(f"{directory}/") for relative in old)
    )
    return findings, {"moved": len(old) - removed, "removed_by_d7": removed}


def file_entry_findings(schema_map: ConfigSchemaMap, baseline: dict[str, str], candidate: dict[str, str]) -> list[str]:
    findings = []
    for entry in schema_map.files:
        relative = entry.old.removeprefix(f"{OLD_ROOT}/")
        if entry.old not in baseline or _removed_by_d7(relative):
            findings.append(f"{entry.field}: {entry.old} is not a moved baseline file")
        elif entry.new != f"{NEW_ROOT}/{relative}" or entry.new not in candidate:
            findings.append(f"{entry.field}: {entry.old} moved to {NEW_ROOT}/{relative}, not {entry.new}")
    return findings


def case_findings(
    output_root: Path,
    labels: tuple[str, str],
    sides: tuple[tuple[dict, dict[str, dict]], tuple[dict, dict[str, dict]]],
    schema_map: ConfigSchemaMap,
    full_case_set: set[str],
) -> tuple[dict[str, list], list[str]]:
    (baseline_manifest, baseline_results), (candidate_manifest, candidate_results) = sides
    baseline_root, candidate_root = (output_root / label for label in labels)
    baseline_subs = substitutions_for(Path(baseline_manifest["repo_root"]), output_root, labels[0])
    candidate_subs = substitutions_for(Path(candidate_manifest["repo_root"]), output_root, labels[1])

    findings: dict[str, list] = {}
    identical: list[str] = []
    for case_id in sorted(full_case_set | set(baseline_results) | set(candidate_results)):
        baseline_record = baseline_results.get(case_id)
        candidate_record = candidate_results.get(case_id)
        if case_id not in full_case_set or baseline_record is None or candidate_record is None:
            findings[case_id] = ["missing from the case table or from a result table"]
            continue
        digests = (baseline_record["case_digest"], candidate_record["case_digest"])
        if digests[0] != digests[1] and DEFINITION_CHANGES.get(case_id) != digests:
            findings[case_id] = [f"case definition {digests[0]} became {digests[1]}"]
            continue
        problems = [
            f"{side} returncode {record['returncode']} error {record['error']}"
            for side, record in (("baseline", baseline_record), ("candidate", candidate_record))
            if record["returncode"] != 0 or record["error"]
        ]
        problems.extend(
            f"{side}: {reason}"
            for side, reason in (
                ("baseline", missing_evidence_for(baseline_record, baseline_root)),
                ("candidate", missing_evidence_for(candidate_record, candidate_root)),
            )
            if reason is not None
        )
        if problems:
            findings[case_id] = problems
            continue
        differences = compare_artifact_directories(
            baseline_root / baseline_record["artifact_dir"],
            candidate_root / candidate_record["artifact_dir"],
            baseline_subs,
            candidate_subs,
            config_schema_map=schema_map,
        )
        if differences:
            findings[case_id] = [difference.as_record() for difference in differences]
        else:
            identical.append(case_id)
    return findings, identical


def _masked_cache_groups(cache_dir: Path) -> dict[tuple[str, str], Counter]:
    """Group cache files by name with the hash masked, counting masked contents."""

    groups: dict[tuple[str, str], Counter] = {}
    for name in list_artifacts(cache_dir):
        stem, digest, suffix = split_cache_name(name)
        masked = (cache_dir / name).read_bytes().replace(digest.encode(), b"<HASH>")
        groups.setdefault((stem, suffix), Counter())[hashlib.sha256(masked).hexdigest()] += 1
    return groups


def _lock_findings(label: str, names: Sequence[str]) -> list[str]:
    digests: dict[str, set[str]] = {}
    for name in names:
        _stem, digest, suffix = split_cache_name(name)
        digests.setdefault(suffix, set()).add(digest)
    return [
        f"{label}: {lock_suffix} hashes differ from the {artifact_suffix} hashes"
        for lock_suffix, artifact_suffix in LOCK_SUFFIXES.items()
        if digests.get(lock_suffix, set()) != digests.get(artifact_suffix, set())
    ]


def cache_findings(
    output_root: Path, labels: tuple[str, str], manifests: tuple[dict, dict], full_case_set: set[str]
) -> list[str]:
    findings: list[str] = []
    groups = []
    for label, manifest in zip(labels, manifests):
        cache_dir = output_root / label / CACHE_COPY
        names = list_artifacts(cache_dir)
        if not populated_by_one_clean_full_run(manifest, full_case_set):
            findings.append(f"{label}: the cache was not populated by one clean run of the whole table")
        if names != sorted(manifest["cache_files"]):
            findings.append(f"{label}: {cache_dir} does not hold the files the manifest lists")
        findings.extend(_lock_findings(label, names))
        groups.append(_masked_cache_groups(cache_dir))
    baseline_groups, candidate_groups = groups
    for stem, suffix in sorted(set(baseline_groups) | set(candidate_groups)):
        baseline_counts = baseline_groups.get((stem, suffix), Counter())
        candidate_counts = candidate_groups.get((stem, suffix), Counter())
        if baseline_counts != candidate_counts:
            findings.append(
                f"{stem or '<lock>'}{suffix}: {sum(baseline_counts.values())} baseline and "
                f"{sum(candidate_counts.values())} candidate files, "
                f"{sum((baseline_counts - candidate_counts).values())} without an equal partner"
            )
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--baseline-label", required=True)
    parser.add_argument("--candidate-label", required=True)
    args = parser.parse_args(argv)

    output_root = Path(args.output_root).resolve()
    labels = (args.baseline_label, args.candidate_label)
    sides = (load_side(output_root, labels[0]), load_side(output_root, labels[1]))
    (baseline_manifest, baseline_results), (candidate_manifest, candidate_results) = sides
    schema_map = CONFIG_SCHEMA_MAPS[baseline_manifest["git_head"]]
    full_case_set = {case.case_id for case in build_cases()}

    current_fields = [field.name for field in dataclasses.fields(create_flat_dataclass(SimulationConfig))]
    repo_root = Path(candidate_manifest["repo_root"])
    baseline_inventory = profiling_inventory(repo_root, baseline_manifest["git_head"])
    candidate_inventory = profiling_inventory(repo_root, candidate_manifest["git_head"])
    inventory_findings, inventory_counts = data_move_findings(baseline_inventory, candidate_inventory)
    per_case, identical = case_findings(output_root, labels, sides, schema_map, full_case_set)

    report = {
        "baseline": {"label": labels[0], "git_head": baseline_manifest["git_head"]},
        "candidate": {"label": labels[1], "git_head": candidate_manifest["git_head"]},
        "schema_map_findings": schema_map_findings(schema_map, current_fields),
        "data_move_findings": inventory_findings,
        "data_move_counts": inventory_counts,
        "file_entry_findings": file_entry_findings(schema_map, baseline_inventory, candidate_inventory),
        "provenance_findings": (
            side_provenance_findings(labels[0], baseline_results)
            + side_provenance_findings(labels[1], candidate_results)
        ),
        "case_findings": per_case,
        "identical_cases": identical,
        "cache_findings": cache_findings(
            output_root, labels, (baseline_manifest, candidate_manifest), full_case_set,
        ),
    }
    report_path = output_root / "comparison_data_move.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    finding_keys = (
        "schema_map_findings", "data_move_findings", "file_entry_findings",
        "provenance_findings", "case_findings", "cache_findings",
    )
    for key in finding_keys:
        print(f"{key}: {len(report[key])}")
    print(f"data move: {inventory_counts['moved']} moved, {inventory_counts['removed_by_d7']} removed by D7")
    print(f"identical cases: {len(identical)} of {len(full_case_set)}")
    print(f"report: {report_path}")
    return 1 if any(report[key] for key in finding_keys) else 0


if __name__ == "__main__":
    raise SystemExit(main())

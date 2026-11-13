#!/usr/bin/env python3
"""One-time check of the step-7 branch data move.

Step 7 of the vLLM version merge moves the profiling data that the GLM and
Step branches added under ``data/profiling/`` into their version directories
(D8, D19): the GLM additions to ``data/profiling/vllm/v0.28.0/`` and the Step
additions to ``data/profiling/vllm/step-5-preview/``.

- ``MOVED`` lists the files that move unchanged.  Each keeps its path below
  ``data/profiling/``, so the predictor input templates of the branch schema
  maps move by the same rule as ``main``'s templates did at step 2.
- ``CONVERTED`` lists the files whose content changes, each with its receipt
  (D20, D28; ``design.md`` section 2.5).  A receipt records the output's
  sha256 and, per source, the path and sha256 the output was built from.  A
  source inside the moved data names no revision and must be a baseline file
  that the move removes; a source from the branch task records names the
  branch revision that holds it.

Run it once from the candidate checkout:

    PYTHONPATH=$PWD python tests/e2e/refactor_fidelity/branch_data_move.py \\
        --baseline <commit before the move> --candidate <move commit>

It reads both inventories from git, prints every finding and exits with 0
only when there is none.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Callable, Sequence

from frontier.config.vllm_versions import PROFILING_DATA_ROOT, profiling_data_dir
from tests.e2e.refactor_fidelity.compare_data_move import OLD_ROOT, profiling_inventory
from tests.e2e.refactor_fidelity.config_schema_maps import (
    GLM_00D7E15A,
    STEP7_DATA_MOVE,
    STEP_EFAA67F0,
    ConfigSchemaMap,
)

GLM_VERSION = "v0.28.0"
STEP_VERSION = "step-5-preview"

#: Files that move unchanged, relative to ``OLD_ROOT``, by target version.
MOVED = {
    GLM_VERSION: (
        *(
            f"compute/h200/deepseek-ai/DeepSeek-V4-Flash/{name}.csv"
            for name in (
                "attention_graph_replay_kernel_only",
                "kernel_gap",
                "linear_op_kernel_only",
                "model_runner_block_kernel_only",
                "model_runner_replay_kernel_only",
                "moe_kernel_only",
            )
        ),
        *(
            f"compute/h800/zai-org/GLM-5.3/{name}"
            for name in (
                "SHA256SUMS",
                "dsa_attention.csv",
                "dsa_attention_kernel_only.csv",
                "linear_op.csv",
                "linear_op_kernel_only.csv",
                "moe.csv",
                "moe_config.yaml",
                "moe_kernel_only.csv",
            )
        ),
        "network/h200_dgx/summary.csv",
        "network/h200_dgx/summary_provenance.json",
        "network/h800_dgx/summary.csv",
        "network/h800_dgx/nixl_summary.csv",
    ),
}

#: Files whose content changes, relative to the version directory, each with
#: its receipt in the same version directory.
CONVERTED = {
    STEP_VERSION: {
        "network/h200_dgx/summary.csv": "network/h200_dgx/summary_provenance.json",
        "network/h800_dgx/summary.csv": "network/h800_dgx/summary_provenance.json",
        "network/h200_dgx/stepfun-ai/Step-5-Preview/nixl_read_cost.json":
            "network/h200_dgx/stepfun-ai/Step-5-Preview/nixl_read_cost_provenance.json",
    },
}

BRANCH_SCHEMA_MAPS = (GLM_00D7E15A, STEP_EFAA67F0)


def path_map() -> dict[str, str]:
    """Return the old and new repository path of every unchanged file."""

    return {
        f"{OLD_ROOT}/{relative}": f"{profiling_data_dir(version)}/{relative}"
        for version, relatives in MOVED.items()
        for relative in relatives
    }


def receipts() -> dict[str, str]:
    """Return the repository path of every converted file and of its receipt."""

    return {
        f"{profiling_data_dir(version)}/{output}": f"{profiling_data_dir(version)}/{receipt}"
        for version, outputs in CONVERTED.items()
        for output, receipt in outputs.items()
    }


def template_findings(schema_maps: Sequence[ConfigSchemaMap] = BRANCH_SCHEMA_MAPS) -> list[str]:
    """Check that every branch template moves by the step-7 path map rule."""

    findings = []
    template_root = profiling_data_dir("{VLLM_VERSION}")
    for schema_map in schema_maps:
        for entry in schema_map.templates:
            moved = entry.old.replace(f"{OLD_ROOT}/", f"{template_root}/", 1)
            if entry.new != moved or entry.source != STEP7_DATA_MOVE:
                findings.append(
                    f"{schema_map.source_revision[:8]} {entry.field}: {entry.old!r} -> {entry.new!r} "
                    f"({entry.source}) is not the step-7 move to {moved!r}"
                )
    return findings


def branch_move_findings(
    baseline: dict[str, str],
    candidate: dict[str, str],
    read_receipt: Callable[[str], dict],
    branch_digest: Callable[[str, str], str],
) -> list[str]:
    """Check the candidate inventory against the baseline through the path map.

    ``read_receipt`` returns a receipt of the candidate as parsed JSON, and
    ``branch_digest`` the sha256 of a path at a branch revision.
    """

    findings = []
    consumed = set()
    for old, new in path_map().items():
        consumed.add(old)
        if old not in baseline:
            findings.append(f"{old}: not in the baseline")
        elif candidate.get(new) != baseline[old]:
            findings.append(f"{old}: sha256 {baseline[old][:16]} is not the sha256 of {new}")
    for output, receipt_path in receipts().items():
        if output not in candidate or receipt_path not in candidate:
            findings.append(f"{output}: the file or its receipt {receipt_path} is missing")
            continue
        receipt = read_receipt(receipt_path)
        if receipt["sha256"] != candidate[output]:
            findings.append(f"{output}: sha256 {candidate[output][:16]} is not the receipt's output")
        for source in receipt["sources"]:
            if "revision" in source:
                digest = branch_digest(source["revision"], source["path"])
            else:
                consumed.add(source["path"])
                digest = baseline.get(source["path"])
            if digest != source["sha256"]:
                findings.append(f"{output}: source {source['path']} has sha256 {digest}, not the receipt's")
    produced = set(path_map().values()) | set(receipts()) | set(receipts().values())
    for path, digest in sorted(baseline.items()):
        if path in consumed:
            if path in candidate:
                findings.append(f"{path}: moved or converted but still present")
        elif candidate.get(path) != digest:
            findings.append(f"{path}: changed or removed outside the path map")
    for path in sorted(set(candidate) - set(baseline) - produced):
        findings.append(f"{path}: new without a source")
    for path in sorted(candidate):
        if not path.startswith(f"{PROFILING_DATA_ROOT}/"):
            findings.append(f"{path}: outside the version directories")
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()

    def show(revision: str, path: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{revision}:{path}"], capture_output=True, check=True,
        ).stdout

    findings = template_findings() + branch_move_findings(
        profiling_inventory(repo_root, args.baseline),
        profiling_inventory(repo_root, args.candidate),
        lambda path: json.loads(show(args.candidate, path)),
        lambda revision, path: hashlib.sha256(show(revision, path)).hexdigest(),
    )
    for finding in findings:
        print(finding)
    print(f"moved: {len(path_map())}, converted: {len(receipts())}, findings: {len(findings)}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())

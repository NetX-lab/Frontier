"""The reference cases of the vLLM versions this branch merged.

One fixture per version lives in ``tests/fixtures/vllm_versions/<version>/``.
It holds the ``frontier.main`` arguments of the structural runs that its source
branch used as its own evidence, taken from that branch's runners at the
revision the fixture records, plus the request traces those runners wrote.

The arguments are split three ways so that one case definition drives both
simulators:

- ``args`` is what both sides pass.
- ``branch_args`` is what only the source branch passes: the config fields
  the version table replaced with a variant, the fields this branch replaced
  by another field, and a setting this branch takes from the version table.
- ``merged_args`` is what only this branch accepts: ``--vllm_version``, the
  fields that replace a branch field, and for the GLM cases the all-to-all
  backend that selects sequence-parallel MoE, which the GLM branch assumed
  without a config field (D39).

``{repo}`` resolves to the checkout under test and ``{inputs}`` to the case's
own copy of the fixture inputs, so each side reads the same request trace
through a path that normalizes to the same token in the comparison.

One deliberate deviation from the runners: the two Step placement cases store
the stage batch ledger, which their runner turns off outside its single-request
scenario, so that every short case writes it on both sides and the comparison
covers it.  The two Step workload cases are formal cases and keep the output
set of their own runner, which that ledger is not part of.

The two Step workload cases pass ``--decode_cuda_graph_mode
full_and_piecewise`` on the branch side only.  The Step branch defaults the
graph mode to ``none``, so its command has to name the mode.  This branch
takes ``full_and_piecewise`` from the version table, and a flag equal to the
table's value would hide a later change of the table.  The same two cases run
both roles with a batch queue of two: the branch states it as
``max_concurrent_batches 2`` and this branch as ``async_scheduling``.

The Step measured-collective case reads its collective summary as a case
input, so both sides price from the same bytes.  The input links to the
pooled ``data/profiling/vllm/step-5-preview/network/h200_dgx/summary.csv``
that replaced the branch's per-job DP2 and DP4 summaries (D28), and the
branch side therefore runs the source revision with the pooled summary.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "vllm_versions"
FIXTURE_NAME = "reference_cases.json"
SIDES = ("branch", "merged")


@dataclass(frozen=True)
class ReferenceCase:
    """One reference run of one vLLM version, on either side."""

    case_id: str
    vllm_version: str
    source_revision: str
    source_branch: str
    runner: str
    purpose: str
    args: tuple[str, ...]
    branch_args: tuple[str, ...]
    merged_args: tuple[str, ...]
    inputs: tuple[str, ...]

    @property
    def fixture_input_dir(self) -> Path:
        return FIXTURE_ROOT / self.vllm_version / "inputs" / self.case_id

    def arguments(self, side: str, repo_root: Path, inputs_dir: Path) -> list[str]:
        """Return the ``frontier.main`` arguments for one side of this case."""

        if side not in SIDES:
            raise ValueError(f"side must be one of {list(SIDES)}, got {side!r}")
        side_args = self.branch_args if side == "branch" else self.merged_args
        return [
            argument.replace("{repo}", str(repo_root)).replace("{inputs}", str(inputs_dir))
            for argument in (*self.args, *side_args)
        ]

    def as_record(self) -> dict:
        return {
            "case_id": self.case_id,
            "vllm_version": self.vllm_version,
            "source_revision": self.source_revision,
            "source_branch": self.source_branch,
            "runner": self.runner,
            "purpose": self.purpose,
            "args": list(self.args),
            "branch_args": list(self.branch_args),
            "merged_args": list(self.merged_args),
            "inputs": list(self.inputs),
            "case_digest": self.definition_digest(),
        }

    def definition_digest(self) -> str:
        """Digest what decides the two runs this case id names.

        The two sides are joined by case id, so the id has to have meant the
        same pair of runs on both of them.  ``runner`` and ``purpose`` are
        documentation of where the case came from and change nothing about
        either subprocess, so they stay out of the digest.
        """

        payload = json.dumps(
            {
                "vllm_version": self.vllm_version,
                "source_revision": self.source_revision,
                "args": list(self.args),
                "branch_args": list(self.branch_args),
                "merged_args": list(self.merged_args),
                "inputs": list(self.inputs),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def available_versions() -> list[str]:
    """Return the versions that have a reference fixture."""

    return sorted(
        path.parent.name for path in FIXTURE_ROOT.glob(f"*/{FIXTURE_NAME}")
    )


def build_cases(vllm_version: str) -> list[ReferenceCase]:
    """Load the reference cases of one version from its fixture."""

    fixture_path = FIXTURE_ROOT / vllm_version / FIXTURE_NAME
    if not fixture_path.is_file():
        raise FileNotFoundError(
            f"no reference fixture for {vllm_version!r} at {fixture_path}; "
            f"versions with a fixture: {', '.join(available_versions())}"
        )
    document = json.loads(fixture_path.read_text(encoding="utf-8"))
    if document["vllm_version"] != vllm_version:
        raise ValueError(
            f"{fixture_path} describes {document['vllm_version']!r} but sits in "
            f"the {vllm_version!r} directory"
        )

    cases: list[ReferenceCase] = []
    seen: set[str] = set()
    for entry in document["cases"]:
        if entry["case_id"] in seen:
            raise ValueError(f"{fixture_path} repeats the case id {entry['case_id']!r}")
        seen.add(entry["case_id"])
        case = ReferenceCase(
            case_id=entry["case_id"],
            vllm_version=vllm_version,
            source_revision=document["source_revision"],
            source_branch=document["source_branch"],
            runner=entry["runner"],
            purpose=entry["purpose"],
            args=tuple(entry["args"]),
            branch_args=tuple(entry["branch_args"]),
            merged_args=tuple(entry["merged_args"]),
            inputs=tuple(entry["inputs"]),
        )
        for name in case.inputs:
            path = case.fixture_input_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"{case.case_id} declares a missing input: {path}")
        cases.append(case)
    return cases

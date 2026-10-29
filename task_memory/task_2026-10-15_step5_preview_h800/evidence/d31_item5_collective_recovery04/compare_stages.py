"""Record the stage03-to-stage04 diff and the frozen stage03 source hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path("/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9")
STAGE03 = REPO / "task_memory/step5_comm/d31_item5_collective03"
STAGE04 = REPO / "task_memory/step5_comm/d31_item5_collective04"
OUTPUT = Path("/data/ycfeng/tmp/d31_item5_collective_recovery04/repro/"
              "stage03_stage04_comparison_20261029d.json")
LABELS = ("control5", "before5", "single1", "after5")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_hashes(stage: Path) -> dict[str, str]:
    return {str(path.relative_to(stage)): sha256(path)
            for path in sorted(stage.rglob("*")) if path.is_file()}


def diff_json(old, new, path: str = "") -> list[dict]:
    rows = []
    if type(old) is not type(new):
        return [{"path": path, "before": old, "after": new}]
    if isinstance(old, dict):
        for key in sorted(set(old) | set(new)):
            child = f"{path}/{key}"
            if key not in old:
                rows.append({"path": child, "before": "<missing>", "after": new[key]})
            elif key not in new:
                rows.append({"path": child, "before": old[key], "after": "<missing>"})
            else:
                rows.extend(diff_json(old[key], new[key], child))
    elif old != new:
        rows.append({"path": path, "before": old, "after": new})
    return rows


def main() -> None:
    old_hashes, new_hashes = file_hashes(STAGE03), file_hashes(STAGE04)
    common = sorted(set(old_hashes) & set(new_hashes))
    stage03_frozen = json.loads((STAGE03 / "sequence_sha256.json").read_text())
    frozen_rows = [{"path": relative, "expected": digest,
                    "actual": sha256(STAGE03 / relative)}
                   for relative, digest in sorted(stage03_frozen.items())]
    json_diffs = {}
    for relative in common:
        if relative.endswith(".json") and old_hashes[relative] != new_hashes[relative]:
            json_diffs[relative] = diff_json(
                json.loads((STAGE03 / relative).read_text()),
                json.loads((STAGE04 / relative).read_text()))
    shared_old = json.loads((STAGE03 / "control5/job.json").read_text())["source_hashes"]
    shared_new = json.loads((STAGE04 / "control5/job.json").read_text())["source_hashes"]
    shared_changes = {key: {"before": shared_old.get(key), "after": shared_new.get(key)}
                      for key in sorted(set(shared_old) | set(shared_new))
                      if not key.startswith("task_memory/")
                      and shared_old.get(key) != shared_new.get(key)}
    receipt = {
        "repository_head": __import__("subprocess").check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "stage03": str(STAGE03), "stage04": str(STAGE04),
        "stage03_file_count": len(old_hashes), "stage04_file_count": len(new_hashes),
        "identical_files": [key for key in common if old_hashes[key] == new_hashes[key]],
        "changed_files": [key for key in common if old_hashes[key] != new_hashes[key]],
        "stage03_runtime_receipts_only": sorted(set(old_hashes) - set(new_hashes)),
        "stage04_only_files": sorted(set(new_hashes) - set(old_hashes)),
        "import_fix_files": ["collective_worker.py"],
        "fresh_name_files": [key for key in common
                             if old_hashes[key] != new_hashes[key]
                             and key != "collective_worker.py"],
        "json_leaf_differences": json_diffs,
        "shared_repository_source_hash_changes": shared_changes,
        "stage03_sequence_hashes": {"listed": len(frozen_rows),
                                    "unchanged": sum(row["expected"] == row["actual"]
                                                     for row in frozen_rows),
                                    "rows": frozen_rows},
    }
    OUTPUT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({
        "receipt": str(OUTPUT), "changed": len(receipt["changed_files"]),
        "stage03_runtime_receipts_only": receipt["stage03_runtime_receipts_only"],
        "stage03_frozen_unchanged": f"{receipt['stage03_sequence_hashes']['unchanged']}"
                                    f"/{receipt['stage03_sequence_hashes']['listed']}",
        "shared_repository_source_hash_changes": shared_changes}, indent=2))


if __name__ == "__main__":
    main()

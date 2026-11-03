"""Delete the stale D31 temporary trees approved on 2026-11-03 and write a manifest.

Before each deletion, the tree's fidelity ``comparison.json`` files (small) are copied next to
this script so the recorded 77/77 results keep their source.
"""

import json
import os
import shutil
import sys
from pathlib import Path

TMP = Path("/data/ycfeng/tmp")
TARGETS = [
    ("d31_fidelity_da", "superseded fidelity run against e275c83"),
    ("d31_fidelity_dbc", "superseded fidelity run (replaced by dbc2)"),
    ("d31_fidelity_dbc2", "superseded fidelity run against e275c83"),
    ("d31_fidelity_dde", "superseded fidelity run against e275c83"),
    ("d31_fidelity_dfi", "superseded fidelity run (e275c83 baseline outputs)"),
    ("d31_fidelity_dmf", "superseded fidelity run"),
    ("d31_fidelity_wf", "superseded fidelity run"),
    ("d31_fidelity_kvz", "superseded fidelity run"),
    ("d31_fidelity_wave", "superseded fidelity run"),
    ("d31_head_snapshot", "old HEAD export for an earlier unit baseline"),
    ("d31_head_src", "old HEAD export for an earlier unit baseline"),
    ("d31_head_src.tar", "archive of d31_head_src"),
    ("d31_head_tree", "old HEAD export"),
    ("d31_ge07", "failed G/E attempt (both exit 1), replaced by ge08"),
    ("d31_13_option4/head_src", "option-4 HEAD export; unit log and price dump kept"),
    ("d31_13_option4/head_src.tar", "archive of the option-4 HEAD export"),
    ("d31_13_option4/fid/base_src", "option-4 fidelity baseline source copy"),
    ("d31_13_option4/fid/cand_src", "option-4 fidelity candidate source copy"),
    ("d31_13_option4/fid/out", "option-4 fidelity outputs; comparison.json kept in evidence"),
]


def allocated_bytes(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_blocks * 512
    total = 0
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            total += (Path(root) / name).lstat().st_blocks * 512
    return total


def main() -> None:
    here = Path(__file__).resolve().parent
    manifest = []
    for relative, reason in TARGETS:
        path = TMP / relative
        if not path.exists():
            manifest.append({"path": str(path), "reason": reason, "status": "absent"})
            continue
        kept = []
        if path.is_dir():
            for comparison in sorted(path.rglob("comparison.json")):
                if comparison.stat().st_size < 1_000_000:
                    target = here / (relative.replace("/", "__") + "__"
                                     + str(comparison.relative_to(path)).replace("/", "__"))
                    shutil.copy2(comparison, target)
                    kept.append(str(target.name))
        size = allocated_bytes(path)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        manifest.append({"path": str(path), "reason": reason, "status": "deleted",
                         "allocated_bytes": size, "kept_comparisons": kept})
        print(f"deleted {path} ({size / 2**30:.3f} GiB), kept {kept}", flush=True)
    (here / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    total = sum(item.get("allocated_bytes", 0) for item in manifest)
    print(f"total {total / 2**30:.3f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()

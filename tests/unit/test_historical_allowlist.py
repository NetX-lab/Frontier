"""Tests for the closed Route 2 historical profiling inventory allowlist."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from frontier.provenance import (
    ALLOWLIST_SCHEMA_VERSION,
    BASELINE_COUNT_KEYS,
    HISTORICAL_ALLOWLIST_FILENAME,
    HistoricalAllowlist,
    HistoricalAllowlistError,
    HistoricalAmendment,
    build_historical_allowlist,
    classify_historical_file,
    file_sha256,
    load_historical_allowlist,
    verify_historical_file,
    verify_historical_inventory,
    write_historical_allowlist,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
VLLM_DATA_ROOT = REPO_ROOT / "data" / "profiling" / "vllm"
ALLOWLIST_PATH = VLLM_DATA_ROOT / HISTORICAL_ALLOWLIST_FILENAME

BLOCKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "torch",
    "packaging",
    "fasteners",
    "frontier.config",
    "frontier.profiling",
)

_SUBPROCESS_PROBE = """
import importlib, pathlib, sys, tempfile

blocked = tuple(sys.argv[1].split(","))
for name in list(sys.modules):
    if any(name == b or name.startswith(b + ".") for b in blocked):
        del sys.modules[name]
for b in blocked:
    sys.modules[b] = None

class Block:
    def find_spec(self, name, path=None, target=None):
        if any(name == b or name.startswith(b + ".") for b in blocked):
            raise ModuleNotFoundError(f"Blocked non-stdlib import: {name!r}")

sys.meta_path.insert(0, Block())

importlib.import_module("frontier.provenance.allowlist")
prov = importlib.import_module("frontier.provenance")

vllm_root = pathlib.Path(sys.argv[2])
allowlist = prov.load_historical_allowlist(vllm_root / prov.HISTORICAL_ALLOWLIST_FILENAME)
csv_rel = next(p for p, entry in allowlist.files.items() if entry.kind == "csv")
json_rel = next(p for p, entry in allowlist.files.items() if entry.kind == "json_table")
sidecar_rel = next(p for p, entry in allowlist.files.items() if entry.kind == "provenance_sidecar")
for rel in (csv_rel, json_rel, sidecar_rel):
    prov.verify_historical_file(rel, vllm_root / rel, allowlist)

with tempfile.TemporaryDirectory() as tmp:
    tmp_root = pathlib.Path(tmp)
    (tmp_root / "v0.10.2/compute/h200/m").mkdir(parents=True)
    (tmp_root / "v0.10.2/compute/h200/m/attention.csv").write_text("x\\n", encoding="utf-8")
    (tmp_root / "v0.10.2/compute/h200/config.yaml").write_text("k: 1\\n", encoding="utf-8")
    synth = prov.build_historical_allowlist(tmp_root)
    prov.write_historical_allowlist(tmp_root / prov.HISTORICAL_ALLOWLIST_FILENAME, synth)
    prov.verify_historical_inventory(tmp_root)
"""


def _create_synthetic_inventory(root: Path) -> HistoricalAllowlist:
    files_content = {
        "v0.10.2/compute/h200/demo/attention.csv": "tokens,time_ms\n16,0.12\n",
        "v0.10.2/cpu_overhead/h200_dgx/demo/cpu_overheads.csv": "step,time_ms\n1,0.03\n",
        "v0.10.2/cpu_overhead/h200_dgx/demo/cpu_overheads_provenance.json": '{"table": "cpu_overheads.csv"}\n',
        "step-5-preview/network/h200_dgx/stepfun-ai/Step-5-Preview/nixl_read_cost.json": '{"schema": "nixl_read_cost.v2", "entries": []}\n',
        "v0.10.2/compute/h800/attention_config.yaml": "tp_sizes: [1, 2]\n",
    }
    for relpath, content in files_content.items():
        target = root / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    allowlist = build_historical_allowlist(root)
    write_historical_allowlist(root / HISTORICAL_ALLOWLIST_FILENAME, allowlist)
    return load_historical_allowlist(root / HISTORICAL_ALLOWLIST_FILENAME)


def test_allowlist_module_imports_and_runs_pure_stdlib_in_subprocess() -> None:
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _SUBPROCESS_PROBE,
            ",".join(BLOCKED_PACKAGES),
            str(VLLM_DATA_ROOT),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_committed_historical_allowlist_matches_repo_inventory_and_baseline_counts() -> None:
    allowlist = load_historical_allowlist(ALLOWLIST_PATH)

    assert allowlist.schema_version == ALLOWLIST_SCHEMA_VERSION
    assert allowlist.excluded_self == HISTORICAL_ALLOWLIST_FILENAME
    assert HISTORICAL_ALLOWLIST_FILENAME not in allowlist.files
    assert HISTORICAL_ALLOWLIST_FILENAME not in allowlist.yaml_configs
    assert HISTORICAL_ALLOWLIST_FILENAME not in allowlist.amendments_by_path

    # Check committed baseline_counts self-consistency without hardcoding counts.
    assert tuple(allowlist.baseline_counts) == BASELINE_COUNT_KEYS
    expected_csv = sum(1 for e in allowlist.files.values() if e.kind == "csv")
    expected_json_table = sum(
        1 for e in allowlist.files.values() if e.kind == "json_table"
    )
    expected_sidecar = sum(
        1 for e in allowlist.files.values() if e.kind == "provenance_sidecar"
    )
    assert allowlist.baseline_counts["csv"] == expected_csv
    assert allowlist.baseline_counts["json_table"] == expected_json_table
    assert allowlist.baseline_counts["provenance_sidecar"] == expected_sidecar
    assert allowlist.baseline_counts["digested_files"] == len(allowlist.files)
    assert allowlist.baseline_counts["yaml_configs"] == len(allowlist.yaml_configs)
    assert allowlist.baseline_counts["tracked_files"] == (
        len(allowlist.files) + len(allowlist.yaml_configs)
    )
    assert all(
        classify_historical_file(rel) == entry.kind
        for rel, entry in allowlist.files.items()
    )
    assert all(
        classify_historical_file(rel) == "yaml_config"
        for rel in allowlist.yaml_configs
    )

    # Compare committed manifest against git-tracked files under data/profiling/vllm/.
    git_ls = subprocess.run(
        ["git", "ls-files", "data/profiling/vllm"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_relpaths = {
        Path(line).relative_to("data/profiling/vllm").as_posix()
        for line in git_ls.stdout.splitlines()
        if line.strip()
    } - {HISTORICAL_ALLOWLIST_FILENAME}
    manifest_relpaths = (
        set(allowlist.files)
        | set(allowlist.yaml_configs)
        | set(allowlist.amendments_by_path)
    )
    assert manifest_relpaths == tracked_relpaths

    # Verify SHA-256 and byte-size on 100% of disk files and zero unlisted extras.
    verified = verify_historical_inventory(VLLM_DATA_ROOT, allowlist)
    assert verified == allowlist

    # Verify representative digested files individually and reject self/yaml lookup.
    for kind in ("csv", "json_table", "provenance_sidecar"):
        rel = next(p for p, entry in allowlist.files.items() if entry.kind == kind)
        matched = verify_historical_file(rel, VLLM_DATA_ROOT / rel, allowlist)
        assert matched == allowlist.files[rel]

    with pytest.raises(HistoricalAllowlistError, match="self-manifest"):
        verify_historical_file(HISTORICAL_ALLOWLIST_FILENAME, ALLOWLIST_PATH, allowlist)

    yaml_rel = allowlist.yaml_configs[0]
    with pytest.raises(HistoricalAllowlistError, match="yaml_config"):
        verify_historical_file(yaml_rel, VLLM_DATA_ROOT / yaml_rel, allowlist)


def test_tampered_bytes_same_size_and_different_size_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "vllm"
    allowlist = _create_synthetic_inventory(root)
    rel = "v0.10.2/compute/h200/demo/attention.csv"
    target = root / rel
    original_bytes = target.read_bytes()

    # Same byte length, altered content -> SHA-256 mismatch.
    same_len = original_bytes.replace(b"0.12", b"0.99")
    assert len(same_len) == len(original_bytes)
    target.write_bytes(same_len)
    with pytest.raises(HistoricalAllowlistError, match="SHA-256 mismatch"):
        verify_historical_file(rel, target, allowlist)
    with pytest.raises(HistoricalAllowlistError, match="SHA-256 mismatch"):
        verify_historical_inventory(root, allowlist)

    # Altered byte length -> size mismatch.
    target.write_bytes(original_bytes + b"32,0.45\n")
    with pytest.raises(HistoricalAllowlistError, match="Byte-size mismatch"):
        verify_historical_file(rel, target, allowlist)
    with pytest.raises(HistoricalAllowlistError, match="Byte-size mismatch"):
        verify_historical_inventory(root, allowlist)


def test_relocated_and_missing_files_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "vllm"
    allowlist = _create_synthetic_inventory(root)

    src_rel = "v0.10.2/compute/h200/demo/attention.csv"
    moved_rel = "v0.28.0/compute/h200/demo/attention.csv"
    src_path = root / src_rel
    moved_path = root / moved_rel
    moved_path.parent.mkdir(parents=True, exist_ok=True)
    moved_path.write_bytes(src_path.read_bytes())
    src_path.unlink()

    with pytest.raises(HistoricalAllowlistError, match="Unlisted or relocated"):
        verify_historical_file(moved_rel, moved_path, allowlist)
    with pytest.raises(HistoricalAllowlistError, match="Missing historical asset"):
        verify_historical_file(src_rel, src_path, allowlist)
    with pytest.raises(HistoricalAllowlistError, match="Missing historical inventory"):
        verify_historical_inventory(root, allowlist)

    # Restoring original file while leaving moved file still fails on unlisted extra.
    src_path.write_bytes(moved_path.read_bytes())
    with pytest.raises(HistoricalAllowlistError, match="Unlisted historical inventory"):
        verify_historical_inventory(root, allowlist)

    # Deleting a yaml_config fails inventory verification.
    moved_path.unlink()
    yaml_path = root / allowlist.yaml_configs[0]
    yaml_path.unlink()
    with pytest.raises(HistoricalAllowlistError, match="Missing historical inventory"):
        verify_historical_inventory(root, allowlist)


def test_unlisted_csv_or_json_drop_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "vllm"
    allowlist = _create_synthetic_inventory(root)

    # Simulate an un-amended pre-03b Step-5 H200 CSV drop.
    drop_rel = "step-5-preview/compute/h200/stepfun-ai/Step-5-Preview/attention.csv"
    drop_path = root / drop_rel
    drop_path.parent.mkdir(parents=True, exist_ok=True)
    drop_path.write_text("tokens,time_ms\n128,1.25\n", encoding="utf-8")

    with pytest.raises(HistoricalAllowlistError, match="Unlisted or relocated"):
        verify_historical_file(drop_rel, drop_path, allowlist)
    with pytest.raises(HistoricalAllowlistError, match="Unlisted historical inventory"):
        verify_historical_inventory(root, allowlist)

    # Also reject an unlisted JSON table or unclassified extra file.
    drop_path.unlink()
    extra_json = root / "step-5-preview/network/h200_dgx/extra.json"
    extra_json.write_text("{}\n", encoding="utf-8")
    with pytest.raises(HistoricalAllowlistError, match="Unlisted historical inventory"):
        verify_historical_inventory(root, allowlist)
    extra_json.unlink()

    extra_txt = root / "v0.10.2/unclassified_notes.txt"
    extra_txt.write_text("stray\n", encoding="utf-8")
    with pytest.raises(HistoricalAllowlistError, match="Unlisted historical inventory"):
        verify_historical_inventory(root, allowlist)


def test_ignore_relpath_allows_route1_generations_while_catching_extra_route2(
    tmp_path: Path,
) -> None:
    root = tmp_path / "vllm"
    allowlist = _create_synthetic_inventory(root)

    gen_dir = root / "v0.10.2/compute/h200/demo/generations/linear_op/gen-001"
    gen_dir.mkdir(parents=True, exist_ok=True)
    (gen_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    (gen_dir / "linear_op.csv").write_text("tokens,time_ms\n1,0.1\n", encoding="utf-8")
    pointer = root / "v0.10.2/compute/h200/demo/current.linear_op"
    pointer.write_text("{}\n", encoding="utf-8")

    def _is_route1_path(relpath: str) -> bool:
        parts = relpath.split("/")
        return "generations" in parts or parts[-1].startswith("current.")

    with pytest.raises(HistoricalAllowlistError, match="Unlisted historical inventory"):
        verify_historical_inventory(root, allowlist)

    verified = verify_historical_inventory(root, allowlist, ignore_relpath=_is_route1_path)
    assert verified == allowlist

    # Dropping an unlisted flat Route 2 CSV still fails even with Route 1 ignore_relpath.
    (root / "v0.10.2/compute/h200/demo/unlisted.csv").write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(HistoricalAllowlistError, match="Unlisted historical inventory"):
        verify_historical_inventory(root, allowlist, ignore_relpath=_is_route1_path)


def test_malformed_allowlist_self_entry_duplicates_and_bad_amendments_fail_closed(
    tmp_path: Path,
) -> None:
    root = tmp_path / "vllm"
    allowlist = _create_synthetic_inventory(root)
    base_payload = allowlist.to_dict()
    valid_sha = next(iter(allowlist.files.values())).sha256

    # 1. Self-entry in files, yaml_configs, or amendments fails closed.
    bad_self_file = json.loads(json.dumps(base_payload))
    bad_self_file["files"][HISTORICAL_ALLOWLIST_FILENAME] = {
        "kind": "json_table",
        "sha256": valid_sha,
        "size_bytes": 10,
    }
    with pytest.raises(HistoricalAllowlistError, match="self-manifest"):
        HistoricalAllowlist.from_dict(bad_self_file)

    bad_self_amend = json.loads(json.dumps(base_payload))
    bad_self_amend["amendments"] = [
        {
            "amendment_id": "amd-self",
            "relative_path": HISTORICAL_ALLOWLIST_FILENAME,
            "sha256": valid_sha,
            "size_bytes": 10,
            "ticket": "03b",
            "reason": "bad self entry",
            "approved_by": "reviewer",
        }
    ]
    with pytest.raises(HistoricalAllowlistError, match="self-manifest"):
        HistoricalAllowlist.from_dict(bad_self_amend)

    # 2. Duplicate paths across files / yaml_configs / amendments fail closed.
    sample_rel = next(iter(allowlist.files))
    dup_amend = json.loads(json.dumps(base_payload))
    dup_amend["amendments"] = [
        {
            "amendment_id": "amd-dup-file",
            "relative_path": sample_rel,
            "sha256": valid_sha,
            "size_bytes": 10,
            "ticket": "03b",
            "reason": "duplicate path",
            "approved_by": "reviewer",
        }
    ]
    with pytest.raises(HistoricalAllowlistError, match="Duplicate paths across files and amendments"):
        HistoricalAllowlist.from_dict(dup_amend)

    dup_yaml_json = json.loads(json.dumps(base_payload))
    dup_yaml_json["yaml_configs"].append(dup_yaml_json["yaml_configs"][0])
    with pytest.raises(HistoricalAllowlistError, match="Duplicate path in yaml_configs"):
        HistoricalAllowlist.from_dict(dup_yaml_json)

    # Duplicate raw JSON keys in files fails closed on load.
    dup_key_path = tmp_path / "dup_keys.json"
    dup_key_path.write_text(
        '{"schema_version":1,"excluded_self":"historical_allowlist.json",'
        '"baseline_counts":{"csv":1,"json_table":0,"provenance_sidecar":0,'
        '"digested_files":1,"yaml_configs":0,"tracked_files":1},'
        '"yaml_configs":[],"amendments":[],'
        f'"files":{{"a.csv":{{"kind":"csv","sha256":"{valid_sha}","size_bytes":1}},'
        f'"a.csv":{{"kind":"csv","sha256":"{valid_sha}","size_bytes":1}}}}}}',
        encoding="utf-8",
    )
    with pytest.raises(HistoricalAllowlistError, match="Duplicate JSON key"):
        load_historical_allowlist(dup_key_path)

    # 3. Mismatched baseline_counts fails closed.
    bad_counts = json.loads(json.dumps(base_payload))
    bad_counts["baseline_counts"]["csv"] += 1
    with pytest.raises(HistoricalAllowlistError, match="disagrees"):
        HistoricalAllowlist.from_dict(bad_counts)

    # 4. Malformed / unaudited amendments fail closed.
    for bad_field, bad_value in (
        ("amendment_id", "   "),
        ("ticket", ""),
        ("reason", "  "),
        ("approved_by", None),
        ("sha256", "not-a-sha"),
        ("size_bytes", -1),
        ("size_bytes", True),
    ):
        malformed = json.loads(json.dumps(base_payload))
        entry = {
            "amendment_id": "amd-001",
            "relative_path": "step-5-preview/compute/h200/stepfun-ai/Step-5-Preview/linear_op.csv",
            "sha256": valid_sha,
            "size_bytes": 16,
            "ticket": "03b",
            "reason": "Step-5 H200 linear_op addition",
            "approved_by": "boss-yc",
        }
        entry[bad_field] = bad_value
        malformed["amendments"] = [entry]
        with pytest.raises(HistoricalAllowlistError):
            HistoricalAllowlist.from_dict(malformed)

    # 5. Symlinked allowlist file or symlinked data file fails closed, as does NaN JSON.
    symlink_manifest = tmp_path / "symlink_allowlist.json"
    symlink_manifest.symlink_to(root / HISTORICAL_ALLOWLIST_FILENAME)
    with pytest.raises(HistoricalAllowlistError, match="Symlink forbidden"):
        load_historical_allowlist(symlink_manifest)

    nan_manifest = tmp_path / "nan_allowlist.json"
    nan_manifest.write_text('{"schema_version": NaN}', encoding="utf-8")
    with pytest.raises(HistoricalAllowlistError, match="Non-finite JSON"):
        load_historical_allowlist(nan_manifest)

    outside_csv = tmp_path / "outside.csv"
    outside_csv.write_text("tokens,time_ms\n16,0.12\n", encoding="utf-8")
    target_rel = "v0.10.2/compute/h200/demo/attention.csv"
    target_file = root / target_rel
    target_file.unlink()
    target_file.symlink_to(outside_csv)
    with pytest.raises(HistoricalAllowlistError, match="Symlink"):
        verify_historical_file(target_rel, target_file, allowlist)
    with pytest.raises(HistoricalAllowlistError, match="Symlink"):
        verify_historical_inventory(root, allowlist)


def test_audited_amendment_admits_exact_file_and_rejects_tampered_bytes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "vllm"
    base_allowlist = _create_synthetic_inventory(root)

    added_rel = "step-5-preview/compute/h200/stepfun-ai/Step-5-Preview/linear_op.csv"
    added_path = root / added_rel
    added_path.parent.mkdir(parents=True, exist_ok=True)
    added_bytes = b"num_tokens,time_ms\n16,0.25\n"
    added_path.write_bytes(added_bytes)

    amendment = HistoricalAmendment(
        amendment_id="amd-2026-12-02-step5-h200-linear",
        relative_path=added_rel,
        sha256=file_sha256(added_path),
        size_bytes=len(added_bytes),
        ticket="03b-step5-data-sync",
        reason="Add verified pre-v2 Step-5 H200 linear_op table",
        approved_by="boss-yc",
        kind="csv",
    )
    amended = HistoricalAllowlist(
        schema_version=base_allowlist.schema_version,
        excluded_self=base_allowlist.excluded_self,
        baseline_counts=base_allowlist.baseline_counts,
        yaml_configs=base_allowlist.yaml_configs,
        amendments=(amendment,),
        files=base_allowlist.files,
    )
    manifest_file = root / HISTORICAL_ALLOWLIST_FILENAME
    write_historical_allowlist(manifest_file, amended)
    reloaded = load_historical_allowlist(manifest_file)

    assert reloaded.baseline_counts == base_allowlist.baseline_counts
    matched = verify_historical_file(added_rel, added_path, reloaded)
    assert matched == amendment
    assert verify_historical_inventory(root, reloaded) == reloaded

    # Same-size tampering rejects the amended file.
    added_path.write_bytes(added_bytes.replace(b"0.25", b"0.99"))
    with pytest.raises(HistoricalAllowlistError, match="SHA-256 mismatch"):
        verify_historical_file(added_rel, added_path, reloaded)
    with pytest.raises(HistoricalAllowlistError, match="SHA-256 mismatch"):
        verify_historical_inventory(root, reloaded)

    # Size change rejects the amended file.
    added_path.write_bytes(added_bytes + b"32,0.50\n")
    with pytest.raises(HistoricalAllowlistError, match="Byte-size mismatch"):
        verify_historical_file(added_rel, added_path, reloaded)
    with pytest.raises(HistoricalAllowlistError, match="Byte-size mismatch"):
        verify_historical_inventory(root, reloaded)


def test_allowlist_reuses_only_identical_validated_text(tmp_path: Path) -> None:
    root = tmp_path / "vllm"
    _create_synthetic_inventory(root)
    path = root / HISTORICAL_ALLOWLIST_FILENAME
    first = load_historical_allowlist(path)
    assert load_historical_allowlist(path) is first

    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(HistoricalAllowlistError, match="Symlink forbidden"):
        load_historical_allowlist(link)

    # File size and timestamps alone cannot establish that the manifest is unchanged.
    relative = "v0.10.2/compute/h200/demo/attention.csv"
    digest = first.files[relative].sha256
    stat = path.stat()
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(digest, "0" * len(digest)), encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    updated = load_historical_allowlist(path)
    with pytest.raises(HistoricalAllowlistError, match="SHA-256 mismatch"):
        verify_historical_file(relative, root / relative, updated)

    path.write_text("{", encoding="utf-8")
    with pytest.raises(HistoricalAllowlistError, match="Malformed JSON"):
        load_historical_allowlist(path)

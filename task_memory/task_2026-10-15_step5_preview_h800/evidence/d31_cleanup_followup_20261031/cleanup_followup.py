"""Remove one fixed batch of archived, completed D31 fidelity ledger duplicates."""
import concurrent.futures
import datetime
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
TASK = EVIDENCE.parent.parent
PRIOR = EVIDENCE.parent / "d31_storage_cleanup_20261031"
PREVIOUS_CURRENT = EVIDENCE.parent / "d31_storage_cleanup_current_20261031"
PREVIOUS_FOLLOWUP = EVIDENCE.parent / "d31_storage_cleanup_followup_20261031"
ROOT = Path("/data/ycfeng/tmp/d31_fidelity_dfi")
ARCHIVE = "/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz"
ARCHIVE_SHA256 = "6721878d6761905deefec9a761623270f4ab47cf21d60da0374e7e60bea769c9"
THRESHOLD = 10 * 1024 * 1024
LEDGERS = {"frontier_ep_wave_lane_ledger.jsonl", "frontier_transfer_ledger.jsonl"}
META_KEYS = ["path", "bytes", "allocated_bytes", "device", "inode", "links", "mode", "mtime_ns", "ctime_ns"]

spec = importlib.util.spec_from_file_location("prior_cleanup_readers", PREVIOUS_CURRENT / "cleanup_current.py")
readers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readers)
readers.ROOTS = [str(ROOT)]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load(path):
    return json.loads(path.read_text())


def write(name, value):
    with (EVIDENCE / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def safe_path(path):
    relative = path.relative_to(ROOT)
    assert relative.parts[0] in {"baseline", "candidate"}
    assert relative.parts[1] == "cases" and "metrics" in relative.parts
    assert path.name in LEDGERS
    assert all(not parent.is_symlink() for parent in [path, *path.parents])
    value = path.lstat()
    assert stat.S_ISREG(value.st_mode) and value.st_nlink == 1
    assert THRESHOLD <= value.st_size < 50 * 1024 * 1024


def disk():
    value = os.statvfs("/data/ycfeng/tmp")
    return {"timestamp_utc": now(), "available_bytes": value.f_bavail * value.f_frsize}


def prepare():
    prior_receipts = [
        (PRIOR / "obsolete_deleted_files.jsonl", 96),
        (PRIOR / "archived_deleted_files.jsonl", 192),
        (PREVIOUS_FOLLOWUP / "deleted_files.jsonl", 96),
        (PREVIOUS_CURRENT / "deleted_files.jsonl", 12),
    ]
    deleted, prior_summary = set(), []
    for receipt, count in prior_receipts:
        rows = [json.loads(line) for line in receipt.read_text().splitlines()]
        assert len(rows) == count
        paths = [row.get("path", row.get("file")) for row in rows]
        assert all(paths) and not (set(paths) & deleted)
        assert all(not os.path.lexists(path) for path in paths)
        deleted.update(paths)
        prior_summary.append({"receipt": str(receipt), "sha256": readers.sha256(receipt),
                              "recorded_count": count, "currently_absent": count})
    assert len(deleted) == 396
    indexed = load(PRIOR / "large_files.json")
    selected = [row for row in indexed if row["root"] == ROOT.name
                and row["bytes"] >= THRESHOLD and Path(row["path"]).name in LEDGERS
                and row["path"] not in deleted and Path(row["path"]).exists()]
    assert len(selected) == 12
    members = {(row["bytes"], row["sha256"]): row
               for row in load(PRIOR / "preferred_archive_members.json")
               if row["archive"] == ARCHIVE and row["archive_sha256"] == ARCHIVE_SHA256}
    def inspect(row):
        path = Path(row["path"])
        safe_path(path)
        before = readers.metadata(path)
        assert all(before[key] == row[key] for key in ["bytes", "allocated_bytes", "device", "inode", "links", "mtime_ns", "ctime_ns"])
        digest = readers.sha256(path)
        assert readers.metadata(path) == before
        member = members.get((before["bytes"], digest))
        assert member, str(path)
        return {**before, "sha256": digest, "restoration": member}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        candidates = list(pool.map(inspect, selected))
    previous = load(PREVIOUS_CURRENT / "restoration_index.json")
    protected = [readers.metadata(Path(row["path"])) for row in previous["protected_paths"]]
    for row in candidates:
        assert row["path"] not in deleted
        assert not any(row["path"] == item["path"] or row["path"].startswith(item["path"] + "/") for item in protected)
    selected_paths = {row["path"] for row in candidates}
    retained = [readers.metadata(Path(row["path"])) for row in indexed
                if row["root"] == ROOT.name and row["path"] not in deleted
                and row["path"] not in selected_paths and Path(row["path"]).exists()]
    full_verification = load(PREVIOUS_FOLLOWUP / "archive_verification_receipt.json")
    assert full_verification["archive_sha256"] == ARCHIVE_SHA256
    write("selection.json", {"timestamp_utc": now(), "root": str(ROOT), "minimum_bytes": THRESHOLD,
          "candidates": candidates, "prior_cleanup_confirmation": prior_summary,
          "prior_deleted_paths_excluded": len(deleted), "protected": protected, "retained_indexed_files": retained,
          "launchers": [readers.launcher(pid) for pid in [1352257, 1468449]], "disk_before": disk(),
          "reused_member_index": str(PRIOR / "preferred_archive_members.json"),
          "reused_member_index_sha256": readers.sha256(PRIOR / "preferred_archive_members.json"),
          "reused_full_verification": str(PREVIOUS_FOLLOWUP / "archive_verification_receipt.json"),
          "reused_full_verification_sha256": readers.sha256(PREVIOUS_FOLLOWUP / "archive_verification_receipt.json"),
          "full_verification": full_verification, "restoration_index_written_before_rm": True})
    print(json.dumps({"candidates": len(candidates), "logical_bytes": sum(r["bytes"] for r in candidates),
                      "allocated_bytes": sum(r["allocated_bytes"] for r in candidates),
                      "protected": len(protected), "retained_indexed_files": len(retained), "prior_absent": len(deleted)}))


def archive():
    remote_code = ("import hashlib,json,os; p=" + repr(ARCHIVE) + "; "
                   "h=hashlib.sha256(); f=open(p,'rb'); "
                   "[h.update(b) for b in iter(lambda:f.read(4194304),b'')]; "
                   "print(json.dumps(dict(archive=p,compressed_bytes=os.stat(p).st_size,archive_sha256=h.hexdigest())))")
    import shlex
    remote = "ulimit -Sv 31457280; timeout 60s python3 -B -c " + shlex.quote(remote_code)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "shai-ycfeng", remote]
    result = subprocess.run(command, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, "Read-only archive checksum failed; no deletion permitted."
    value = json.loads(result.stdout)
    assert value["archive_sha256"] == ARCHIVE_SHA256 and value["compressed_bytes"] == 63899798
    write("archive_check.json", {**value, "timestamp_utc": now(), "command": command,
          "returncode": result.returncode, "stderr_empty": not result.stderr.strip(),
          "verification": "Fresh compressed hash reuses the prior complete 1065-member size/SHA256 verification."})
    print(json.dumps(value))


def remove():
    selected = load(EVIDENCE / "selection.json")
    snapshot = load(EVIDENCE / "process_snapshot.json")
    archive_check = load(EVIDENCE / "archive_check.json")
    assert archive_check["archive_sha256"] == ARCHIVE_SHA256
    assert snapshot["inspector_uid"] == 0 and not snapshot["references"] and not snapshot["denied"]
    age = datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(snapshot["timestamp_utc"])
    assert 0 <= age.total_seconds() <= 60
    assert snapshot["launchers"] == selected["launchers"]
    for row in selected["candidates"]:
        safe_path(Path(row["path"]))
        assert readers.metadata(Path(row["path"])) == {key: row[key] for key in META_KEYS}
    before = disk()
    removed = []
    with (EVIDENCE / "deleted_files.jsonl").open("x") as journal:
        for row in selected["candidates"]:
            path = Path(row["path"])
            safe_path(path)
            assert readers.metadata(path) == {key: row[key] for key in META_KEYS}
            subprocess.run(["/bin/rm", "--", str(path)], check=True, timeout=5)
            assert not os.path.lexists(path)
            journal.write(json.dumps({**row, "deleted_at_utc": now()}, sort_keys=True) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            removed.append(row)
    after = disk()
    for row in selected["protected"]:
        actual = readers.metadata(Path(row["path"]))
        assert all(actual[key] == row[key] for key in ["device", "inode", "mode"])
    for row in selected["retained_indexed_files"]:
        assert readers.metadata(Path(row["path"])) == row
    launchers = [readers.launcher(pid) for pid in [1352257, 1468449]]
    assert launchers == selected["launchers"]
    logs = [row for row in selected["retained_indexed_files"] if Path(row["path"]).name == "run.log"]
    write("deletion_receipt.json", {"status": "PASS", "timestamp_utc": now(),
          "files_removed": len(removed), "logical_bytes": sum(r["bytes"] for r in removed),
          "allocated_bytes": sum(r["allocated_bytes"] for r in removed),
          "all_removed_paths_absent": True, "directories_removed": 0,
          "prior_deleted_paths_excluded": selected["prior_deleted_paths_excluded"],
          "protected_paths_present_same_identity": len(selected["protected"]),
          "retained_indexed_files_unchanged": len(selected["retained_indexed_files"]),
          "retained_large_logs_unchanged": len(logs), "retained_large_log_bytes": sum(r["bytes"] for r in logs),
          "launchers_before_and_after": launchers, "process_snapshot_age_seconds": age.total_seconds(),
          "disk_before_delete": before, "disk_after_delete": after,
          "restoration_index_sha256": readers.sha256(EVIDENCE / "selection.json"),
          "archive_check_sha256": readers.sha256(EVIDENCE / "archive_check.json"),
          "command_template": ["/bin/rm", "--", "<exact selected file>"],
          "cloud_uploads": 0, "platform_operations": 0, "git_operations": 0})
    print(json.dumps(load(EVIDENCE / "deletion_receipt.json")))


if __name__ == "__main__":
    if sys.argv[1] == "prepare": prepare()
    elif sys.argv[1] == "archive": archive()
    elif sys.argv[1] == "processes": readers.inspect_processes()
    elif sys.argv[1] == "delete": remove()
    else: raise ValueError(sys.argv[1])

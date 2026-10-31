"""Inspect and remove only exact archived historical fidelity duplicates."""
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
TASK = EVIDENCE.parent.parent
PRIOR = EVIDENCE.parent / "d31_storage_cleanup_20261031"
FOLLOWUP = EVIDENCE.parent / "d31_storage_cleanup_followup_20261031"
ROOT_NAMES = {"d31_fidelity_dfi", "d31_fidelity_kvz", "d31_fidelity_wave"}
ROOTS = [str(Path("/data/ycfeng/tmp") / name) for name in sorted(ROOT_NAMES)]
ARCHIVE = "/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz"
ARCHIVE_SHA256 = "6721878d6761905deefec9a761623270f4ab47cf21d60da0374e7e60bea769c9"
THRESHOLD = 50 * 1024 * 1024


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


def metadata(path):
    value = path.lstat()
    return {"path": str(path), "bytes": value.st_size,
            "allocated_bytes": value.st_blocks * 512, "device": value.st_dev,
            "inode": value.st_ino, "links": value.st_nlink, "mode": value.st_mode,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def safe_path(path):
    relative = path.relative_to("/data/ycfeng/tmp")
    assert relative.parts[0] in ROOT_NAMES
    assert path.name == "frontier_stage_batch_ledger.jsonl"
    assert "/cases/" in str(path) and "/metrics/" in str(path)
    for parent in [path, *path.parents]:
        assert not parent.is_symlink(), str(parent)
    value = path.lstat()
    assert stat.S_ISREG(value.st_mode) and value.st_nlink == 1
    assert value.st_size > THRESHOLD


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def launcher(pid):
    path = Path("/proc") / str(pid)
    fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "start_ticks": int(fields[19])}


def prepare():
    indexed = load(PRIOR / "large_files.json")
    members = load(PRIOR / "preferred_archive_members.json")
    previous_deleted = set()
    for path in [PRIOR / "obsolete_deleted_files.jsonl", PRIOR / "archived_deleted_files.jsonl",
                 FOLLOWUP / "deleted_files.jsonl"]:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            previous_deleted.add(row.get("path", row.get("file", "")))
    archive_members = {}
    for row in members:
        if row["archive"] == ARCHIVE and row["bytes"] > THRESHOLD:
            archive_members.setdefault((row["bytes"], row["sha256"]), row)
    selected = [row for row in indexed if row["root"] in ROOT_NAMES and row["bytes"] > THRESHOLD
                and Path(row["path"]).exists()]
    assert len(selected) <= 12
    def inspect(row):
        path = Path(row["path"])
        safe_path(path)
        assert str(path) not in previous_deleted
        before = metadata(path)
        assert all(before[key] == row[key] for key in ["bytes", "device", "inode", "links", "mtime_ns", "ctime_ns"])
        digest = sha256(path)
        assert metadata(path) == before
        member = archive_members.get((before["bytes"], digest))
        return {**before, "sha256": digest, "restoration": member,
                "decision": "archived_exact_duplicate" if member else "retain_no_matching_archive_member"}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        candidates = list(executor.map(inspect, selected))
    protected_paths = {row["path"] for row in load(FOLLOWUP / "protected_files_before.json")}
    protected_paths.update(str(Path("/data/ycfeng/tmp") / name) for name in [
        "d31_direct_profiling_20261031_01", "d31_source_event_probe_20261031_01",
        "d31_source_event_probe_20261031_02", "d31_prefill_source_followup_20261031_01",
        "d31_h20064_source_followup_submit_20261031_01", "d31_l2_source_variance_20261031_01",
        "d31_l2_trainer_consumption_20261031_01"])
    protected = [metadata(Path(path)) for path in sorted(protected_paths) if Path(path).exists()]
    for row in candidates:
        assert not any(row["path"] == item["path"] or row["path"].startswith(item["path"] + "/")
                       for item in protected)
    rejected_large = [{"path": row["path"], "bytes": row["bytes"],
                       "decision": "retain_diagnostic_raw_or_stage_evidence"}
                      for row in indexed if row["bytes"] > THRESHOLD and row["root"] not in ROOT_NAMES
                      and row["path"] not in previous_deleted and Path(row["path"]).exists()]
    write("restoration_index.json", {"written_before_delete": True, "timestamp_utc": now(),
          "threshold_bytes": THRESHOLD, "candidate_roots": ROOTS, "candidates": candidates,
          "retained_other_indexed_large_files": rejected_large,
          "protected_paths": protected, "launchers": [launcher(pid) for pid in [1352257, 1468449]],
          "ssh_host": "shai-ycfeng", "ssh_archive": ARCHIVE, "archive_sha256": ARCHIVE_SHA256,
          "reused_member_index": str(PRIOR / "preferred_archive_members.json"),
          "reused_full_verification": str(FOLLOWUP / "archive_verification_receipt.json"),
          "prior_deleted_paths_excluded": len(previous_deleted),
          "available_bytes_before": os.statvfs("/data/ycfeng/tmp").f_bavail * os.statvfs("/data/ycfeng/tmp").f_frsize})
    print(json.dumps({"inspected": len(candidates), "archive_matches": sum(bool(row["restoration"]) for row in candidates),
                      "retained_other_large": len(rejected_large), "protected_paths": len(protected)}))


def inspect_processes():
    references, denied, count = [], [], 0
    def record(pid, kind, value):
        for root in ROOTS:
            if value == root or value.startswith(root + "/"):
                references.append({"pid": pid, "kind": kind, "path": value})
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        count += 1
        assert count <= 10000
        pid = int(entry.name)
        for name in ["cwd", "exe"]:
            try:
                record(pid, name, os.readlink(entry / name))
            except PermissionError:
                denied.append({"pid": pid, "field": name})
            except (FileNotFoundError, ProcessLookupError):
                pass
        try:
            with (entry / "cmdline").open("rb") as stream:
                command = stream.read(1024 * 1024)
            for argument in command.decode(errors="replace").split("\x00"):
                for match in re.finditer(r"/data/ycfeng/tmp/[A-Za-z0-9_./-]+", argument):
                    record(pid, "command_path", match.group(0))
        except PermissionError:
            denied.append({"pid": pid, "field": "cmdline"})
        except (FileNotFoundError, ProcessLookupError):
            pass
        try:
            for index, fd in enumerate((entry / "fd").iterdir()):
                assert index < 10000
                try:
                    record(pid, "open_file", os.readlink(fd))
                except PermissionError:
                    denied.append({"pid": pid, "field": "fd_link"})
                except (FileNotFoundError, ProcessLookupError):
                    pass
        except PermissionError:
            denied.append({"pid": pid, "field": "fd"})
        except (FileNotFoundError, ProcessLookupError):
            pass
        try:
            with (entry / "maps").open(errors="replace") as stream:
                for line in stream:
                    fields = line.split(maxsplit=5)
                    if len(fields) == 6:
                        record(pid, "mapped_file", fields[5].strip())
        except PermissionError:
            denied.append({"pid": pid, "field": "maps"})
        except (FileNotFoundError, ProcessLookupError):
            pass
    print(json.dumps({"timestamp_utc": now(), "inspector_uid": os.getuid(), "processes_seen": count,
                      "references": references, "denied": denied,
                      "launchers": [launcher(pid) for pid in [1352257, 1468449]],
                      "limits": "Local point-in-time paths only; no environments, credentials or platform controls."}, indent=2))


def delete():
    index = load(EVIDENCE / "restoration_index.json")
    snapshot = load(EVIDENCE / "process_snapshot.json")
    archive_check = load(EVIDENCE / "archive_check.json")
    assert archive_check["archive_sha256"] == ARCHIVE_SHA256 and archive_check["compressed_bytes"] == 63899798
    assert snapshot["inspector_uid"] == 0 and not snapshot["references"] and not snapshot["denied"]
    age = datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(snapshot["timestamp_utc"])
    assert age.total_seconds() <= 60
    assert snapshot["launchers"] == index["launchers"]
    selected = [row for row in index["candidates"] if row["restoration"]]
    assert selected
    for row in selected:
        path = Path(row["path"])
        safe_path(path)
        assert metadata(path) == {key: row[key] for key in metadata(path)}
    for expected in index["launchers"]:
        assert launcher(expected["pid"]) == expected
    receipt = {"timestamp_utc": now(), "deleted_files": [], "logical_bytes": 0, "allocated_bytes": 0}
    with (EVIDENCE / "deleted_files.jsonl").open("x") as journal:
        for row in selected:
            path = Path(row["path"])
            safe_path(path)
            assert metadata(path) == {key: row[key] for key in metadata(path)}
            subprocess.run(["/bin/rm", "--", str(path)], check=True, timeout=5)
            assert not path.exists()
            item = {**row, "deleted_at_utc": now()}
            journal.write(json.dumps(item, sort_keys=True) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            receipt["deleted_files"].append(str(path))
            receipt["logical_bytes"] += row["bytes"]
            receipt["allocated_bytes"] += row["allocated_bytes"]
    receipt["protected_paths_verified"] = 0
    for row in index["protected_paths"]:
        value = metadata(Path(row["path"]))
        assert value["device"] == row["device"] and value["inode"] == row["inode"]
        receipt["protected_paths_verified"] += 1
    receipt["launchers_after"] = [launcher(pid) for pid in [1352257, 1468449]]
    assert receipt["launchers_after"] == index["launchers"]
    value = os.statvfs("/data/ycfeng/tmp")
    receipt["available_bytes_after"] = value.f_bavail * value.f_frsize
    receipt["all_deleted_paths_absent"] = all(not Path(path).exists() for path in receipt["deleted_files"])
    write("deletion_receipt.json", receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key != "deleted_files"}, sort_keys=True))


if __name__ == "__main__":
    {"prepare": prepare, "processes": inspect_processes, "delete": delete}[sys.argv[1]]()

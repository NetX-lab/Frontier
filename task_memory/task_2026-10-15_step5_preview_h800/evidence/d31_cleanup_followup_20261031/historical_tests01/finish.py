"""Remove this cleanup's verified transfer copy and write the parent handoff."""
import json
import os
from pathlib import Path
import subprocess

from cleanup import ARCHIVE, OUT, TASK, disk, no_symlink, now, read, save, sha, snapshot, unchanged

receipt = read('deletion_receipt.json')
manifest = read('candidate_manifest.json')
assert receipt['status'] == 'PASS' and manifest['status'] == 'deleted_and_verified'
rows = manifest['candidates']
removed = [json.loads(line) for line in (OUT / 'deleted_files.jsonl').read_text().splitlines()]
assert len(removed) == len(rows) == 12
assert {row['path'] for row in removed} == {row['path'] for row in rows}
assert all(not os.path.lexists(row['path']) for row in rows)
assert not {row['path'] for row in rows}.intersection(read('prior_deletions.json')['excluded_paths'])

remote = json.loads(read('archive_verification.json')['stdout'])
local = read('archive_local.json')
assert remote['sha256'] == local['sha256'] == sha(ARCHIVE)
assert remote['bytes'] == local['bytes'] == ARCHIVE.stat().st_size
assert len(remote['members']) == 8
transfer = snapshot(ARCHIVE)
no_symlink(ARCHIVE)
assert transfer['links'] == 1
transfer.update(task_owner='This cleanup only; created by cleanup.py pack.',
    unused_evidence='Upload completed, remote compressed hash and all eight member hashes verified; no remaining local consumer.',
    archive_evidence=dict(host='shai-ycfeng', path=remote['path'], sha256=remote['sha256'],
                          verification_receipt=str(OUT / 'archive_verification.json')),
    status='selected', command=['/bin/rm', '--', str(ARCHIVE)])
manifest['transfer_scratch'] = transfer
save('candidate_manifest.json', manifest)
before = disk()
unchanged(transfer)
result = subprocess.run(transfer['command'], capture_output=True, timeout=5)
assert result.returncode == 0 and not ARCHIVE.exists(), result.stderr.decode()
transfer.update(status='deleted_and_verified', deleted_at_utc=now())
after = disk()
manifest['transfer_scratch'] = transfer
save('candidate_manifest.json', manifest)
save('transfer_scratch_receipt.json', dict(**transfer, before=before, after=after,
    accounting='These temporary bytes were created and removed within this cleanup; excluded from the 853168128 original bytes reclaimed.'))

# Re-read the current authority before closing; never write the task records.
requirements = (TASK / 'requirements.md').read_text()
assert 'direct removal of unused files introduced by this task' in requirements
evidence_allocated = sum(p.stat().st_blocks * 512 for p in OUT.iterdir() if p.is_file())
validation = dict(status='PASS', timestamp_utc=now(), source_files_removed=12,
    source_allocated_bytes_freed=receipt['allocated_bytes_freed'],
    source_logical_bytes_removed=receipt['logical_bytes'], prior_path_overlap=0,
    prior_paths_rechecked=0, archive_members_verified=8,
    disposable_cpu_test_tables=4, protected_count=receipt['protected_unchanged'],
    retained_count=receipt['retained_unchanged'], local_transfer_archive_removed=True,
    transfer_scratch_bytes_excluded_from_reclaimed_total=transfer['allocated_bytes'],
    evidence_allocated_bytes_before_final_report=evidence_allocated,
    summary_path=str(OUT / 'summary.md'), manifest_path=str(OUT / 'candidate_manifest.json'))
save('validation.json', validation)

summary = f'''# D31 finite cleanup handoff

PASS. Removed 12 task-owned obsolete local test files: {receipt['logical_bytes']:,} logical bytes and **{receipt['allocated_bytes_freed']:,} allocated bytes ({receipt['allocated_bytes_freed']/1048576:.8f} MiB)**. Every source had one hard link, unchanged device/inode/size/timestamps, no symlink path and no observed local open reference before removal. No directory was removed.

| Scope | Removed files | Decision |
| --- | ---: | --- |
| `d31_frontier_b` | 2 | Old dummy-run wave ledgers; preserved in verified personal-cloud archive |
| `d31_kvz_structural01` | 6 | Old synthetic structural traces and wave ledgers; preserved in the same archive |
| Two completed `d31_pytest` runs | 4 | Disposable CPU test CSV tables; retained test source reproduces them; no native measurement evidence |

Only exact paths from the previous 1,203-file inventory were considered. The six prior journals resolve to 576 unique deleted paths, excluded before any candidate stat. None was revisited. No recursive temp-tree or `/data` scan, repository mutation, task-document edit, Git commit, GPU operation or other-session file deletion occurred.

The current user's instruction governs this independent cleanup. Ownership and completed-use sources are recorded per candidate. Primary sources are the October 26 Frontier E2E runner report, October 27 KV block-zeroing report and October 30 MoE selection report. The structural report retains its original source-storage-oracle limitation; cleanup does not change test acceptance.

Preservation passed for **261 protected path identities** and **42 retained files**, including selected small-file SHA-256 values. Protected paths include `d31_direct_profiling_20261031_01`, `d31_decode_support_20261031_01`, `d31_gating_live_domain_20261031_01`, all previously protected original stages/inventories/caches and collector inputs. Existing historical summaries, logs, commands, request metrics and CPU profiles remain local. Deletion-time root-readable inspection observed **258 processes, 0 denied fields, 0 candidate-root references**. This is local point-in-time evidence; remote process status and future use were not inferred.

Archive host: `shai-ycfeng`.

- SSH path: `{remote['path']}`
- Corresponding cloud path: `{remote['path'].replace('/mnt/ws-jfs/ycfeng', '/mnt/codesign-exp/ycfeng')}`
- Compressed bytes: {remote['bytes']:,}.
- SHA-256: `{remote['sha256']}`.
- Verification: all 8 exact member sizes/SHA-256 values and the compressed SHA-256 match. The exact member-to-original-path restoration map is in `candidate_manifest.json`. Restore selected members into a fresh scratch destination; extraction was not tested.
- The local transfer archive was removed after verification. Its {transfer['allocated_bytes']:,} temporary allocated bytes were created and removed within this operation and are **excluded** from the original-file reclaimed total.

Measured available-space change during the 12 source removals: **{receipt['observed_available_bytes_delta']:,} bytes**, from {receipt['before']['available_bytes']:,} to {receipt['after']['available_bytes']:,}. Concurrent filesystem writers make this a shared-space observation, not exclusive attribution. The source-file allocation total above is the deletion-time sum of `st_blocks * 512`. Small evidence files consume some space; no local payload archive remains.

All artifacts are under `{OUT}`. The manifest is `candidate_manifest.json`; source removal journal `deleted_files.jsonl`; measured receipt `deletion_receipt.json`; archive evidence `archive_upload.json` and `archive_verification.json`; disposable transfer receipt `transfer_scratch_receipt.json`; preservation snapshots `protected_before.json` and `retained_before.json`; final assertions `validation.json`; scope checkpoint `checkpoint.md`.

Environment: kun-workspace-vgen2, `/usr/bin/python3` 3.10.6, zsh, no conda or dependency change. All substantive local commands used `ulimit -v 2097152` and `timeout 60s`; bounded reads used 15–30 seconds. SSH commands used 10-second connection timeouts and a remote 2 GiB virtual-memory limit with 55-second timeout. Exact SSH commands are retained in their JSON receipts.

```sh
ulimit -v 2097152
timeout 60s python3 -B {OUT}/cleanup.py prepare
timeout 60s python3 -B {OUT}/cleanup.py pack
timeout 60s python3 -B {OUT}/cleanup.py upload
timeout 60s python3 -B {OUT}/cleanup.py verify_archive
timeout 60s sudo -n /usr/bin/python3 -B {OUT}/inspect_processes.py
timeout 60s python3 -B {OUT}/cleanup.py delete
timeout 60s python3 -B {OUT}/finish.py
```

Do not rerun the mutation steps. An initial read-only ledger parser assertion expected inline paths in the final journal; its actual `selection_index` schema was inspected and joined to the recorded selection. This happened before candidate writes or deletion and is documented in `inspection_note.json`. Subsequent preparation, archive, removal and preservation checks passed.

No remaining action in this finite cleanup. Main D31 collection and numerical acceptance stay with the parent.
'''
(OUT / 'summary.md').write_text(summary)
checkpoint = (OUT / 'checkpoint.md').read_text()
checkpoint = checkpoint.replace('PASS 2｜BLOCKED/FAILED/SKIPPED 0｜TODO 3', 'PASS 5｜BLOCKED/FAILED/SKIPPED 0｜TODO 0')
checkpoint = checkpoint.replace('| TODO | 等待 archive_verification.json |', '| PASS | archive_verification.json：8/8 成员匹配 |')
checkpoint = checkpoint.replace('| TODO | 必须无引用且文件身份不变 |', '| PASS | 258 个进程，无权限遗漏或候选引用；12 个路径精确删除 |')
checkpoint = checkpoint.replace('| TODO | 记录删除数量、分配空间与共享磁盘观测差值 |', '| PASS | 261 个保护项与42个保留文件通过；summary.md、manifest和receipt已交付 |')
checkpoint = checkpoint.replace('至候选清单完成｜**当前前沿：** 8 个 trace 的个人云归档', '至本轮完成｜**当前前沿：** 无，有限批次已结束')
checkpoint = checkpoint.replace('1. 归档 8 个历史 trace 并验证远端 SHA-256 和全部成员。\n2. 确认无本机引用后删除 12 个精确候选，核对保护项和保留项。\n3. 交付摘要与 manifest 路径，停止扩大候选。', '1. 将 summary.md 与 candidate_manifest.json 路径返回 parent；此批次结束，不扩大候选。')
checkpoint = checkpoint.replace('8 个详细 trace 必须先有校验通过的个人云归档', '8 个详细 trace 已有校验通过的个人云归档，传输临时包已移除')
(OUT / 'checkpoint.md').write_text(checkpoint)
print(json.dumps(validation))

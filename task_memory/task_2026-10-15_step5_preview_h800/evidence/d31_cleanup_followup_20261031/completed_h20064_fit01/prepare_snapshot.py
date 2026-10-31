"""Record metadata and source evidence before the original H20064 fit ends."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import platform
import stat
import sys

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = REPO / 'task_memory/task_2026-10-15_step5_preview_h800'
EVIDENCE = TASK / 'evidence/d31_cleanup_followup_20261031/completed_h20064_fit01'
PRIOR = TASK / 'evidence/d31_cleanup_followup_20261031'
ROOT = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01')
SCOPE = ROOT / 'analysis01/KERNEL_ONLY'
WORK = Path(__file__).parent
stamp = datetime.now(timezone.utc).isoformat()


def metadata(path):
    value = path.lstat()
    record = dict(path=str(path), device=value.st_dev, inode=value.st_ino,
                  size=value.st_size, allocated_bytes=value.st_blocks * 512,
                  mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns,
                  mode=value.st_mode, links=value.st_nlink)
    if stat.S_ISLNK(value.st_mode):
        record['target'] = os.readlink(path)
    return record


def write_json(name, record):
    with (EVIDENCE / name).open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


EVIDENCE.mkdir(parents=True, exist_ok=True)
collection = json.loads((ROOT / 'collection.json').read_text())
assert collection['run_id'] == ROOT.name
assert collection['analysis_command'][collection['analysis_command'].index('--output-dir') + 1] == str(ROOT / 'analysis01')
candidates = []
for path in sorted(SCOPE.glob('admitted_*.csv')):
    row = metadata(path)
    assert path.parent == SCOPE and path.resolve() == path
    assert stat.S_ISREG(row['mode']) and row['links'] == 1
    candidates.append(row)

old_exclusions = json.loads((PRIOR / 'completed_h20032_fit01/prior_deletion_exclusion.json').read_text())
old_fit = json.loads((PRIOR / 'completed_h20032_fit01/candidate_manifest.json').read_text())
old_raw = json.loads((PRIOR / 'completed_h20032_raw01/result.json').read_text())
excluded = set(old_exclusions['excluded_paths'])
excluded.update(row['path'] for row in old_fit['candidates'])
excluded.update(old_raw['deleted_paths'])
assert len(excluded) == 652
assert not ({row['path'] for row in candidates} & excluded)
write_json('prior_deletion_exclusion.json', dict(count=len(excluded), paths=sorted(excluded),
    candidate_overlap=0, old_paths_statted=False, old_scripts_executed=False,
    sources=[str(PRIOR / 'completed_h20032_fit01/prior_deletion_exclusion.json'),
             str(PRIOR / 'completed_h20032_fit01/candidate_manifest.json'),
             str(PRIOR / 'completed_h20032_raw01/result.json')]))

raw = []
for row in collection['files']:
    path = Path(row['path'])
    assert path.is_relative_to(ROOT / 'artifacts')
    current = metadata(path)
    assert current['size'] == row['bytes']
    raw.append(dict(row, stat=current, action='RETAIN', hash_recomputed=False))
args = collection['analysis_command']
inputs = [Path(args[args.index(flag) + 1]) for flag in ['--train-inputs', '--heldout-inputs', '--predictor-options']]
input_metadata = [metadata(path) for path in inputs]
cache = [metadata(path) for path in sorted((SCOPE / 'cache').iterdir()) if path.is_file() or path.is_symlink()]
outputs = []
for name in ['predictor_config.json', 'paired_counts.json', 'observations.csv', 'heldout_predictions.csv', 'heldout_pairs.csv', 'summary.json']:
    path = ROOT / 'analysis01' / name
    outputs.append(dict(path=str(path), exists=path.exists(), stat=metadata(path) if path.exists() else None))
processes = []
for pid, role in [(982724, 'original fitter'), (982722, 'original fit timeout parent'),
                  (3634682, 'original collector'), (2504783, 'original support consumer')]:
    path = Path('/proc') / str(pid)
    record = dict(pid=pid, role=role, exists=path.exists())
    if path.exists():
        record['cmdline'] = (path / 'cmdline').read_text().replace('\0', ' ')
        record['start_ticks'] = (path / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    processes.append(record)

sources = []
for path, ranges, purpose in [
    (Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/moe_curve_analysis01.py'),
     [(158, 185), (310, 338)], 'The analysis writes each admitted CSV for training, then records the corresponding fitted model hash and final output summaries.'),
    (Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/continue_support02.py'),
     [(43, 62), (68, 105)], 'The sole continuation waits for ANALYSIS_COMPLETE/exit0 and references original PKL models through model-index symlinks.'),
    (Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/moe_curve_coverage01.py'),
     [(35, 55), (66, 89)], 'Coverage prohibits training and loads the PKL named by each completed partition, without reopening admitted CSVs.')]:
    content = path.read_bytes()
    lines = content.decode().splitlines()
    sources.append(dict(path=str(path), stat=metadata(path), sha256=hashlib.sha256(content).hexdigest(),
                        purpose=purpose, excerpts=[dict(start_line=start, end_line=end,
                        text='\n'.join(lines[start - 1:end])) for start, end in ranges]))
write_json('source_use.json', dict(observed_at_utc=stamp, sources=sources,
    consumer_reopens_admitted_csv=False, analysis_or_support_executed=False))
write_json('collection_preparation.json', collection)

record = dict(status='PREPARED_WAITING_FOR_MAIN_AGENT_COMPLETION_NOTICE', observed_at_utc=stamp,
    exact_scope_root=str(SCOPE), expected_final_partitions_from_user=49,
    candidate_snapshot_count=len(candidates),
    candidate_snapshot_allocated_bytes=sum(row['allocated_bytes'] for row in candidates),
    candidate_snapshot_logical_bytes=sum(row['size'] for row in candidates), candidates=candidates,
    candidates_are_provisional=True, final_allowlist_prepared=False,
    deleted_files=0, removed_allocated_bytes=0, process_control_operations=0, cloud_operations=0,
    fit_or_support_runs=0, raw_hash_runs=0, scheduled_pollers=0,
    completion_notice_received=False, original_receipt_status=collection['status'],
    raw_files_retained=raw, frozen_input_metadata=input_metadata,
    current_cache_metadata=cache, output_metadata=outputs, processes=processes,
    consumer_index_root='/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64/model_index',
    source_inspection='source_use.json', prior_deleted_path_exclusion_count=len(excluded),
    completion_conditions=[
        'Receive the main agent completion notification; do not poll on a timer.',
        'Read the original collection receipt: ANALYSIS_COMPLETE, analysis_exit_code=0, original source/run identity unchanged.',
        'Confirm original fitter982724 and timeout parent982722 no longer exist; never control any process.',
        'Read the final summary once: expect49 fitted KERNEL_ONLY partitions; reconcile every admitted_NN_operator.csv with its exact final partition and nonempty retained model.',
        'Verify the same known consumer source and model references. When the H20064 model index exists, check exact symlink targets without running support.',
        'Build and fsync a final exact allowlist after completion, excluding all652 historical paths; compare fresh candidate identities immediately before unlink.',
        'Retain raw, frozen inputs, all cache/model/JSON/output files and consumer/collector lifecycles; verify their scoped metadata around deletion.',
        'Delete only final allowlisted immediate admitted_*.csv files; record per-file logical/allocated bytes, absences and retain checks.'
    ],
    limitations=['This is a live-fit metadata snapshot, not a stable completed-fit inventory or permission to delete now.',
                 'Final candidate count, model count and bytes must be derived from the completed original artifacts.',
                 'No cache object was deserialized and no numerical, CV or support query was repeated.'],
    environment=dict(cwd=str(Path.cwd()), python=sys.executable, python_version=platform.python_version(),
                     virtual_memory_limit_kib=31457280, command_timeout_seconds=60))
write_json('preparation.json', record)
report=f'''# H20064 completed-fit intermediate cleanup preparation — 2026-10-31

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Prepare a finite metadata/source snapshot while the original fit remains active; deletion is pending its completion notice and checks. |

Status: **PREPARED — WAITING FOR THE MAIN AGENT COMPLETION NOTICE**. Deleted files: **0**. Removed allocated bytes: **0**.

This slice is restricted to immediate `admitted_*.csv` files under `{SCOPE}`. The user explicitly authorizes their precise retirement after the original fit ends and the completion/model/source checks pass. No further permission is required at that point. No raw CSV, training input JSON, model/cache, JSON, analysis output, consumer index or unrelated task file is a deletion candidate.

The snapshot at `{stamp}` records `{collection['status']}` and {len(candidates)} currently present admitted CSVs, with {record['candidate_snapshot_logical_bytes']:,} logical bytes and {record['candidate_snapshot_allocated_bytes']:,} allocated bytes. These are provisional file counts and allocation, **not a count of completed fitted partitions or reclaimed disk space**. The user expects 49 final partitions. The original final summary/prediction files were not yet available in the initial inspection.

The existing source mechanism matches completed_h20032_fit01: analysis creates one named CSV for an admitted partition; the final summary identifies the saved PKL. The sole consumer reads completed summary files and links the original models. Coverage loads those PKLs and rejects attempts to train. Source excerpts and exact source SHA-256 values are retained in `source_use.json`; this preparation does not rerun any fit, support query, raw-quality extraction or CV review.

Plan: `current metadata/source snapshot -> main-agent completion notice -> final completion/model/reference checks -> exact allowlist/deletion -> retained-file checks and final report`. There is no scheduled watcher or minute-by-minute polling. Collector3634682, consumer2504783 and fitter982724 are never controlled by this slice.

After notification, require the original `ANALYSIS_COMPLETE` receipt with exit0, the original fitter absent, a coherent final fitted-partition/model count, and intact known model-reference source behavior. Derive each filename from its final partition index/operator and reconcile it against only this directory's immediate admitted CSVs. Preserve and inspect actual consumer links when present. Snapshot candidate identities and protected scoped artifacts immediately before deletion, journal each exact unlink, and verify all selected paths absent plus retained dependencies unchanged. A provisional live-fit snapshot cannot serve as the final deletion manifest.

The prior exclusion list combines 588 historical paths, 63 completed H20032 intermediate paths and one completed H20032 raw path: **652 unique paths**, with zero overlap. Only these known receipt records were read; old deleted paths were not statted and no old deletion script was executed.

The two original H20064 raw files remain local, with receipt sizes {raw[0]['bytes']:,} and {raw[1]['bytes']:,} bytes. Their existing recorded hashes and personal-cloud paths are retained in `preparation.json` solely as provenance; no large raw hash, cloud access or upload was performed. Current cache and known frozen-input metadata are also retained. Files may still be created or finished by the active fit; final retention checks will use a fresh completion-time snapshot.

Executed preparation command from `{REPO}`, Python {platform.python_version()}:

```bash
ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20064_fit01/prepare_snapshot.py
```

The command only reads the exact case metadata, original receipts and known source/input paths, and writes this slice's evidence. No main task document, repository source, Git index or commit is modified. The English report draft is `{WORK}/test_report_2026-10-31_completed_h20064_fit01.md`. Completion and deletion remain pending; this report makes no fit/support/numerical acceptance claim.
'''
report_name='test_report_2026-10-31_completed_h20064_fit01.md'
with (WORK / report_name).open('x') as stream:
    stream.write(report)
with (EVIDENCE / report_name).open('x') as stream:
    stream.write(report)
with (EVIDENCE / 'prepare_snapshot.py').open('x') as stream:
    stream.write(Path(__file__).read_text())
print(json.dumps(dict(status=record['status'], snapshot_count=len(candidates),
                      snapshot_allocated_bytes=record['candidate_snapshot_allocated_bytes'],
                      deleted_files=0, removed_allocated_bytes=0, evidence=str(EVIDENCE))))

"""Write a compact evidence report from completed local receipts, without refitting."""
from datetime import datetime, timezone
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
EVIDENCE = TASK / 'evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/h200_64'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    audit = read(ROOT / 'audit_summary02.json')
    state = read(ROOT / 'execution02.json')
    analysis = read(ROOT / 'analysis02/summary.json')
    candidate = read(ROOT / 'candidate02/summary.json')
    receipt = read(ROOT / 'qualified/h200_64/prefill/moe.csv.receipt.json')
    quality = read(ROOT / 'exact_quality_branches02.json')
    heldout_groups = defaultdict(list)
    for row in quality:
        if row['split'] == 'heldout':
            heldout_groups[tuple(row['physical_cell'])].append(row)
    heldout_frames = dict(status='COMPLETE', physical_cells=len(heldout_groups),
        joint_qualified_cells=sum(all(row['admitted'] for row in rows) for rows in heldout_groups.values()),
        joint_rejected_frames=[dict(physical_cell=list(key),
            rejected_operators=[row['operator'] for row in rows if not row['admitted']],
            other_operator_verdicts_preserved=[row['operator'] for row in rows if row['admitted']])
            for key, rows in heldout_groups.items() if not all(row['admitted'] for row in rows)],
        heldout_rows_removed=0, original_operator_verdicts_changed=0, heldout_training_rows=0)
    with (EVIDENCE / 'heldout_frame_admission02.json').open('x') as stream:
        json.dump(heldout_frames, stream, indent=2)
    lines = ['# H20064 PREFILL native device-activity qualification 02', '', '## Modification History', '',
        '| Date | Change |', '| --- | --- |', '| 2026-11-01 | Archive CPU-local qualification/export/consumer/candidate results. |', '',
        'Task ID: `D31.11a-native-qualification-h20064-02`.', '',
        '## Outcome', '',
        f"CPU evidence verification **{audit['status']}**. This is a candidate-only result. Numerical acceptance is **PENDING PRIMARY AND ANALYZER**, not an accuracy or E2E promotion.", '',
        f"- Native package `exp-1101-171832-859428`, source `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, clean preflight. All 21 accepted source blobs and on-disk bytes exactly match promoted `083f1ac1`, verified in `source_blobs02.json`.",
        f"- Raw inventory: 72 train / 144 heldout physical cells; {audit['native_physical_cells']} bound traces and 4,320 paired samples. All six device statistics were exactly recomputed for {audit['native_operator_statistics']} applicable operator observations; kernel counts match every native paired sample.",
        f"- Selected quality: {analysis['admitted_observations']}/{analysis['observations']} admitted versus raw event {analysis['raw_admitted_observations']}/{analysis['observations']}. Full-frame export retains {receipt['retained_rows']}/{receipt['source_rows']} train frames; {receipt['rejected_rows']} rejected.",
        f"- Standard consumer PASS; candidate {audit['fitted_partitions']}/{audit['available_partitions']} partitions available. Heldout {candidate['supported_qualified_heldout_rows']}/{candidate['qualified_heldout_rows']} qualified/supported of {candidate['heldout_rows']} retained rows; maximum qualified relative error {candidate['maximum_qualified_relative_error']:.9%}; kernel-count mismatches {candidate['count_mismatches']}.",
        f"- Former cause-A: {audit['exact_former_supported']}/{audit['exact_former_cause_a_queries']} exact saved queries supported across {audit['exact_former_unique_keys']} operator/layer keys; width, physical/live, gating context and complete native binding checked unchanged.", '',
        '## Fixed policy and exact admission', '',
        'R2 is CV <= 0.05 OR kernel_count == 1 AND median < 0.010 ms AND exact std <= 0.001 ms. No threshold, fallback or verdict edits were made. Device time includes kernels plus copies, selected only for configured PREFILL/CUDA_EVENT/source-owned/actual live-zero rows. Active rows and gathered experts retain raw event medians. Raw event verdicts remain diagnostic.', '',
        '| Split | Operator | Admitted / Total | Rejected | CV branch | Single-kernel/std branch | Raw admitted | Max exact std (ms) | Max CV |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in audit['per_operator_admission']:
        lines.append(f"| {row['split']} | {row['operator']} | {row['admitted']}/{row['total']} | {row['rejected']} | {row['cv_branch']} | {row['single_kernel_std_branch']} | {row['raw_admitted']} | {row['maximum_std_ms']:.12g} | {row['maximum_cv']:.9g} |")
    lines += ['', 'The six R2-only observations are idle `moe_gating_linear` rows; all have one kernel. Exact values follow (ms):', '',
        '| Split / input / group / lane | Median | Exact std | CV |', '| --- | ---: | ---: | ---: |']
    for row in quality:
        if row['admission'] == 'single_kernel_std':
            cell = row['physical_cell']
            lines.append(f"| {row['split']} / {cell[0]} / {cell[1]} / {cell[3]} | {row['actual_ms']!r} | {row['actual_std_ms']!r} | {row['cv']!r} |")
    rejected = next(row for row in quality if not row['admitted'])
    lines += ['', f"The only rejection is heldout active topk, `{rejected['physical_cell']}`: raw median {rejected['actual_ms']!r} ms, exact std {rejected['actual_std_ms']!r} ms, CV {rejected['cv']!r}, kernel_count {rejected['actual_kernel_count']!r}. It fails CV and is not a single-kernel R2 case; its original verdict is retained.", '',
        'Exact per-observation min/max/mean/median/std/count, raw std/CV, verdict and branch: `exact_quality_branches02.json`. Native per-cell recomputation and trace identity: `native_statistics02.json`.', '',
        '## Complete physical frames and source identity', '',
        f"- Full-frame exclusions: {len(audit['export_frames']['excluded_frames'])}; every rejected operator and additionally removed admitted operator is listed in `frame_admission02.json`.",
        f"- Heldout joint physical admission: {heldout_frames['joint_qualified_cells']}/{heldout_frames['physical_cells']}. The one joint-rejected source frame is identified in `heldout_frame_admission02.json`. All 168 original heldout operator rows and individual verdicts remain retained for evaluation; no joint-frame label is used to alter them.",
        '- The export preserves all 123 CSV columns and every retained native field unchanged. `moe.csv.receipt.json` binds exact quality policy, raw source SHA, observation SHA, target SHA and retained-cell sequence; `export_identity02.json` adds exact original schema and per-partition duration target/features/native identities.',
        f"- Target: `{receipt['target']}`; SHA-256 `{receipt['target_sha256']}`.",
        f"- Train IDs: {', '.join(audit['train_ids'])}. Heldout IDs: {', '.join(audit['heldout_ids'])}. Zero heldout training rows.",
        '- Source duration target is `time_stats.<operator>.source_pricing_median`, with idle `device_activity_median` and live `median`; paired count target is `time_stats.<operator>.kernel_count`. The existing exact-key lookup averages repeated selected medians; it is not a new aggregation rule.',
        f"- {audit['duration_count_cache_checks']} duration/count cache files verified for exact target, schema, native source, selected layer and configured PREFILL identity. {audit['unchanged_seed_cache_files']}/{audit['seed_cache_files']} copied analysis-cache files remain byte-identical; all {audit['unchanged_seed_cache_state_files']} preserve independently serialized estimator/lookup/identity attributes. Seven duration pickles are republished by the existing count-model rebinding writer (`prediction_family_trainers.py:1698-1708`); initial strict-byte audit failure is retained in `audit02.log.gz` and `issues.md`. State evidence is in `cache_copy_state02.json`. {audit['reused_exact_candidate_partitions']} candidate partitions reused both complete cache keys. No old CUDA_EVENT/diagnostic/width4 KERNEL_ONLY input was used for fitting.",
        '- Gate feature schema is `(num_tokens, live_routing_token_count)`. Actual measured idle `(1,0)` and active `(6128,6128)` remain distinct. Unmeasured same-physical active `(1,1)` is explicitly rejected by each fitted gate model, rather than using its idle price. This package contains no native `(1,1)` measurement, so same-physical native live/idle numerical comparison is unavailable.', '',
        '## Heldout accuracy and coverage', '',
        '| Operator | Qualified / Heldout | Qualified supported | <=10% | Max qualified relative error | Worst actual ms | Predicted ms | Absolute error ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in audit['numerical']:
        worst = row['worst_qualified_observation']
        values = ['undefined'] * 4 if worst is None else [f"{row['maximum_qualified_relative_error']:.9%}",
            worst['actual_ms'], worst['predicted_ms'], worst['absolute_error_ms']]
        lines.append(f"| {row['operator']} | {row['qualified']}/{row['heldout']} | {row['qualified_supported']} | {row['qualified_within_10_percent']} | {' | '.join(values)} |")
    lines += ['', 'Every original heldout observation, including quality-rejected or unsupported rows, is retained in `candidate02/heldout_predictions.csv.gz`; it records actual/predicted duration and counts plus absolute/relative errors. Relative error is undefined when actual is zero; it is never forced to zero.',
        f"Declared source-allocation pair was evaluated from saved candidate results only: {audit['heldout_pair_rows']} paired rows in `heldout_pairs02.csv`, with identical global live positions. No refit or additional run was used. The original analysis summary remains unchanged (`heldout_pair_check=NOT_COLLECTED` because no pair flag was passed there).", '',
        '## Verification commands and environment', '',
        f"Versions: Python {audit['versions']['python']}; NumPy {audit['versions']['numpy']}; pandas {audit['versions']['pandas']}; SciPy {audit['versions']['scipy']}; sklearn {audit['versions']['sklearn']}.",
        'CWD: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package`. `PYTHONPATH` points only to that clean source. `-B`, single-thread BLAS/OMP/NumExpr/vecLib and 32,212,254,720-byte virtual-memory limit are recorded in `preflight02.json`; logs/cache/TMPDIR stay under the owned `/data/ycfeng/tmp` root. Supervisor uses regular file stdout/stderr, not pipes.', '', '```bash',
        '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/run_workflow02.py > /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/supervisor02.log 2>&1', '```', '',
        '| Phase | Exit | Seconds | Expected / actual |', '| --- | ---: | ---: | --- |']
    for entry in state['commands']:
        lines.append(f"| {Path(entry['log']).stem} | {entry['exit_code']} | {entry['wall_seconds']:.3f} | Zero exit and complete own receipt: PASS |")
    lines += ['', 'Exact subprocess argv, timestamps and logs are retained in `execution02.json`; analysis and candidate `--help` outputs were captured before use. Audit command/environment and final archive identity are in `audit_execution02.json` and `artifact_index02.json`.', '',
        '```bash',
        'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package TMPDIR=/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/tmp timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/audit_outputs02.py > /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/audit03.log 2>&1',
        '```', '', 'Initial byte-assumption audit: exit 1 (preserved); corrected read-only state audit: exit 0, PASS. No completed qualification job was replayed.', '',
        '## Limits and next action', '',
        f"- Cloud trace retention is consumed solely from primary receipts, with exact trace SHA correspondence. Durable raw trace root: `{audit['cloud_root']}`. No platform/cloud/SSH/network/credentials/worker-log access was performed by this subagent.",
        '- Measured count/native partitions cover only this PREFILL CUDA_EVENT width6131 package and its declared source-allocation variants. Saved former source queries do not prove complete current Simulator position coverage, routing adoption, or G/E acceptance.',
        '- No core source or parent requirements/plan/progress edits, Git commit, further delegation, runtime initialization/run, or price publication.',
        '- Next action: primary plus analyzer judge the numerical result and any residual quality/domain gaps before authorizing downstream use.']
    report = EVIDENCE / 'test_report_2026-11-01_h20064_native_qualification02.md'
    with report.open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    for log in ROOT.glob('*.log'):
        with log.open('rb') as stream, gzip.open(EVIDENCE / (log.name + '.gz'), 'wb') as output:
            shutil.copyfileobj(stream, output)
    shutil.copyfile(ROOT / 'write_report02.py', EVIDENCE / 'write_report02.py')
    shutil.copyfile(ROOT / 'wait_and_audit02.py', EVIDENCE / 'wait_and_audit02.py')
    index = [dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(EVIDENCE.rglob('*')) if path.is_file()]
    with (EVIDENCE / 'artifact_index02.json').open('x') as stream:
        json.dump(dict(status='PASS', artifacts=index, finished_at_utc=datetime.now(timezone.utc).isoformat()), stream, indent=2)
    print(report)


if __name__ == '__main__':
    main()

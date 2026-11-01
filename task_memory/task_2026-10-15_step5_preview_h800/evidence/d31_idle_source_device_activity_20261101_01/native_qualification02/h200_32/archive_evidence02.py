"""Archive the completed local CPU qualification without replacing prior evidence."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path('/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32')
CODE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package')
TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
EVIDENCE = TASK / 'evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/h200_32'
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'

resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['TMPDIR'] = str(ROOT / 'tmp')
csv.field_size_limit(sys.maxsize)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, text):
    with Path(path).open('x') as stream:
        stream.write(text)


def main():
    state = load(ROOT / 'execution02.json')
    audit = load(ROOT / 'candidate_audit02.json')
    observations = load(ROOT / 'observation_audit02.json')
    receipt = load(state['receipt'])
    target = Path(state['target'])
    consumer = load(target.with_suffix('.consumer.json'))
    assert audit['status'] == consumer['status'] == 'PASS'
    assert all(command['exit_code'] == 0 for command in state['commands'])
    assert sha(target) == receipt['target_sha256'] == audit['target_sha256']
    assert receipt['quality_policy'] == consumer['quality_policy'] == audit['quality_policy']
    assert receipt['retained_rows'] == 36 and receipt['heldout_rows_promoted'] == 0
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE, text=True).strip()
    assert commit == state['frontier_commit'] and not dirty

    with Path(receipt['raw_source']['path']).open(newline='') as stream:
        source_reader = csv.reader(stream)
        source_header = next(source_reader)
        source_rows = list(source_reader)
    with gzip.open(target, 'rt', newline='') as stream:
        target_reader = csv.reader(stream)
        target_header = next(target_reader)
        target_rows = list(target_reader)
    assert source_header == target_header and source_rows == target_rows
    header_hash = hashlib.sha256(json.dumps(source_header, separators=(',', ':')).encode()).hexdigest()
    schema = dict(status='PASS', source=receipt['raw_source']['path'], target=str(target),
                  field_count=len(source_header), exact_field_names=source_header,
                  header_sha256=header_hash, source_rows=len(source_rows), target_rows=len(target_rows),
                  all_field_values_identical=True, heldout_rows_promoted=0,
                  retained_field_sequence_sha256=receipt['retained_field_sequence_sha256'])
    schema_path = ROOT / 'schema_audit02.json'
    if schema_path.exists():
        assert load(schema_path) == schema
    else:
        write_new(schema_path, json.dumps(schema, indent=2) + '\n')

    if EVIDENCE.exists():
        assert not any(EVIDENCE.iterdir()), 'Existing evidence is not empty; do not replace it'
    else:
        EVIDENCE.mkdir(parents=True, exist_ok=False)
    selected = [
        'execution02.json', 'observation_audit02.json', 'candidate_audit02.json', 'schema_audit02.json',
        'run_qualification02.py', 'audit_candidate02.py', 'archive_evidence02.py',
        'analysis02.log', 'frame_admission02.log', 'consumer02.log', 'candidate_fit02.log',
        'candidate_audit02.log', 'candidate_audit03.log', 'supervisor02.log', 'archive_evidence02.log',
        'inputs/moe_inputs_train.json', 'inputs/moe_inputs_heldout.json', 'inputs/predictor_options.json',
        'scripts/check_frame_admission02.py', 'scripts/export_qualified_frames02.py',
        'scripts/verify_consumer02.py', 'scripts/frame_admission02.json',
        'analysis02/collection.json', 'analysis02/CUDA_EVENT/summary.json',
        'analysis02/CUDA_EVENT/partitions.json', 'analysis02/CUDA_EVENT/observations.csv',
        'analysis02/CUDA_EVENT/heldout_predictions.csv', 'analysis02/CUDA_EVENT/fit_manifest.json',
        'candidate02/summary.json', 'candidate02/cache_sources.json', 'candidate02/CUDA_EVENT/models.json',
        'qualified_inputs02/h200_32/prefill/moe.csv.receipt.json',
        'qualified_inputs02/h200_32/prefill/moe.csv.consumer.json',
    ]
    artifacts = []
    for relative in selected:
        source = ROOT / relative
        if not source.exists():
            continue
        destination = EVIDENCE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(source.read_bytes())
        assert sha(source) == sha(destination)
        artifacts.append(dict(source=str(source), archive=str(destination), sha256=sha(destination), bytes=destination.stat().st_size))
    for name, item in state['upstream_native_verification'].items():
        source = Path(item['path'])
        assert sha(source) == item['sha256']
        destination = EVIDENCE / 'upstream_native_verification' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(source.read_bytes())
        artifacts.append(dict(source=str(source), archive=str(destination), sha256=sha(destination), bytes=destination.stat().st_size))

    exact_commands = [shlex.join(command['command']) for command in state['commands']]
    exact_commands += [
        shlex.join([PYTHON, '-u', '-B', str(ROOT / 'run_qualification02.py')]) + ' > ' + str(ROOT / 'supervisor02.log') + ' 2>&1',
        shlex.join([PYTHON, '-u', '-B', str(ROOT / 'audit_candidate02.py')]) + ' > ' + str(ROOT / 'candidate_audit02.log') + ' 2>&1  # first audit: failed metadata-byte assumption',
        shlex.join([PYTHON, '-u', '-B', str(ROOT / 'audit_candidate02.py')]) + ' > ' + str(ROOT / 'candidate_audit03.log') + ' 2>&1  # corrected audit: PASS',
        shlex.join([PYTHON, '-u', '-B', str(ROOT / 'archive_evidence02.py')]) + ' > ' + str(ROOT / 'archive_evidence02.log') + ' 2>&1  # precreated empty destination: FileExistsError',
        shlex.join([PYTHON, '-u', '-B', str(ROOT / 'archive_evidence02.py')]) + ' > ' + str(ROOT / 'archive_evidence03.log') + ' 2>&1  # verified empty destination and existing identical schema artifact',
    ]
    write_new(EVIDENCE / 'commands02.txt', '\n\n'.join(exact_commands) + '\n')

    counts = {row['operator']: {} for row in observations['per_operator']}
    for row in observations['per_operator']:
        counts[row['operator']][row['split']] = row
    count_lines = []
    for operator in sorted(counts):
        train, heldout = counts[operator]['train'], counts[operator]['heldout']
        count_lines.append(f"| `{operator}` | {train['admitted']}/{train['rows']} | {heldout['admitted']}/{heldout['rows']} | {train.get('raw_admitted', 0)}/{train['rows']} | {heldout.get('raw_admitted', 0)}/{heldout['rows']} | {heldout.get('single_kernel_std', 0)} |")
    error_lines = []
    for item in audit['per_operator']:
        row = item['maximum_error_observation']
        error_lines.append(f"| `{item['operator']}` | {row['predicted_ms']} | {row['actual_ms']} | {row['absolute_error_ms']} | {float(row['relative_error'])*100:.9f}% | {item['supported_qualified_rows']}/{item['heldout_rows']} |")
    r2_lines = []
    for row in observations['single_kernel_std_rows']:
        r2_lines.append(f"| `{row['moe_input_id']}` | {row['moe_layer_ids']} | {row['moe_source_lane_id']} | {row['actual_ms']} | {row['actual_std_ms']} | {row['cv']} |")
    cause_lines = []
    for row in audit['former_cause_a_key_support']:
        key = row['original_query']['key']
        cause_lines.append(f"| `{key['operator']}` | {key['moe_layer_ids']} | {row['predicted_ms']} | {row['predicted_kernel_count']} |")
    duration_rewrites = audit['seed_duration_pickle_byte_changes']

    report = f'''# H20032 Native PREFILL CUDA_EVENT CPU Qualification

## Modification History
| Date | Change |
| --- | --- |
| 2026-11-01 | Archive the single completed native02 qualification, consumer, candidate and exact-key audits. |

Task ID: `D31.11a-native-qualification-h20032-02`. **Local CPU pipeline: PASS; numerical admission awaits primary + analyzer.**

## Scope and environment
- Read-only clean source: `{CODE}`, commit `{commit}`; no source edits, commits, delegation, platform/cloud/SSH/network/credential/worker-log access.
- Inputs: `{state['raw_csvs'][0]['path']}` and `{state['raw_csvs'][1]['path']}`. SHA256: train `{state['raw_csvs'][0]['sha256']}`, heldout `{state['raw_csvs'][1]['sha256']}`.
- Native run `exp-1101-171833-007409` is Succeeded according to the primary's supplied local receipts; this subtask does not independently inspect the platform or cloud traces.
- Python `{PYTHON}`: 3.10.6; NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2. No conda activation command was used.
- `-B`; OMP/OpenBLAS/MKL/NumExpr/BLIS threads = 1; `RLIMIT_AS=32212254720` bytes, equivalent to `ulimit -Sv 31457280`; `TMPDIR={ROOT / 'tmp'}`. Supervisor and child logs are regular files.
- Exact executed commands, including timeouts and paths: `commands02.txt`; command exit codes, versions and timestamps: `execution02.json`. No live or completed analysis/fit was replayed.

## Admission observations
Expected: the existing shared R2 admits CV ≤ 0.05, or exactly one kernel with median < 0.010 ms and exact std ≤ 0.001 ms; CV remains std/mean. Configured PREFILL/CUDA_EVENT, source-owned live=0 rows use device activity (kernels plus copies); live source and expert rows retain raw event medians.

| Operator | Train selected pass/rows | Heldout selected pass/rows | Train raw-event pass/rows | Heldout raw-event pass/rows | Heldout single-kernel/std branch |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(count_lines)}

Observed: 42/42 train and 84/84 heldout applicable observations pass the selected policy; zero selected rejections. Raw-event policy alone rejects 5 train + 10 heldout idle-source observations. All 15 are selected device-activity rows; 12 use CV and 3 use R2's single-kernel/std branch. Exact min/max/mean/std/median/count, raw vs selected verdicts and all idle rows are retained in `observation_audit02.json` and `analysis02/CUDA_EVENT/observations.csv`.

Only these 3 rows use the added R2 branch; all are idle `moe_gating_linear`, one kernel:
| Heldout input | Layer | Source lane | Selected median (ms) | Exact std (ms) | CV |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(r2_lines)}

Physical-frame admission: 36/36 train and 72/72 heldout cells pass; exclusions = 0 in both splits. A physical cell is kept only when every applicable operator observation passes; no operator-only row removal or manual verdict changes.

## Export and normal consumer
- Qualified target: `{target}`; SHA256 `{receipt['target_sha256']}`. Receipt: `qualified_inputs02/h200_32/prefill/moe.csv.receipt.json`.
- `quality_policy={{"max_cv":0.05,"single_kernel_median_ms":0.01,"single_kernel_max_std_ms":0.001}}` is identical in analysis, export, consumer and candidate receipts.
- Exact schema: {len(source_header)} fields, header SHA256 `{header_hash}`; all field names and the direct source/target equality check are in `schema_audit02.json`. Every string field and row is identical between the 36-row raw train source and exported gzip. Retained field-sequence SHA256 `{receipt['retained_field_sequence_sha256']}`.
- Heldout rows promoted = 0; train/heldout IDs are disjoint. The source and native-source identities are not relaxed; gathered width remains 6129 and role is PREFILL.
- The unchanged normal consumer recipe reports PASS on 36 physical cells, 42 applicable observations and 7 partitions. Consumer script SHA256 equals its original recipe SHA256 (`{state['consumer_origin']['sha256']}`).

## Candidate fit and heldout verification
Expected: production binder facts/targets/features and exact native identity are retained; candidates train on qualified train rows only. Check supported heldout error ≤ 10%, correct counts and no idle/live identity collision.

- Seven duration candidates and paired kernel-count caches use actual returned binder facts. Source operators target `time_stats.<operator>.source_pricing_median` with features `[num_tokens, live_routing_token_count]` and identity `source_pricing_median`, idle=`device_activity_median`, live=`median`; expert duration target remains `time_stats.moe_grouped_gemm.median` with its returned 15 features. Count targets are `time_stats.<operator>.kernel_count` with the matching configured PREFILL identity.
- Analysis trained once (560.194 s). Normal consumer: 2.701 s. Candidate materialization: 4.275 s, reusing only the 14 same-package, same-clean-code duration/count caches from this completed analysis, not an old dataset or diagnostic. Source cache SHA/paths, saved candidate hashes, actual identity/facts/targets and count proof are in `candidate_audit02.json` and `candidate02/cache_sources.json`.
- All 84 qualified heldout observations are inside support and predicted; max relative error = {audit['maximum_qualified_relative_error']*100:.9f}% (**PASS at 10%**). Predicted kernel-count mismatches = 0. Expert heldouts also preserve exact ordered local-count support; candidate predictions equal the completed analysis's returned predictions.
- Heldout input variants remain heldout. No complete actual-position/runtime/G/E or separately requested heldout pair-equivalence qualification was performed.

Each row below is that operator's maximum-relative-error heldout observation, not its maximum-absolute-error observation; full per-observation absolute/relative/count errors are in `analysis02/CUDA_EVENT/heldout_predictions.csv`.
| Operator | Predicted (ms) | Actual selected (ms) | Absolute error (ms) | Relative error | Supported/heldout |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(error_lines)}

No zero-duration actual occurs in these supported rows. The audit explicitly leaves relative error undefined if actual = 0; it does not divide by a substituted denominator.

Same-physical gate isolation: each layer's idle measured key `(physical=1, live=0)` is separate from `(1,1)`. The latter is **rejected**, not mapped to idle: `MoE source-local curve requires an exact physical/live measured key`. This is a negative isolation check, not evidence that an active one-row key was measured or admitted. Rebinding the same rows with DECODE yields `median`, not the PREFILL source-pricing identity.

## Former cause-A key support and limits
Exact historical keys are available at `{TASK / 'evidence/d31_gate_physical_20261031_01/support_entry03/h200_32/missing_keys.json'}`. All 5 H20032 unique PREFILL/CUDA_EVENT width-6129 source-local 1/0 keys now have exact feature support with the same layer, context and native binding. That historical file represents 10 occurrences across two old input IDs; this audit proves 5 unique keys, not a full replay of those occurrences or the position schedule.

| Operator | Layer | Candidate duration (ms) | Kernel count |
| --- | --- | --- | --- |
{chr(10).join(cause_lines)}

Remaining missing support **within those 5 unique keys: 0**. Complete actual position coverage, other widths/roles/keys, routing review, pricing/runtime promotion and clean G/E remain outside this CPU subtask.

## Audit correction and final status
The first candidate audit failed a byte-equality assumption for {len(duration_rewrites)} duration cache copies. Inspected existing trainer code (`prediction_family_trainers.py:1697-1708`) reattaches source support and rewrites duration pickles during candidate materialization. Initial same-package seed hashes and original analysis source bytes remain verified; final candidate files are checked by their new SHA, estimator state, binder identity, features, target, support and predictions. Count copies remain unchanged. Only the owned audit expectation changed; source, thresholds, admissions, fitted predictions and package inputs did not. `candidate_audit02.log` preserves the failure; corrected `candidate_audit03.log` and `candidate_audit02.json` report PASS. No analysis or fit rerun.

The archive's first attempt stopped at an already created, empty owned destination (`archive_evidence02.log`). Its retry accepts only that verified empty directory and the identical schema artifact from the first attempt; no prior receipt is replaced. No qualification or candidate work is replayed.

All requested local CPU deliverables are complete. `check_progress02.md` records the route checkpoint. Parent task records are untouched. Final numerical admission is reserved for the primary + analyzer; this report grants no pricing/runtime promotion.
'''
    report_name = 'test_report_2026-11-01_d31_11a_h20032_native_qualification02.md'
    write_new(EVIDENCE / report_name, report)
    checkpoint = '''## 1. 规划完成情况

### Modification History
| Date | Change |
| --- | --- |
| 2026-11-01 | Record the completed CPU milestone and the numerical-admission handoff. |

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 0｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Selected/raw verdict and whole-cell admission | PASS | observation_audit02.json: 42 train + 84 heldout observations; no physical exclusions. |
| Qualified export | PASS | Native field/schema equality; 36/36 train cells; heldout promotion 0. |
| Normal consumer | PASS | Unchanged consumer recipe reports PASS with matching R2 policy. |
| Candidate fit and heldout/count/identity support | PASS | candidate_audit02.json: 84/84 supported; maximum error 6.704%; count mismatches 0. |
| CPU evidence archive and report | PASS | test_report and artifacts02.json; no source or parent-record edits. |
| Numerical admission | TODO | Reserved for primary + analyzer by requirements.md:116 and parent plan.md:245. |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本 CPU 子任务开始至归档｜**当前前沿：** primary + analyzer numerical admission

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | The owned audit correction was required for cache proof and stopped once PASS. |
| D2 细节反复重试 | CLEAR | One failed byte-equality assumption, one source-grounded correction; no fit replay. |
| D3 支线问题修补 | CLEAR | All work maps to the explicitly requested CPU qualification deliverables. |
| D4 可并行任务停滞 | CLEAR | This subtask has actual analysis→frame→export→consumer→candidate dependencies; user prohibits delegation. |
| D5 超范围镀金 | CLEAR | No model/runtime feature, threshold, policy or source edits. |
| D6 分析空转 | CLEAR | Inspections produced completed exports, candidate proofs and a report. |
| D7 路线违背 | CLEAR | Local CPU only; existing source/width/native identity, device pricing and R2 preserved. |

**文档检查：** S1–S6 均未发现本 CPU 子任务的明显缺陷；最新原始请求及 plan.md:245保留后续 numerical/runtime 节点。
**归因：** 无

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. Primary + analyzer inspect the archived evidence → done condition: explicit numerical admission decision.
2. Primary integrate the result into its task records → done condition: this CPU subtask is distinguished from unverified actual-position/runtime/G/E work.

## 4. 最值得关注的 3 点

1. All 84 selected heldouts are supported; maximum error is 6.704%, with no count mismatch.
2. Five historical unique cause-A keys are supported; complete position-schedule coverage is not proved.
3. Numerical admission and runtime/pricing promotion remain the primary's responsibility, not this technical PASS.
'''
    write_new(EVIDENCE / 'check_progress02.md', checkpoint)
    completion = dict(status='LOCAL_CPU_QUALIFICATION_COMPLETE_AWAITING_NUMERICAL_ADMISSION',
                      task_id=state['task_id'], frontier_commit=commit, source_clean=True,
                      evidence_dir=str(EVIDENCE), report=str(EVIDENCE / report_name),
                      physical_train_cells=36, physical_heldout_cells=72, train_observations=42,
                      heldout_observations=84, heldout_supported=84,
                      maximum_heldout_relative_error=audit['maximum_qualified_relative_error'],
                      count_mismatches=0, former_cause_a_unique_keys_supported=5,
                      numerical_admission=False, price_publication=False, runtime_promotion=False,
                      archive_artifacts=artifacts, finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_new(EVIDENCE / 'artifacts02.json', json.dumps(completion, indent=2) + '\n')
    write_new(ROOT / 'completion02.json', json.dumps(completion, indent=2) + '\n')
    print(json.dumps({key: value for key, value in completion.items() if key != 'archive_artifacts'}, indent=2), flush=True)


if __name__ == '__main__':
    main()

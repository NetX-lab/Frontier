"""Retain the exact scoped trainer results and a complete candidate disposition ledger."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
INPUT = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/l2_candidates01')
SCRATCH = Path('/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01')
EVIDENCE = REPO / 'task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_trainer_consumption_20261031'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def main():
    source = json.loads((INPUT / 'selection.json').read_text())
    ledger = json.loads((INPUT / 'observations.json').read_text())
    frozen = []
    for item in source['files']:
        candidate_hash = digest(item['candidate_path'])
        original_hash = digest(item['source_path'])
        if candidate_hash != item['candidate_sha256'] or original_hash != item['source_sha256']:
            raise ValueError('Original or frozen candidate checksum changed')
        frozen.append({**item, 'verified_candidate_sha256': candidate_hash,
            'verified_source_sha256': original_hash, 'unchanged': True})
    accepted = []
    fits = []
    families = []
    for role, method in [('PREFILL', 'CUDA_EVENT'), ('PREFILL', 'KERNEL_ONLY'), ('DECODE', 'KERNEL_ONLY')]:
        name = f'{role}_{method}'
        directory = SCRATCH / name
        accepted.extend(json.loads((directory / 'observations.json').read_text()))
        fit_records = json.loads((directory / 'fits.json').read_text())
        candidate_frame_summary = next(item for item in source['files'] if f'/{role.lower()}/' in item['candidate_path'] and item['candidate_path'].endswith('linear_op.csv' if method == 'CUDA_EVENT' else 'linear_op_kernel_only.csv'))
        for fit in fit_records:
            expected = [(r['row_index'], r['num_tokens']) for r in ledger if r['candidate'] and r['role'] == role and r['method'] == method and r['operator'] == fit['model_name'].removesuffix('_kernel_count')]
            actual = list(zip(fit['consumed_indices'], fit['consumed_num_tokens']))
            if sorted(expected) != sorted(actual):
                raise ValueError('Actual trainer rows differ from qualified candidate row identities')
            if fit['cache_hit']:
                raise ValueError('Initial training unexpectedly reused a cache')
        fits.extend([{**item, 'role': role, 'method': method} for item in fit_records])
        for target in directory.iterdir():
            if target.is_file():
                dest = EVIDENCE / name / target.name
                dest.parent.mkdir(exist_ok=True)
                shutil.copy2(target, dest)
        for suffix in ['stdout.log', 'stderr.log', 'exit.txt']:
            target = SCRATCH / f'{name}.{suffix}'
            if target.exists():
                shutil.copy2(target, EVIDENCE / target.name)
        summary = json.loads((directory / 'summary.json').read_text())
        families.append(dict(role=role, method=method, observations=summary['observations'],
            consumed=summary['consumed'], dropped=summary['not_consumed'],
            duration_fits=summary['duration_fits'], count_fits=summary['count_fits'],
            call_seconds=sum(c['elapsed_seconds'] for c in summary['calls']),
            python=summary['python'], versions=summary['versions'],
            trainer_errors=len(summary['errors']), input_preserved=summary['input_preserved'],
            candidate_path=candidate_frame_summary['candidate_path']))
    for item in ledger:
        if item['candidate'] and item['role'] == 'DECODE' and item['method'] == 'CUDA_EVENT':
            accepted.append({**item, 'disposition': 'deferred_unused_role_measurement_family',
                'duration_models': [], 'count_models': [],
                'reason': 'The reviewed original observed path has zero DECODE CUDA_EVENT queries.'})
    accepted.sort(key=lambda r: (r['role'], r['method'], r['row_index'], r['operator']))
    if len(accepted) != 169 or sum(r['disposition'] == 'consumed_duration_and_required_count' for r in accepted) != 101:
        raise ValueError('The complete frozen candidate ledger has an incorrect disposition')
    for fit in fits:
        if fit['model_name'].endswith('_kernel_count'):
            root = next(row for row in fits if row['role'] == fit['role'] and row['method'] == fit['method'] and row['model_name'] == fit['model_name'].removesuffix('_kernel_count'))
            if root['measurement_identity'] != fit['measurement_identity'] or root['consumed_indices'] != fit['consumed_indices'] or root['layer_identity'] != fit['layer_identity']:
                raise ValueError('Paired duration/count source or selected contract identities differ')
            if [r['features'] for r in root['exact_lookup']] != [r['features'] for r in fit['exact_lookup']]:
                raise ValueError('Paired duration/count exact feature keys differ')
    save(EVIDENCE / 'accepted_observation_dispositions.json', accepted)
    save(EVIDENCE / 'frozen_inputs_verification.json', frozen)
    save(EVIDENCE / 'fit_index.json', [dict(role=f['role'], method=f['method'], model_name=f['model_name'],
        hash=f['model_hash'], target=f['target_col'], consumed_indices=f['consumed_indices'],
        consumed_num_tokens=f['consumed_num_tokens'], cache_file=f['cache_file'],
        precision=f['precision'], layer_identity=f['layer_identity'],
        measurement_identity_sha256=hashlib.sha256(json.dumps(f['measurement_identity'], sort_keys=True).encode()).hexdigest()) for f in fits])
    for target in SCRATCH.iterdir():
        if target.is_file() and target.name.startswith(('query', 'queries', 'width_readiness', 'cache_replay')):
            shutil.copy2(target, EVIDENCE / target.name)
    queries = json.loads((SCRATCH / 'queries.json').read_text())
    readiness = json.loads((SCRATCH / 'query_summary.json').read_text())
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        execution_head_at_retention=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        candidates=169, current_family_candidates=101, consumed=101, dropped=0,
        deferred_unused_decode_cuda_event=68, original_excluded_observations=95,
        initial_duration_fits=33, initial_count_fits=22,
        exact_candidate_rows_and_tokens_verified=True, paired_source_and_typed_identities_verified=True,
        families=families, queries=readiness,
        optional_embedding_queries=sum(q['operator']=='emb' for q in queries),
        non_embedding_rejections=sum(q['status']=='FAIL' and q['operator']!='emb' for q in queries),
        isolated_cache_bytes=sum(p.stat().st_size for p in SCRATCH.glob('*/cache/*.pkl')),
        all_original_and_candidate_hashes_unchanged=True,
        no_core_edits=True, no_gpu=True, publication=False, routing_switch=False,
        full_fidelity=False, full_manager_initialization=False, shared_docs_edited=False,
        staged=False, committed=False)
    save(EVIDENCE / 'integration_summary.json', summary)
    (EVIDENCE / 'shell_wrapper_error.txt').write_text('zsh:236: read-only variable: status\n')
    save(EVIDENCE / 'command_outcomes.json', [
        dict(command='consume_l2.py --role PREFILL --method CUDA_EVENT', python_exit='not captured',
            shell_wrapper_exit=1, explanation='Trainer reached its normal final summary; the subsequent shell status=$? assignment failed because zsh reserves status. No fit rerun was performed.'),
        dict(command='consume_l2.py --role PREFILL --method KERNEL_ONLY', python_exit=0, shell_wrapper_exit=0),
        dict(command='consume_l2.py --role DECODE --method KERNEL_ONLY', python_exit=0, shell_wrapper_exit=0),
        dict(command='query_l2.py', python_exit=0, shell_wrapper_exit=0)])
    print(json.dumps({k:summary[k] for k in ['candidates','consumed','dropped','deferred_unused_decode_cuda_event','initial_duration_fits','initial_count_fits','non_embedding_rejections','isolated_cache_bytes']}, indent=2))

if __name__ == '__main__':
    main()

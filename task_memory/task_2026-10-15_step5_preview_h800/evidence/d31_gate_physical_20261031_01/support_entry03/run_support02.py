"""Consume reviewed candidate models once and retain every support group transition."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031')
COMMIT = 'cabcff41ad79be34adff4e971288e26a717f5b36'
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
OLD = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01')
WIDTH64 = Path('/data/ycfeng/tmp/d31_h20064_width64_20261031_01/affected_support01')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def rows(path):
    with gzip.open(path, 'rt') as stream:
        for index, line in enumerate(stream):
            yield json.loads(line), str(path), index


def geometry(row):
    return {k: v for k, v in row.items() if k not in {'supported', 'reason', 'model_hash', 'native_binding'}}


def width64(row):
    return row['role'] == 'DECODE' and row['method'] == 'KERNEL_ONLY' and row['gathered_physical_rows'] == 64


def previous_rows(case):
    previous = OLD / case / 'support01' / 'queries.jsonl.gz'
    replacement = iter(rows(WIDTH64 / 'queries.jsonl.gz')) if case == 'h200_64' else None
    for row, path, index in rows(previous):
        if replacement is not None and width64(row):
            selected = next(replacement)
            assert geometry(row) == geometry(selected[0]), 'Previous width64 replacement geometry differs'
            yield selected
        else:
            yield row, path, index
    if replacement is not None:
        assert next(replacement, None) is None, 'Unconsumed previous width64 query'


def group_identity(row):
    return dict(role=row['role'], moe_input_id=row['moe_input_id'], graph_modes=row['graph_modes'],
                gathered_physical_rows=row['gathered_physical_rows'], forwards=row['forwards'])


def query_identity(row):
    names = ('method', 'moe_layer_ids', 'scope', 'source_lane', 'ep_rank', 'operator',
             'source_physical_rows', 'source_live_rows', 'gating_context', 'ordered_local_counts', 'all_dummy')
    return {name: row[name] for name in names}


def transitions(case, output, current):
    group_path = output / 'group_transitions.jsonl.gz'
    group_counts, query_counts = Counter(), Counter()
    unique = set()
    active = None
    def finish(stream):
        nonlocal active
        if active is None:
            return
        marker = json.dumps(active['identity'], sort_keys=True)
        assert marker not in unique, 'A support group is repeated'
        unique.add(marker)
        active['previous_complete'] = not active['previous_failures']
        active['candidate_complete'] = not active['candidate_failures']
        group_counts[active['previous_complete'], active['candidate_complete']] += 1
        stream.write(json.dumps(active, separators=(',', ':')) + '\n')
    with gzip.open(group_path, 'xt') as stream:
        for previous, candidate in zip_longest(previous_rows(case), rows(current / 'queries.jsonl.gz')):
            assert previous is not None and candidate is not None, 'Source query inventory length changed'
            before, previous_path, previous_index = previous
            after, candidate_path, candidate_index = candidate
            assert geometry(before) == geometry(after), 'Candidate changed recorded source geometry'
            identity = group_identity(after)
            if active is None or identity != active['identity']:
                finish(stream)
                active = dict(identity=identity, queries=0,
                    previous_queries=dict(path=previous_path, first_row=previous_index),
                    candidate_queries=dict(path=candidate_path, first_row=candidate_index),
                    previous_failures=[], candidate_failures=[])
            assert active['previous_queries']['path'] == previous_path
            assert previous_index == active['previous_queries']['first_row'] + active['queries']
            assert candidate_index == active['candidate_queries']['first_row'] + active['queries']
            active['queries'] += 1
            query_counts[before['supported'], after['supported']] += 1
            for key, row in (('previous_failures', before), ('candidate_failures', after)):
                if not row['supported']:
                    active[key].append(dict(identity=query_identity(row), reason=row['reason'],
                                           native_binding=row.get('native_binding'), model_hash=row.get('model_hash')))
        finish(stream)
    result = read(current / 'coverage_summary.json')
    assert sum(query_counts.values()) == result['queries']
    assert sum(count for (before, after), count in query_counts.items() if after) == result['supported_queries']
    assert sum(count for (before, after), count in group_counts.items() if after) == result['complete_input_modes']
    original = read(OLD / case / 'support01' / 'coverage_summary.json')
    expected_previous_supported = original['supported_queries']
    expected_previous_complete = original['complete_input_modes']
    if case == 'h200_64':
        previous_width = read(WIDTH64 / 'coverage_summary.json')
        expected_previous_supported = previous_width['combined_supported_queries']
        expected_previous_complete = previous_width['combined_complete_input_modes']
    assert sum(count for (before, after), count in query_counts.items() if before) == expected_previous_supported
    assert sum(count for (before, after), count in group_counts.items() if before) == expected_previous_complete
    report = dict(status='PASS', purpose='SAVED_QUERY_AND_COMPLETE_GROUP_TRANSITIONS', case=case,
        queries=result['queries'], input_modes=sum(group_counts.values()), previous_supported_queries=expected_previous_supported,
        candidate_supported_queries=result['supported_queries'], previous_complete_groups=expected_previous_complete,
        candidate_complete_groups=result['complete_input_modes'],
        query_transitions=[dict(previous_supported=a, candidate_supported=b, queries=n) for (a,b),n in sorted(query_counts.items())],
        group_transitions=[dict(previous_complete=a, candidate_complete=b, groups=n) for (a,b),n in sorted(group_counts.items())],
        complete_group_identities=str(group_path), complete_group_identities_sha256=digest(group_path),
        original_summary_sha256=digest(OLD / case / 'support01' / 'coverage_summary.json'),
        candidate_summary_sha256=digest(current / 'coverage_summary.json'), support_queries_repeated=False,
        canonical_position_schedule_coverage=False, routing_admission=False, price_publication=False)
    (output / 'transition_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main(case):
    assert case in ('h200_32', 'h200_64')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip() == COMMIT
    assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'],cwd=REPO,text=True).strip()
    output = ROOT / 'support02' / case
    output.mkdir(parents=True, exist_ok=False)
    index = output / 'model_index'
    index.mkdir()
    parts, sources = [], []
    for role, method in (('prefill','CUDA_EVENT'),('prefill','KERNEL_ONLY'),('decode','KERNEL_ONLY')):
        directory = ROOT / 'models01' / case / role / method
        summary_path = directory / 'summary.json'
        review_path = ROOT / 'numerical_review02' / f'{case}_{role}_{method.lower()}_review.json'
        review = read(review_path)
        summary = read(summary_path)
        assert review['status'] == 'PASS' and summary['status'] == 'COMPLETE'
        assert review['candidate_commit'] == COMMIT and digest(summary_path) == review['candidate_summary_sha256']
        for part in summary['partitions']:
            parts.append(part)
            if not part['fitted']:
                continue
            source = directory / method / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
            destination = index / method / 'cache' / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            assert not destination.exists()
            destination.symlink_to(source.resolve())
            sources.append(dict(path=str(source), sha256=digest(source), copy=str(destination),
                                role=role, method=method, operator=part['operator'], model_hash=part['model_hash'],
                                reviewed_summary_sha256=digest(summary_path), review_sha256=digest(review_path)))
    (index / 'summary.json').write_text(json.dumps(dict(partitions=parts), indent=2) + '\n')
    (output / 'model_sources.json').write_text(json.dumps(dict(models=sources, partitions=len(parts),
        candidate_commit=COMMIT, model_fitting_executed=False, heldout_rows_promoted=False), indent=2) + '\n')
    inventory = Path('/data/ycfeng/tmp/d31_inventory_20261030') / f'{case}_source02'
    current = output / 'coverage01'
    command = ['timeout','7200s',PYTHON,'-u','-B',str(ROOT/'coverage_entry02.py'),
               '--inventory-dir',str(inventory),'--analysis-dir',str(index),'--cache-root',str(index),
               '--output-dir',str(current)]
    state = dict(status='RUNNING', pid=os.getpid(), case=case, candidate_commit=COMMIT,
                 started_at_utc=datetime.now(timezone.utc).isoformat(), command=command, cwd=str(REPO),
                 python=PYTHON, original_models_refitted=False, canonical_position_schedule_coverage=False,
                 entry_sha256=digest(ROOT/'coverage_entry02.py'), wrapper_sha256=digest(Path(__file__)))
    state_path = output / 'state01.json'
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    env = dict(os.environ, PYTHONPATH=str(REPO), TMPDIR='/data/ycfeng/tmp',
               PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (output / 'coverage01.log').open('x') as log:
        child = subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        state['child_pid'] = child.pid
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        exit_code = child.wait()
    state.update(exit_code=exit_code, finished_at_utc=datetime.now(timezone.utc).isoformat())
    if exit_code != 0:
        state['status'] = 'FAILED'
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        raise RuntimeError(f'Original support command failed; inspect {output / "coverage01.log"}')
    result = read(current / 'coverage_summary.json')
    transition = transitions(case, output, current)
    for source in sources:
        assert digest(Path(source['path'])) == source['sha256'], 'A selected model changed during support'
    state.update(status='COMPLETE', support_status=result['status'], queries=result['queries'],
                 supported_queries=result['supported_queries'], complete_input_modes=result['complete_input_modes'],
                 transitions=transition['group_transitions'], finished_at_utc=datetime.now(timezone.utc).isoformat())
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 2
    main(sys.argv[1])

"""Recheck only the measured width64 replacement using the existing runtime selector."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig, global_vars
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.types import ClusterType
from tests.integration.step5_pd.frontier_workload import DEVICES, MODEL
from tests.integration.step5_pd.moe_curve_coverage import CurveCoveragePredictor, input_queries, load_models

ROOT = Path(__file__).resolve().parent
OLD = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64')
INVENTORY = Path('/data/ycfeng/tmp/d31_inventory_20261030/h200_64_source02')
RUN_ID = 'item2b_h20064_decode_width64_20261031_01'
NEW = ROOT / 'results' / RUN_ID / 'analysis01'
OUT = ROOT / 'affected_support01'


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
        for line in stream:
            yield json.loads(line)


def affected(part):
    return (part['method'] == 'KERNEL_ONLY' and part['gathered_physical_rows'] == 64
            and json.loads(part['measurement_identity']['selected_native_metadata'])['prediction_cluster_type'] == 'decode')


def key(row):
    return (row['role'], row['method'], row['moe_layer_ids'], row['gathered_physical_rows'], row['scope'])


def demand(row):
    return (key(row), row['operator'], row['source_physical_rows'], row['source_live_rows'],
            row['gating_context'], tuple(row['ordered_local_counts'] or ()), row['all_dummy'])


def geometry(row):
    return json.dumps({k: v for k, v in row.items()
                       if k not in {'supported', 'reason', 'model_hash', 'native_binding'}}, sort_keys=True)


def main():
    collection = read(NEW.parent / 'collection.json')
    assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0
    assert collection['job_name'] == 'exp-1031-180029-144035'
    original = read(OLD / 'model_index/summary.json')['partitions']
    replacements = read(NEW / 'summary.json')['partitions']
    removed = [p for p in original if affected(p)]
    retained = [p for p in original if not affected(p)]
    assert len(removed) == len(replacements) == 7
    assert all(p['method'] == 'KERNEL_ONLY' and p['gathered_physical_rows'] == 64 for p in replacements)
    assert all(affected(p) for p in replacements if p['fitted'])
    partition = lambda p: (p['method'], p['operator'], p['moe_layer_ids'], p['gathered_physical_rows'])
    assert {partition(p) for p in removed} == {partition(p) for p in replacements}
    assert not {p['model_hash'] for p in removed} & {p.get('model_hash') for p in replacements}
    OUT.mkdir(exist_ok=False)
    index = OUT / 'model_index'
    sources = []
    for parts, base in ((retained, OLD / 'model_index'), (replacements, NEW)):
        for part in parts:
            if not part['fitted']:
                continue
            source = base / part['method'] / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
            target = index / part['method'] / 'cache' / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source.resolve())
            sources.append({'path': str(source.resolve()), 'sha256': digest(source),
                            'replacement': base == NEW, 'model_hash': part['model_hash']})
    selected = {'partitions': retained + replacements}
    (index / 'summary.json').write_text(json.dumps(selected, indent=2) + '\n')
    model_sources = dict(retained_partitions=len(retained), replaced_partitions=len(removed),
                         new_partitions=len(replacements), models=sources, models_refitted=False,
                         heldout_rows_promoted=False, price_publication=False, routing_switch=False,
                         old_summary_sha256=digest(OLD / 'model_index/summary.json'),
                         new_summary_sha256=digest(NEW / 'summary.json'))
    (OUT / 'model_sources.json').write_text(json.dumps(model_sources, indent=2) + '\n')

    inventory = read(INVENTORY / 'inventory_summary.json')
    assert inventory['status'] == 'PASS' and inventory['actual_pricing_policy'] == 'balanced'
    engine = read(Path('tests/integration/step5_pd/canonical_run_h200.json'))['engine']
    options = read(Path(inventory['predictor_options']))
    device, network = DEVICES['H200']
    replica = ReplicaConfig(model_name=MODEL, device=device, network_device=network,
        attn_tensor_parallel_size=8, attn_dp=4, moe_tensor_parallel_size=1,
        moe_expert_parallel_size=32, moe_routing_distribution_type='position_cyclic',
        moe_all2all_backend='allgather_reducescatter')
    global_vars.SYS_ARCH = 'pd-disaggregation'
    global_vars.DECODE_CUDA_GRAPH_MODE = engine['compilation_config']['cudagraph_mode'].lower()
    global_vars.USE_CUDA_GRAPH = False
    config = RandomForrestExecutionTimePredictorConfig(**options)
    manager = ExecutionTimePredictionModelManager({}, MetricsConfig(
        cache_dir=str(OUT / 'registry'), output_dir=str(OUT), write_metrics=False))
    admitted = load_models(selected, index, manager)
    predictor = CurveCoveragePredictor(replica, ClusterType.DECODE, config, manager)
    uses = Counter((r['input_index'], tuple(r['graph_modes'])) for r in rows(INVENTORY / 'source_forwards.jsonl.gz')
                   if r['role'] == 'DECODE')
    items = read_routing_profile_inputs(OLD / 'support01/decode_inputs.json')
    old_queries = (r for r in rows(OLD / 'support01/queries.jsonl.gz')
                   if r['role'] == 'DECODE' and r['method'] == 'KERNEL_ONLY' and r['gathered_physical_rows'] == 64)
    counts = Counter()
    transitions = Counter()
    missing = {}
    old_complete = new_complete = groups = old_supported = old_total = 0
    with gzip.open(OUT / 'queries.jsonl.gz', 'xt') as stream:
        for number, item in enumerate(items):
            if item.gathered_physical_rows != 64:
                continue
            modes = [(mode, n) for (i, mode), n in uses.items() if i == number]
            assert modes
            for mode, n in modes:
                method = predictor.method_for_modes(mode)
                assert method.value == 'KERNEL_ONLY'
                old_ok = new_ok = True
                for row in input_queries(predictor, item, method):
                    row.update(forwards=n, graph_modes=list(mode))
                    previous = next(old_queries)
                    assert geometry(row) == geometry(previous), (row, previous)
                    old_total += 1
                    old_supported += previous['supported']
                    old_ok &= previous['supported']
                    new_ok &= row['supported']
                    counts[key(row), row['supported']] += 1
                    transitions[previous['supported'], row['supported']] += 1
                    if not row['supported']:
                        missing.setdefault(demand(row), row)
                    stream.write(json.dumps(row, separators=(',', ':')) + '\n')
                groups += 1
                old_complete += old_ok
                new_complete += new_ok
                if groups % 100 == 0:
                    print('WIDTH64_GROUPS', groups, 'QUERIES', old_total, flush=True)
    assert next(old_queries, None) is None
    with gzip.open(OUT / 'missing_queries.jsonl.gz', 'xt') as stream:
        for row in missing.values():
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')
    prior = read(OLD / 'support01/coverage_summary.json')
    width_parts = [p for p in prior['partitions'] if p['role'] == 'DECODE'
                   and p['method'] == 'KERNEL_ONLY' and p['gathered_physical_rows'] == 64]
    assert old_total == sum(p['supported'] + p['missing'] for p in width_parts)
    assert old_supported == sum(p['supported'] for p in width_parts)
    total = sum(counts.values())
    supported = sum(n for (k, ok), n in counts.items() if ok)
    summary = dict(analysis_state='COMPLETE', status='PASS' if not missing else 'INSUFFICIENT_EVIDENCE',
        purpose='BALANCED_SCHEDULE_WIDTH64_SOURCE_SUPPORT_ONLY', case='h200_64',
        finished_at_utc=datetime.now(timezone.utc).isoformat(), admitted_models=admitted,
        queries=total, supported_queries=supported, missing_unique_queries=len(missing),
        input_modes=groups, complete_input_modes=new_complete, old_complete_input_modes=old_complete,
        old_supported_queries=old_supported, unchanged_queries=prior['queries']-old_total,
        combined_supported_queries=prior['supported_queries']-old_supported+supported,
        combined_queries=prior['queries'],
        combined_complete_input_modes=prior['complete_input_modes']-old_complete+new_complete,
        unchanged_evidence=str(OLD / 'support01/coverage_summary.json'),
        unchanged_evidence_sha256=digest(OLD / 'support01/coverage_summary.json'),
        transitions=[dict(old_supported=a, new_supported=b, queries=n) for (a,b),n in sorted(transitions.items())],
        partitions=[dict(role=k[0], method=k[1], moe_layer_ids=k[2], gathered_physical_rows=k[3],
                         scope=k[4], supported=counts[k,True], missing=counts[k,False])
                    for k in sorted({k for k,ok in counts})],
        canonical_position_schedule_coverage=False, dispatch_scope_validation=False,
        price_publication=False, models_refitted=False)
    (OUT / 'coverage_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in {'admitted_models','partitions'}}, indent=2))


if __name__ == '__main__':
    main()

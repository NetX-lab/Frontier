"""Review saved support and trace removed source keys to complete-frame exclusions."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import pickle
import sys

from run_support02 import ROOT, OLD, WIDTH64, previous_rows, rows, geometry, group_identity, query_identity, read

EXPECTED = {'h200_32': (151578, 151142, 150925, 3348),
            'h200_64': (292824, 291029, 289871, 2432)}
INPUTS = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def load_model(receipt, loaded):
    path = Path(receipt['path'])
    if path not in loaded:
        assert digest(path) == receipt['sha256']
        with path.open('rb') as stream:
            model = pickle.load(stream)
        assert model._frontier_model_hash == receipt['model_hash']
        loaded[path] = model
    return loaded[path]


def main(case):
    output = ROOT / 'saved_support_review03' / case
    output.mkdir(parents=True, exist_ok=False)
    base = ROOT / 'support02' / case
    state, summary, transition = [read(p) for p in
        (base / 'state01.json', base / 'coverage01' / 'coverage_summary.json', base / 'transition_summary.json')]
    queries, previous_supported, candidate_supported, complete = EXPECTED[case]
    assert state['status'] == 'COMPLETE' and state['exit_code'] == 0 and transition['status'] == 'PASS'
    assert state['queries'] == summary['queries'] == transition['queries'] == queries
    assert state['supported_queries'] == summary['supported_queries'] == candidate_supported
    assert transition['previous_supported_queries'] == previous_supported
    assert transition['previous_complete_groups'] == summary['complete_input_modes'] == complete
    sources = read(base / 'model_sources.json')
    assert sources['model_fitting_executed'] is False and sources['heldout_rows_promoted'] is False
    source_keys = {(r['method'], r['operator'], r['model_hash']): r for r in sources['models']}
    assert len(source_keys) == len(sources['models'])
    for source in sources['models']:
        assert digest(source['path']) == source['sha256']
        assert Path(source['copy']).resolve() == Path(source['path']).resolve()
    old_models = read(OLD / case / 'support01' / 'coverage_summary.json')['admitted_models']
    if case == 'h200_64':
        old_models += read(WIDTH64 / 'coverage_summary.json')['admitted_models']
    old_index = {(r['method'], r['operator'], r['model_hash']): r for r in old_models}
    new_models = summary['admitted_models']
    current_index = {(r['method'], r['operator'], r['model_hash']): r for r in new_models}
    assert set(current_index) == set(source_keys)
    export = {}
    for role, method, name in (('PREFILL', 'CUDA_EVENT', 'moe.csv.receipt.json'),
                               ('PREFILL', 'KERNEL_ONLY', 'moe_kernel_only.csv.receipt.json'),
                               ('DECODE', 'KERNEL_ONLY', 'moe_kernel_only.csv.receipt.json')):
        p = INPUTS / case / role.lower() / name
        value = read(p)
        assert value['status'] == 'EXPORTED_FIELDS_VERIFIED' and value['heldout_rows_promoted'] == 0
        export[role, method] = (p, {tuple(k) for k in value['retained_physical_cells']})
    loaded, regression_checks = {}, {}
    support_transitions, changes_by_operator, reasons = Counter(), Counter(), Counter()
    groups, missing, selected_models = {}, {}, set()
    native_changes = Counter()
    missing_output = output / 'missing_queries.jsonl.gz'
    with gzip.open(missing_output, 'xt') as stream:
        count = 0
        for before_item, after_item in zip_longest(previous_rows(case), rows(base / 'coverage01' / 'queries.jsonl.gz')):
            assert before_item is not None and after_item is not None
            before, _, _ = before_item
            after, _, _ = after_item
            assert geometry(before) == geometry(after)
            count += 1
            a, b = bool(before['supported']), bool(after['supported'])
            support_transitions[a, b] += 1
            if before.get('native_binding') != after.get('native_binding'):
                native_changes[after['operator']] += 1
                assert not a
            if after.get('model_hash'):
                key = after['method'], after['operator'], after['model_hash']
                assert key in source_keys
                selected_models.add(key)
            identity = group_identity(after)
            marker = canonical(identity)
            group = groups.setdefault(marker, dict(identity=identity, queries=0, before_missing=0, after_missing=0))
            group['queries'] += 1
            group['before_missing'] += not a
            group['after_missing'] += not b
            if a != b:
                changes_by_operator[after['role'], after['method'], after['operator'], a, b] += 1
            if a and not b:
                assert after['operator'] in {'moe_gating_routing_topk', 'moe_input_quantize'}
                key = (after['role'], after['method'], after['operator'], after['moe_layer_ids'],
                       after['gathered_physical_rows'], after['source_physical_rows'], after['source_live_rows'],
                       before['model_hash'], after['reason'])
                if key not in regression_checks:
                    old_receipt = old_index[after['method'], after['operator'], before['model_hash']]
                    old_model = load_model(old_receipt, loaded)
                    feature_key = float(after['source_physical_rows']), float(after['source_live_rows'])
                    assert old_model._frontier_feature_names == ['num_tokens', 'live_routing_token_count']
                    assert feature_key in old_model._frontier_exact_lookup
                    selected = [r for r in new_models if r['method'] == after['method']
                        and r['operator'] == after['operator']
                        and r['selected_native_metadata']['prediction_cluster_type'] == after['role'].lower()
                        and r['selected_native_metadata']['moe_layer_ids'] == after['moe_layer_ids']
                        and r['selected_native_metadata']['gathered_physical_rows'] == after['gathered_physical_rows']
                        and r['selected_native_metadata']['native_binding'] == after['native_binding']]
                    assert len(selected) <= 1
                    if selected:
                        model = load_model(selected[0], loaded)
                        assert model._frontier_feature_names == old_model._frontier_feature_names
                        assert feature_key not in model._frontier_exact_lookup
                        assert after['reason'] == 'MoE source-local curve requires an exact physical/live measured key'
                    else:
                        assert after['reason'] == 'missing_paired_source_operator'
                    receipt_path, retained = export[after['role'], after['method']]
                    physical_cells = set()
                    for physical in old_model._frontier_moe_physical_rows:
                        item = json.loads(physical['routing_input'])
                        lane = int(physical['moe_source_lane_id'])
                        source = item['source_frames'][lane]
                        if (float(physical['num_tokens']), float(sum(source['query_lens']))) != feature_key:
                            continue
                        cell = (after['method'], item['moe_input_id'], after['moe_layer_ids'], 'source_local', lane, None)
                        physical_cells.add(cell)
                    assert physical_cells and not physical_cells & retained, 'An allegedly removed key retains an original qualified frame'
                    regression_checks[key] = dict(role=after['role'], method=after['method'], operator=after['operator'],
                        moe_layer_ids=after['moe_layer_ids'], gathered_physical_rows=after['gathered_physical_rows'],
                        feature_key=feature_key, reason=after['reason'], original_model=old_receipt['path'],
                        original_model_hash=before['model_hash'], original_model_sha256=old_receipt['sha256'],
                        candidate_model=selected[0]['path'] if selected else None,
                        candidate_model_hash=selected[0]['model_hash'] if selected else None,
                        unchanged_non_gate_features=True, original_exact_key_present=True,
                        candidate_exact_key_present=False, export_receipt=str(receipt_path),
                        export_receipt_sha256=digest(receipt_path), excluded_original_frames=sorted(physical_cells, key=canonical),
                        retained_original_matching_frames=0, queries=0)
                regression_checks[key]['queries'] += 1
            if not b:
                reasons[after['role'], after['method'], after['operator'], after['reason']] += 1
                demand = {k: after[k] for k in ('role', 'method', 'operator', 'moe_layer_ids', 'gathered_physical_rows',
                    'scope', 'source_physical_rows', 'source_live_rows', 'gating_context', 'ordered_local_counts', 'all_dummy')}
                m = canonical(demand)
                value = missing.setdefault(m, dict(key=demand, reason=after['reason'], queries=0, input_ids=set()))
                value['queries'] += 1
                value['input_ids'].add(after['moe_input_id'])
                stream.write(json.dumps(after, separators=(',', ':')) + '\n')
    assert count == queries
    assert sum(n for (a, b), n in support_transitions.items() if a) == previous_supported
    assert sum(n for (a, b), n in support_transitions.items() if b) == candidate_supported
    assert len(missing) == summary['missing_unique_queries']
    group_transitions, retained_groups = Counter(), set()
    for saved, _, _ in rows(base / 'group_transitions.jsonl.gz'):
        marker = canonical(saved['identity'])
        assert marker not in retained_groups
        retained_groups.add(marker)
        value = groups[marker]
        assert saved['queries'] == value['queries']
        assert len(saved['previous_failures']) == value['before_missing']
        assert len(saved['candidate_failures']) == value['after_missing']
        assert saved['previous_complete'] == (value['before_missing'] == 0)
        assert saved['candidate_complete'] == (value['after_missing'] == 0)
        group_transitions[saved['previous_complete'], saved['candidate_complete']] += 1
    assert retained_groups == set(groups)
    assert sum(n for (a, b), n in group_transitions.items() if a) == complete
    assert sum(n for (a, b), n in group_transitions.items() if b) == complete
    assert group_transitions[True, False] == group_transitions[False, True] == 0
    expected_queries = [dict(previous_supported=a, candidate_supported=b, queries=n) for (a, b), n in sorted(support_transitions.items())]
    expected_groups = [dict(previous_complete=a, candidate_complete=b, groups=n) for (a, b), n in sorted(group_transitions.items())]
    assert expected_queries == transition['query_transitions'] and expected_groups == transition['group_transitions']
    missing_keys = [dict(key=r['key'], reason=r['reason'], queries=r['queries'], input_ids=sorted(r['input_ids'])) for r in missing.values()]
    (output / 'missing_keys.json').write_text(json.dumps(missing_keys, indent=2) + '\n')
    (output / 'source_key_exclusions.json').write_text(json.dumps(list(regression_checks.values()), indent=2) + '\n')
    report = dict(status='PASS', purpose='SAVED_SUPPORT_GEOMETRY_SOURCE_AND_COMPLETE_GROUP_REVIEW', case=case,
        finished_at_utc=datetime.now(timezone.utc).isoformat(), reviewer='Current Codex session; no external reviewer claimed',
        queries=queries, unchanged_query_geometry=count, previous_supported_queries=previous_supported,
        candidate_supported_queries=candidate_supported, input_groups=len(groups), previous_complete_groups=complete,
        candidate_complete_groups=complete, query_transitions=expected_queries, group_transitions=expected_groups,
        selected_reviewed_models=len(selected_models), source_models_verified=len(source_keys),
        changed_query_outcomes=[dict(role=r, method=m, operator=o, previous_supported=a, candidate_supported=b, queries=n)
            for (r, m, o, a, b), n in changes_by_operator.items()],
        source_key_exclusion_checks=len(regression_checks), explained_supported_to_missing_queries=sum(r['queries'] for r in regression_checks.values()),
        missing_queries=queries-candidate_supported, unique_missing_keys=len(missing_keys), native_binding_changes=dict(native_changes),
        missing_reasons=[dict(role=r, method=m, operator=o, reason=reason, queries=n) for (r, m, o, reason), n in reasons.items()],
        source_state_sha256=digest(base / 'state01.json'), source_summary_sha256=digest(base / 'coverage01' / 'coverage_summary.json'),
        source_transitions_sha256=digest(base / 'transition_summary.json'), source_models_sha256=digest(base / 'model_sources.json'),
        model_fitting_executed=False, predictor_queries_executed=False, original_width64_replacement_preserved=case=='h200_64',
        canonical_position_schedule_coverage=False, routing_admission=False, price_publication=False,
        verdict='Complete groups unchanged; measured source coverage remains incomplete',
        next_action='Finish exact-config initialization and inspect actual position-priced schedule demands without changing admission')
    (output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('case', 'status', 'queries', 'candidate_supported_queries',
        'candidate_complete_groups', 'source_key_exclusion_checks', 'explained_supported_to_missing_queries', 'unique_missing_keys')}, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])

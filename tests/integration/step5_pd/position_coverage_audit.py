"""Audit one terminal observer run's exercised position-priced MoE coverage.

Invoke this file directly with the frozen observer tree on PYTHONPATH. Reads
terminal records and trusted persisted cache artifacts; writes only the chosen
output directory. Never fits, predicts, simulates, or reads profiling CSVs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
import sys
import frontier
from pathlib import Path

from position_coverage_support import (ModelInventory, canonical, get_moe_gating_base_model_name,
    parse_inputs, predictor_for, role_name, semantic_demands, semantic_key, sha256)

LIMITS = [
    "Coverage is limited to this case's frozen workload/configuration and exercised schedule; it does not cover other schedules or cases.",
    "Not-reached historical keys are not executed successes; existing measured support is neither revoked nor re-proved here.",
    "H64 active heldout topk remains an evaluation-quality rejection, not an additional runtime coverage gate.",
    "Unmeasured active physical/live 1/1 keys remain unsupported and block only when actually required; idle 1/0 prices cannot substitute.",
    "cost.exact_lookup=false alone is not a coverage failure; successful active count-domain predictions are allowed by the frozen runtime guards.",
    "Request metrics are diagnostic. This audit does not close clean G/E, routing agreement, price publication, or ticket10.",
    "Successful deduplicated queries prove shared support, not a per-group call ledger. Constructor cache deserialization is read-only; no fit or new prediction is performed.",
]
# Observer attempt -> its runtime directory; the attempt's receipts carry the attempt as suffix.
ATTEMPT_RUNTIME = {'05': 'runtime01', '06': 'runtime02'}


def read_json(path, errors, default=None):
    try:
        opener = gzip.open if str(path).endswith('.gz') else open
        with opener(path, 'rt') as stream:
            return json.load(stream)
    except Exception as exc:
        errors.append(dict(path=str(path), error=f'{type(exc).__name__}: {exc}'))
        return default


def read_rows(path, errors):
    rows = []
    try:
        opener = gzip.open if str(path).endswith('.gz') else open
        with opener(path, 'rt') as stream:
            for line in stream:
                rows.append(json.loads(line))
    except Exception as exc:
        errors.append(dict(path=str(path), retained_rows=len(rows), error=f'{type(exc).__name__}: {exc}'))
    return rows


def historical_key(row):
    return (row['case'], row['role'], row['method'], get_moe_gating_base_model_name(row['operator']),
            row['group'], row['gathered'], tuple(row['physical_live']), row['all_dummy'])


def demand_historical_key(case, demand):
    return (case, demand['role'], demand['method'], demand['base_operator'], demand['moe_layer_ids'],
            demand['gathered_width'], (demand['source_physical_rows'], demand['source_live_rows']), demand['all_dummy'])


def retained_query_key(case, row, forwards, inputs):
    """Recover local live rows from the frame, never position.source_live_rows."""
    position = row.get('position_call') or {}
    selected = row.get('selected_native_metadata') or {}
    forward = forwards.get((row.get('role'), position.get('forward_group_id')))
    if forward is None or 'source_lane' not in position or 'moe_layer_ids' not in selected:
        return None
    frame = inputs[row['role']][forward['input_index']].source_frames[position['source_lane']]
    return (case, row['role'], row['method'], get_moe_gating_base_model_name(row['operator']),
            selected['moe_layer_ids'], row['gathered_width'], (frame.physical_rows, frame.live_rows), row['all_dummy'])


def numeric_cost_errors(row):
    errors = []
    cost = row.get('cost') or {}
    duration = row.get('duration_ms')
    if not isinstance(duration, (float, int)) or not math.isfinite(duration) or duration <= 0:
        errors.append('query duration is not finite and positive')
    if duration != cost.get('duration_ms'):
        errors.append('query duration differs from cost')
    count = cost.get('kernel_count')
    if count is not None and (not isinstance(count, (int, float)) or not math.isfinite(count)
                             or count <= 0 or count != int(count)):
        errors.append('kernel count is not positive and integral')
    if row.get('gathered_width') is not None and count is None:
        errors.append('position operator has no actual kernel count')
    return errors


def cache_changes(before, cache):
    after = {path.name: sha256(path) for path in sorted(cache.glob('*.pkl'))}
    return dict(before_files=len(before), after_files=len(after),
        unchanged=sum(after.get(name) == marker for name, marker in before.items()),
        changed=[dict(name=name, before_sha256=before[name], after_sha256=after[name],
            interpretation='Persisted duration rewrite after a warm MoE pair load is known serialization behavior; byte change alone is not evidence of a fit.'
            if name.startswith('moe_') and not name.rsplit('_', 1)[0].endswith('_kernel_count') else
            'Byte change reported independently of fit/load reconciliation.')
            for name in sorted(before.keys() & after.keys()) if before[name] != after[name]],
        added=[dict(name=name, sha256=after[name]) for name in sorted(after.keys() - before.keys())],
        removed=sorted(before.keys() - after.keys()), fits_inferred_from_rewrites=False)


def check_requests(runtime):
    files = sorted((runtime / 'metrics').rglob('request_metrics.csv'))
    result = dict(expected_requests=128, expected_ids=[0, 127], input_tokens_each=6144, output_tokens_each=1024,
                  expected_input_total=786432, expected_output_total=131072, files=list(map(str, files)), verified=False)
    if len(files) != 1:
        result['error'] = 'Expected exactly one request_metrics.csv'
        return result
    try:
        with files[0].open() as stream:
            rows = list(csv.DictReader(stream))
        ids = [int(row['Request Id']) for row in rows]
        bad = [dict(request_id=int(row['Request Id']), input=row['request_num_prefill_tokens'],
                    output=row['request_num_decode_tokens']) for row in rows
               if int(row['request_num_prefill_tokens']) != 6144 or int(row['request_num_decode_tokens']) != 1024]
        result.update(actual_requests=len(rows), bad_tokens=bad, missing_ids=sorted(set(range(128)) - set(ids)),
                      unexpected_ids=sorted(set(ids) - set(range(128))), duplicate_ids=len(ids) - len(set(ids)))
        result['verified'] = len(rows) == 128 and set(ids) == set(range(128)) and not bad
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result


def strict_checks(case, state, terminal, start, command, runtime, normal, requests):
    checks = dict(external_exit_zero=terminal.get('actual_exit_code') == 0,
        terminal_case=terminal.get('case') == case, state_case=state.get('case') == case,
        status_complete=state.get('status') == 'COMPLETE',
        constructor_complete=state.get('simulator_initialization_complete') is True,
        runtime_complete=state.get('runtime_complete') is True,
        request_identity_verified=state.get('request_identity_and_tokens_verified') is True and requests['verified'],
        observation_verified=state.get('observation_verified') is True,
        recording_failures_empty=state.get('recording_failures') == [],
        no_cache_miss=not state.get('cache_miss_reached'), no_first_rejection=state.get('first_rejection') is None,
        no_fit_recorded=state.get('model_fitting_executed') is False,
        position_prices_executed=state.get('position_prices_executed') is True,
        successful_position_calls=state.get('successful_position_calls', 0) > 0,
        start_receipt=start.get('case') == case and start.get('timeout_pid') == terminal.get('timeout_pid'),
        start_observer_identity=start.get('observer_sha256') == state.get('entry_sha256') and bool(state.get('entry_sha256')),
        command_identity=runtime.joinpath('command.json').is_file()
            and sha256(runtime / 'command.json') == state.get('command_sha256'),
        position_policy='--replica_config_moe_routing_distribution_type' in command and
            command[command.index('--replica_config_moe_routing_distribution_type') + 1] == 'position_cyclic')
    if normal.is_dir():
        checks['source_command_identity'] = (normal / 'command.json').is_file() and sha256(normal / 'command.json') == state.get('source_command_sha256')
        checks['normal_state_identity'] = (normal / 'state01.json').is_file() and sha256(normal / 'state01.json') == state.get('normal_result_sha256')
    return checks


def audit(root, case, missing_keys, attempt='05'):
    root = Path(root).resolve()
    base = root / case
    runtime = base / ATTEMPT_RUNTIME[attempt]
    # Retained legacy prefix has a flat layout. Missing generation receipts are
    # reported; this compatibility path can never establish a full pass.
    if not runtime.is_dir() and (root / 'state01.json').is_file():
        runtime, base = root, root
    normal = base / 'normal_init02'
    errors = []
    state = read_json(runtime / 'state01.json', errors, {})
    terminal = read_json(base / f'observer_terminal{attempt}.json', errors, {})
    start = read_json(base / f'observer_start{attempt}.json', errors, {})
    historical = read_json(missing_keys, errors, {'keys': []})['keys']
    key_counts = Counter((row['case'], row['cause'][0]) for row in historical)
    expected_counts = {('h200_32', 'A'): 5, ('h200_32', 'B'): 14, ('h200_64', 'A'): 5, ('h200_64', 'B'): 5}
    inventory_valid = len(historical) == 29 and len({historical_key(row) for row in historical}) == 29 and key_counts == expected_counts
    report = dict(schema_version='step5.position_coverage.terminal.v1', case=case, attempt=attempt, root=str(root), runtime=str(runtime),
        verdict='FAIL', full_pass=False, exercised_schedule_coverage=False,
        strict_run_checks={}, input_errors=errors, historical_inventory_valid=inventory_valid,
        historical_inventory_path=str(missing_keys), historical_inventory_sha256=sha256(missing_keys),
        observer_state=state, external_terminal=terminal, external_start=start,
        audit_environment=dict(python_executable=sys.executable, python=sys.version, frontier_package_paths=list(map(str, frontier.__path__)), frontier_config_module=str(Path(sys.modules['frontier.config'].__file__).resolve())),
        retained_prefix=dict(observed_forward_groups=state.get('observed_forward_groups', 0),
            successful_position_calls=state.get('successful_position_calls', 0),
            successful_operator_calls=state.get('successful_operator_calls', 0)),
        first_rejection=state.get('first_rejection'), limits=LIMITS,
        unmatched_demands=[], query_identity_failures=[], group_reports=[], historical_dispositions=[])
    # Never open active gzip streams or active caches. A failed legacy capture
    # can be consumed using its retained terminal state without external05 files.
    closed = bool(terminal) or bool(state.get('finished_at_utc') and state.get('status') in ('FAILED', 'UNVERIFIED', 'COMPLETE', 'STOPPED'))
    hits = defaultdict(lambda: {'success': 0, 'reject': 0, 'evidence': {}})
    if not closed:
        report['verdict'] = 'UNVERIFIED'
        report['prefix_note'] = 'No terminal observer evidence; counters only. Active streams and cache were not read.'
    else:
        command = read_json(runtime / 'command.json', errors, [])
        raw_inputs = {role: read_json(runtime / f'{role.lower()}_inputs.json.gz', errors)
                      for role in ('PREFILL', 'DECODE')}
        inputs = {}
        for role, payload in raw_inputs.items():
            try:
                inputs[role] = parse_inputs(payload) if payload is not None else []
            except Exception as exc:
                errors.append(dict(role=role, error=f'{type(exc).__name__}: {exc}'))
                inputs[role] = []
        forwards = read_rows(runtime / 'source_forwards.jsonl.gz', errors)
        queries = read_rows(runtime / 'operator_queries.jsonl.gz', errors)
        loads = read_rows(runtime / 'cache_loads.jsonl', errors)
        by_group = {}
        valid_forwards = []
        for row in forwards:
            try:
                key = row['role'], row['forward_group_id']
                item = inputs[row['role']][row['input_index']]
                if key in by_group or row['gathered_physical_rows'] != item.gathered_physical_rows:
                    raise ValueError('Repeated group identity or mismatched gathered width')
                by_group[key] = row
                valid_forwards.append(row)
            except Exception as exc:
                errors.append(dict(forward=row, error=f'{type(exc).__name__}: {exc}'))
        success_rows = [row for row in queries if row.get('supported') is True]
        rejection_rows = [row for row in queries if row.get('supported') is False]
        report['retained_prefix'].update(retained_operator_rows=len(queries),
            unique_successful_queries=len({(semantic_key(row), row['layer_id']) for row in success_rows}),
            retained_rejections=len(rejection_rows), retained_source_groups=len(forwards),
            inputs_by_role={role: len(items) for role, items in inputs.items()})
        requests = check_requests(runtime)
        report['requests'] = requests
        checks = strict_checks(case, state, terminal, start, command, runtime, normal, requests)
        report['strict_run_checks'] = checks
        if state.get('status') == 'UNVERIFIED':
            report['verdict'] = 'UNVERIFIED'
        inventory = None
        if (normal / 'fit_calls.jsonl').is_file() and (normal / 'cache').is_dir():
            normal_calls = read_rows(normal / 'fit_calls.jsonl', errors)
            inventory = ModelInventory(normal / 'cache', loads, normal_calls)
            report['cache_reconciliation'] = dict(observer_calls=len(loads), normal_calls=len(normal_calls),
                unmatched_observer_loads=inventory.unmatched_loads, normal_only=inventory.normal_only,
                persisted_model_errors=inventory.errors, persisted_models=inventory.model_receipts,
                pass_reconciliation=not inventory.unmatched_loads and not inventory.errors and
                    all(row['explained_by_embedded_pair'] for row in inventory.normal_only))
            before = read_json(base / f'cache_sha_before_observer{attempt}.json', errors)
            report['cache_sha_comparison'] = (cache_changes(before, normal / 'cache') if before is not None else
                dict(status='UNAVAILABLE', reason='Pre-observer cache SHA receipt is absent or malformed'))
        else:
            report['cache_reconciliation'] = dict(status='UNAVAILABLE', observer_calls=len(loads),
                reason='Generation normal fit records/cache are absent in this retained packet', pass_reconciliation=False)
            report['cache_sha_comparison'] = dict(status='UNAVAILABLE', reason='No local generation cache/SHA snapshot in this packet')
        for row in [*success_rows, *rejection_rows, *([state['first_rejection']] if (state.get('first_rejection') or {}).get('rejection_kind') == 'operator' else [])]:
            try:
                key = retained_query_key(case, row, by_group, inputs)
                if key is None:
                    continue
                hit = hits[key]
                hit['success' if row.get('supported') is True else 'reject'] += 1
                evidence = {name: row.get(name) for name in ('position_call', 'selected_native_metadata', 'cost', 'error')}
                hit['evidence'][canonical(evidence)] = evidence
            except Exception as exc:
                errors.append(dict(operation='retained_query_frame_join', error=f'{type(exc).__name__}: {exc}'))
        strict = all(checks.values())
        # Failed/UNVERIFIED prefixes have unentered layers even in the entered
        # group. Only retained actual queries get dispositions in this branch.
        if not strict:
            report['prefix_note'] = 'Retained actual observations only; no complete group demand census or coverage claim.'
        else:
            if inventory is None:
                errors.append(dict(operation='cache_reconciliation', error='Complete audit requires this generation normal fit records/cache'))
                inventory = ModelInventory(normal / 'cache', loads, [])
            # Build a global successful set before visiting groups. Layer identity
            # remains explicit; first-seen group/rank/model hash are not dedup keys.
            successful = defaultdict(lambda: defaultdict(list))
            for index, row in enumerate(success_rows):
                problems = numeric_cost_errors(row) + inventory.query_identity_errors(row)
                if problems:
                    report['query_identity_failures'].append(dict(query_index=index, query=row, errors=problems))
                else:
                    successful[semantic_key(row)][row['layer_id']].append(row)
            predictors = {role: predictor_for(command, role, inventory.registry) for role in ('PREFILL', 'DECODE')}
            templates = {}
            matched_support = {}
            role_counts = Counter()
            for forward in valid_forwards:
                role = forward['role']
                role_counts[role] += 1
                shape = role, forward['input_index'], tuple(forward['graph_modes'])
                if shape not in templates:
                    results = []
                    for demand in semantic_demands(predictors[role], inputs[role][forward['input_index']], shape[2]):
                        model, binding = demand.pop('_model', None), demand.pop('_binding', None)
                        missing_layers, identity_errors = [], []
                        if demand.get('reconstruction_error'):
                            missing_layers = demand['layer_ids']
                        else:
                            key = semantic_key(demand)
                            support_key = key, getattr(model, '_frontier_model_hash', None), tuple(demand['layer_ids'])
                            if support_key in matched_support:
                                missing_layers, identity_errors = matched_support[support_key]
                            else:
                                candidates = successful.get(key, {})
                                for layer in demand['layer_ids']:
                                    records = candidates.get(layer, [])
                                    matched = False
                                    for row in records:
                                        # All admitted successful rows already passed the
                                        # inventory/structural checks above. Compare only
                                        # this demand's selected identity here.
                                        cost = row['cost']
                                        if (model is not None and cost['duration_model_hash'] == model._frontier_model_hash
                                                and cost['kernel_count_model_hash'] == model._frontier_kernel_count_model._frontier_model_hash
                                                and cost['precision'] == demand['precision']
                                                and row.get('selected_native_metadata') == binding['selected_native_metadata']):
                                            matched = True
                                            break
                                    if not matched:
                                        missing_layers.append(layer)
                                        if records:
                                            identity_errors.append('successful query differs from this demand selected model/binding/precision')
                                matched_support[support_key] = missing_layers, identity_errors
                        results.append(dict(demand=demand, missing_layer_ids=missing_layers,
                                            identity_errors=sorted(set(identity_errors))))
                    templates[shape] = results
                results = templates[shape]
                missing_calls = sum(len(result['missing_layer_ids']) for result in results)
                expected_calls = sum(len(result['demand']['layer_ids']) for result in results)
                report['group_reports'].append(dict(role=role, forward_group_id=forward['forward_group_id'],
                    input_index=forward['input_index'], graph_modes=forward['graph_modes'],
                    expected_operator_layer_demands=expected_calls, matched=expected_calls - missing_calls,
                    unmatched=missing_calls, evidence_kind='reconstructed demands joined to shared successful query set'))
            # Store each unmatched semantic demand with all concrete group IDs,
            # rather than duplicating the same metadata for repeated shapes.
            for shape, results in templates.items():
                group_ids = [row['forward_group_id'] for row in valid_forwards
                    if (row['role'], row['input_index'], tuple(row['graph_modes'])) == shape]
                for result in results:
                    demand = result['demand']
                    if result['missing_layer_ids']:
                        report['unmatched_demands'].append(dict(**result, forward_group_ids=group_ids,
                            reason=demand.get('reconstruction_error') or 'no identity-consistent successful query for every required layer'))
                    if demand.get('base_operator'):
                        hit = hits[demand_historical_key(case, demand)]
                        hit['reject' if result['missing_layer_ids'] else 'success'] += len(group_ids)
                        evidence = dict(source_lane=demand['source_lane'], ep_rank=demand['ep_rank'],
                            forward_group_ids=group_ids, required_layer_ids=demand['layer_ids'],
                            missing_layer_ids=result['missing_layer_ids'], selected_native_metadata=demand['selected_native_metadata'],
                            gating_runtime_context=demand['gating_runtime_context'], precision=demand['precision'],
                            disposition_basis='audit_missing_support' if result['missing_layer_ids'] else 'successful_semantic_join')
                        # Model hashes are recovered from the successful query,
                        # not from the last template's temporary model variable.
                        rows = successful.get(semantic_key(demand), {})
                        support_costs = [{key: row['cost'].get(key) for key in ('duration_model_hash', 'kernel_count_model_hash', 'precision', 'measurement_type', 'evidence_kind', 'empty_launch_kind')} for records in rows.values() for row in records]
                        evidence['model_support'] = list({canonical(cost): cost for cost in support_costs}.values())
                        hit['evidence'][canonical(evidence)] = evidence
            checks.update(both_roles_actual_source_and_position=all(role_counts[role] > 0 for role in ('PREFILL', 'DECODE')),
                forward_count_consistent=len(forwards) == state.get('observed_forward_groups'),
                unique_query_count_consistent=report['retained_prefix']['unique_successful_queries'] == state.get('unique_successful_operator_queries'),
                cache_load_count_consistent=len(loads) == state.get('cache_load_calls'))
            report['full_pass'] = (all(checks.values()) and inventory_valid and not errors and
                report['cache_reconciliation']['pass_reconciliation'] and not report['query_identity_failures']
                and not report['unmatched_demands'] and not rejection_rows)
            report['exercised_schedule_coverage'] = report['full_pass']
            report['verdict'] = 'PASS' if report['full_pass'] else 'FAIL'
    for index, row in enumerate(historical):
        hit = hits.get(historical_key(row), {'success': 0, 'reject': 0, 'evidence': {}})
        disposition = 'reached-reject' if hit['reject'] else 'reached-success' if hit['success'] else 'not-reached'
        report['historical_dispositions'].append(dict(inventory_index=index, historical_key=row,
            disposition=disposition, audited_case=case, same_case=row['case'] == case,
            successful_evidence_matches=hit['success'], rejected_or_unmatched_evidence_matches=hit['reject'],
            evidence=list(hit['evidence'].values()),
            note='No predictor exception is implied by an audit_missing_support disposition.' if hit['reject'] else
                'Other case is outside this run.' if row['case'] != case else
                'Not observed; retained measured support is not counted as execution.' if disposition == 'not-reached' else
                'Identity-consistent semantic support in this full run.' if report['full_pass'] else
                'Retained success in a non-passing run; no full-schedule claim.'))
    report['historical_disposition_counts'] = dict(Counter(row['disposition'] for row in report['historical_dispositions']))
    report['claim'] = ('Every reconstructed MoE operator/layer demand in every reached group matched successful, identity-consistent support for this case\'s exercised schedule.'
                       if report['full_pass'] else 'No coverage claim. Retained prefix and/or audit failures require review.')
    return report


def markdown(report):
    groups = report['group_reports']
    counts = report['historical_disposition_counts']
    failed = [key for key, value in report['strict_run_checks'].items() if not value]
    rejection = report['first_rejection'] or {}
    brief_rejection = {key: rejection.get(key) for key in ('rejection_kind', 'role', 'method', 'operator', 'layer_id', 'error') if key in rejection}
    cache = report.get('cache_reconciliation', {})
    changes = report.get('cache_sha_comparison', {})
    cache_brief = {key: cache.get(key) for key in ('status', 'observer_calls', 'normal_calls', 'pass_reconciliation') if key in cache}
    changes_brief = {key: len(changes[key]) for key in ('changed', 'added', 'removed') if key in changes}
    return '\n'.join([f"Terminal position coverage audit: {report['case']} — {report['verdict']}", '',
        report['claim'], '',
        f"Reconstructed groups: {len(groups)}; operator/layer demands: {sum(row['expected_operator_layer_demands'] for row in groups)}; unmatched: {sum(row['unmatched'] for row in groups)}.",
        f"Retained prefix: {canonical(report['retained_prefix'])}",
        f"Historical dispositions (all cases, never counted as mandatory execution): {canonical(counts)}.",
        f"Failed strict checks: {', '.join(failed) or 'none'}; input errors: {len(report['input_errors'])}; query identity failures: {len(report['query_identity_failures'])}.",
        f"First rejection: {canonical(brief_rejection) if brief_rejection else 'none retained'}.",
        f"Cache reconciliation: {canonical(cache_brief)}; cache byte changes: {canonical(changes_brief) if changes_brief else changes.get('status', 'not read')}.", '',
        'Cache reconciliation and individual unmatched demands/dispositions, including native metadata and model hashes, are in coverage_audit.json.', '',
        *['- ' + limit for limit in report['limits']], ''])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--case', choices=('h200_32', 'h200_64'), required=True)
    parser.add_argument('--missing-keys', type=Path, required=True,
                        help='Authoritative 29-key missing_key_causes01.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--attempt', choices=sorted(ATTEMPT_RUNTIME), default='05')
    args = parser.parse_args(argv)
    if args.output_dir.resolve().is_relative_to(args.root.resolve()):
        parser.error('Output must be outside the read-only observer input root')
    try:
        report = audit(args.root, args.case, args.missing_keys, args.attempt)
    except Exception as exc:
        # Malformed/missing retained artifacts still produce a reviewable report.
        fallback_errors = [dict(error=f'{type(exc).__name__}: {exc}')]
        runtime = args.root / args.case / ATTEMPT_RUNTIME[args.attempt]
        if not runtime.exists() and (args.root / 'state01.json').is_file():
            runtime = args.root
        state = read_json(runtime / 'state01.json', fallback_errors, {})
        historical = read_json(args.missing_keys, fallback_errors, {'keys': []}).get('keys', [])
        dispositions = [dict(inventory_index=index, historical_key=row, disposition='not-reached',
            audited_case=args.case, note='No usable execution join was completed; this is not a success claim.')
            for index, row in enumerate(historical)]
        report = dict(case=args.case, root=str(args.root), verdict='UNVERIFIED', full_pass=False,
            exercised_schedule_coverage=False, claim='No coverage claim. Audit prerequisites are unavailable or malformed.',
            observer_state=state, input_errors=fallback_errors, strict_run_checks={},
            retained_prefix={key: state.get(key) for key in ('observed_forward_groups', 'successful_position_calls', 'successful_operator_calls')},
            first_rejection=state.get('first_rejection'), group_reports=[], unmatched_demands=[],
            query_identity_failures=[], historical_dispositions=dispositions,
            historical_disposition_counts={'not-reached': len(dispositions)}, limits=LIMITS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'coverage_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.output_dir / 'coverage_audit.md').write_text(markdown(report))
    print(json.dumps(dict(case=args.case, verdict=report['verdict'], full_pass=report['full_pass'],
                         report=str(args.output_dir / 'coverage_audit.json'))))
    return 0 if report['full_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

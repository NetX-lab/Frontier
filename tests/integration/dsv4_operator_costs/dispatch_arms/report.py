"""Report completed ticket 33 H200 attempts offline. See README.md for the JSON tables."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend
from frontier.cc_backend.cc_backend_config import MeasuredCCBackendConfig
from frontier.operators.spec import CollectiveImplementation
from frontier.profiling.collectives.vllm_collective_benchmark import RUN_SETTINGS, summarize, tuning_case_markers
from frontier.profiling.collectives.vllm_dsv4_forward_collectives import DeepseekV4Shape, dsv4_plan
from frontier.profiling.collectives.vllm_forward_collectives import ServingParallelism, call_bytes
from frontier.types import ClusterType
from tests.integration.dsv4_operator_costs.dispatch_arms.tuning import decode_span

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[3]
TABLE = Path('data/profiling/vllm/v0.28.0/network/h200_dgx/summary.csv')
HIDDEN, GROUPED, PACKED, COMBINE = ('moe_dispatch_hidden_all_gatherv', 'moe_dispatch_all_gatherv',
                                    'moe_dispatch_packed_all_gatherv', 'moe_combine_reduce_scatterv')
NATIVE = {GROUPED: 'allgather', COMBINE: 'reduce_scatter'}
STATISTICS = ('median_us', 'p10_us', 'p90_us', 'last_entry_median_us', 'queue_held_fraction')


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def memory_evidence(plan):
    env = plan['runtime'].get('vllm_environment', {})
    symm, invariant = (env.get(key, {}).get('value') for key in
                       ('VLLM_USE_NCCL_SYMM_MEM', 'VLLM_BATCH_INVARIANT'))
    return {'scope': 'rank_zero_startup', 'VLLM_USE_NCCL_SYMM_MEM': symm,
            'VLLM_BATCH_INVARIANT': invariant,
            'gather_path': 'ordinary-memory verified' if symm is False or invariant is True
            else 'unverified'}


def nccl_debug_evidence(plan):
    env = plan['runtime'].get('nccl_environment', {})
    settings = {k: v for k, v in env.items() if k.startswith('NCCL_DEBUG')}
    level = settings.get('NCCL_DEBUG', '').upper()
    subsys = settings.get('NCCL_DEBUG_SUBSYS', '').upper()
    enabled = set(subsys.split(','))
    status = 'unverified'
    if level in {'WARN', 'VERSION'}:
        status = 'untraced'
    elif level == 'TRACE':
        status = 'traced'
    elif level == 'INFO' and not subsys.startswith('^'):
        if enabled & {'TUNING', 'COLL', 'CALL', 'ALL'}:
            status = 'traced'
        elif enabled <= {'INIT', 'NET', 'GRAPH'}:
            status = 'untraced'
    return {'scope': 'rank_zero_startup', 'status': status, 'settings': settings}


def price_regime(graph, lanes):
    return 'isolated' if not graph and 6144 in lanes else 'clean'


class HistoricalControls:
    """Only the two serving operations have historical controls or backend prices."""

    def __init__(self, ep):
        self.backend = MeasuredCCBackend(MeasuredCCBackendConfig(summary_csv_path=str(ROOT / TABLE)),
                                         ClusterType.MONOLITHIC, 'h200', 'h200_dgx', ep)
        self.samples = defaultdict(dict)
        with (ROOT / TABLE).open(newline='') as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                if row['group'] == 'ep' and int(row['group_size']) == ep and row['call'] in NATIVE:
                    key = (row['scenario'], tuple(map(int, row['tokens_per_dp_rank'].split('/'))),
                           row['cuda_graph'] == 'True', row['call'])
                    self.samples[key][int(row['pass'])] = (reader.line_num, float(row['last_entry_median_us']))

    def compare(self, row):
        arm = row['arm']
        ep, size = row['ep'], row['max_input_bytes']
        widths = tuple(row['shard_rows'][::row['tp']])
        samples = self.samples[row['scenario'], tuple(row['lanes']), row['cuda_graph'], arm]
        if set(samples) != {0, 1, 2}:
            raise ValueError(f"Missing historical pass rows for {row['scenario']} {arm}")
        lines, values = zip(*(samples[i] for i in range(3)))
        measured = median(values)
        price = self.backend.predict_operator_collective(
            NATIVE[arm], CollectiveImplementation.GROUP_COORDINATOR_DIM0, size, ep, 'MOE_EP', widths)
        return {'historical_control': {'regime': row['regime'], 'table_lines': lines,
                                       'last_entry_medians_us': values, 'scenario_measurement_us': measured,
                                       'new_minus_historical_us': row['scenario_measurement_us'] - measured},
                'serving_lookup': {'table': str(TABLE), 'curve_key': [row['op'], 'ep', ep, None],
                                   'max_input_bytes': size,
                                   'exact_sp_rows': widths if len(set(widths)) != 1 else None,
                                   'price_us': price * 1000}}


def kernel_cases(directory, expected, calls_per_repeat):
    cases = {}
    for row in records(directory / 'kernels.jsonl'):
        key = row['scenario'], row['call']
        if key in cases or row['profiled_calls'] != calls_per_repeat:
            raise ValueError(f'{directory}: duplicate or incorrectly sized kernel observation {key}')
        cases[key] = row
    if cases.keys() != expected.keys():
        raise ValueError(f'{directory}: kernel cases differ from plan')
    return cases


def check_geometry(record, scenario, call, parallel):
    rank = call.shard_rows.index(max(call.shard_rows))
    geometry = dict(op=call.op, group='ep', group_size=parallel.world_size, cuda_graph=call.captured,
                    tokens_per_dp_rank=list(scenario.tokens_per_dp_rank), columns=list(call.columns),
                    dtypes=list(call.dtypes), shard_rows=list(call.shard_rows),
                    group_ranks=[list(range(parallel.world_size))])
    geometry['max_input_bytes'], geometry['max_output_bytes'] = call_bytes(call, parallel, rank)
    for key, value in geometry.items():
        if record[key] != value:
            raise ValueError(f"{scenario.name} {call.name}: {key} {record[key]} differs from plan {value}")


def read_pass(root, definition, benchmark, parallel, model):
    regime = definition['name']
    directory = root / regime
    plan = json.loads((directory / 'plan.json').read_text())
    debug = nccl_debug_evidence(plan)
    config, expected = plan['config'], {**benchmark, **definition['settings']}
    record_spans = config.get('record_tuning_spans', False)
    if not isinstance(record_spans, bool) or (regime == 'tuning' and not record_spans):
        raise ValueError(f'{directory}: invalid record_tuning_spans setting for {regime}: {record_spans!r}')
    for key in (*RUN_SETTINGS, 'engine', 'model_config', 'grid', 'gpus_per_node'):
        if config[key] != expected[key]:
            raise ValueError(f'{directory}: {key} differs from run definition')
    plan_cases = dsv4_plan(model, parallel, config['grid'])
    cases = {(s.name, c.name): (index, s, c) for index, (s, c) in enumerate(plan_cases)}
    if plan['cases'] != len(cases):
        raise ValueError(f'{directory}: case count differs from run definition')
    kernels = kernel_cases(directory, cases, config['calls_per_repeat'])
    seen, rows, schedules = set(), [], []
    for record in records(directory / 'measurements.jsonl'):
        key = record['scenario'], record['call']
        index, scenario, call = cases[key]
        pass_index = record['pass']
        if (pass_index, key) in seen or pass_index not in range(config['passes']):
            raise ValueError(f'{directory}: duplicate or unexpected pass {pass_index} {key}')
        seen.add((pass_index, key))
        check_geometry(record, scenario, call, parallel)
        if record['calls_per_repeat'] != config['calls_per_repeat']:
            raise ValueError(f'{directory}: {key} calls per repeat differ from plan')
        k = kernels[key]
        identity = dict(tp=parallel.tensor_parallel_size, dp=parallel.data_parallel_size, ep=parallel.world_size,
                        scenario=scenario.name, lanes=scenario.tokens_per_dp_rank, cuda_graph=call.captured,
                        arm=call.name, regime=regime, op=call.op, dtypes=call.dtypes, shard_rows=call.shard_rows,
                        max_input_bytes=record['max_input_bytes'])
        observed = {field: k[field] for field in ('kernels', 'profiled_calls', 'per_rank_kernel_counts')}
        if regime == 'tuning':
            measurement = decode_span(directory, record['tuning_log_span'], call, config, 'measurement',
                                      tuning_case_markers(index, pass_index, len(cases)))
            profile = decode_span(directory, k['tuning_log_span'], call, config, 'kernels',
                                  tuning_case_markers(index, config['passes'], len(cases)))
            schedules.append({**identity, 'pass': pass_index, **observed,
                              'measurement': measurement, 'kernel_sweep': profile})
            continue
        for field in ('per_rank_call_us', 'per_rank_launch_call_us', 'per_rank_queue_held'):
            vectors = record[field]
            if len(vectors) != parallel.world_size or any(len(v) != config['repeats'] for v in vectors):
                raise ValueError(f'{directory}: incomplete rank/repeat samples for {key} {field}')
        # One EP group: each repeat contributes one critical-path and one last-entry sample.
        [stats] = summarize({**record, 'kernels': k['kernels']})
        reasons = []
        if record_spans:
            reasons.append('record_tuning_spans enabled on timing pass')
        if debug['status'] != 'untraced':
            reasons.append(f"NCCL debug status: {debug['status']}")
        if regime != price_regime(call.captured, scenario.tokens_per_dp_rank):
            reasons.append('outside the price regime for this case')
        rows.append({**identity, 'pass': pass_index, 'diagnostic_only': bool(reasons), 'diagnostic_reasons': reasons,
            'repeats': config['repeats'],
            'calls_per_repeat': config['calls_per_repeat'], 'sample_count': len(record['per_rank_call_us'][0]),
            **{field: stats[field] for field in STATISTICS}, **observed})
    if len(seen) != len(cases) * config['passes']:
        raise ValueError(f'{directory}: missing measurement pass rows')
    settings = {**{k: config[k] for k in RUN_SETTINGS}, 'record_tuning_spans': record_spans}
    return rows, schedules, {'regime': regime, 'settings': settings,
                             'nccl_debug': debug, 'gather_memory': memory_evidence(plan)}


def scenario_tables(rows, history):
    groups = defaultdict(list)
    for row in rows:
        groups[row['lanes'], row['cuda_graph'], row['regime'], row['arm']].append(row)
    scenarios, matched = [], defaultdict(dict)
    for (lanes, graph, regime, arm), passes in sorted(groups.items()):
        first = passes[0]
        scenario = {k: first[k] for k in ('tp', 'dp', 'ep', 'scenario', 'lanes', 'cuda_graph', 'regime', 'arm',
                                           'op', 'dtypes', 'shard_rows', 'max_input_bytes',
                                           'diagnostic_only', 'diagnostic_reasons')}
        values = [row['last_entry_median_us'] for row in sorted(passes, key=lambda r: r['pass'])]
        scenario.update(scenario_measurement_us=median(values), pass_min_us=min(values), pass_max_us=max(values))
        if not first['diagnostic_only']:
            matched[lanes, graph, regime][arm] = scenario
            if arm in NATIVE:
                scenario.update(history.compare(scenario))
        scenarios.append(scenario)
    contrasts = []
    for arms in matched.values():
        for lhs, rhs in ((GROUPED, PACKED), (GROUPED, HIDDEN), (HIDDEN, COMBINE)):
            left, right = arms[lhs], arms[rhs]
            contrasts.append({**{k: left[k] for k in ('tp', 'dp', 'ep', 'scenario', 'lanes', 'cuda_graph', 'regime')},
                              'left': lhs, 'right': rhs, 'left_minus_right_us':
                              left['scenario_measurement_us'] - right['scenario_measurement_us']})
    return scenarios, contrasts


def report_run(root):
    engine = json.loads((root / 'clean/plan.json').read_text())['config']['engine']
    parallel = ServingParallelism.from_engine(engine)
    job = json.loads((PACKAGE / f'h200_ep{parallel.world_size}/run.json').read_text())
    model = DeepseekV4Shape.from_hf_config(json.loads((ROOT / job['benchmark']['model_config']).read_text()))
    rows, schedules, plans = [], [], []
    for definition in job['passes']:
        timing, tuning, plan = read_pass(root, definition, job['benchmark'], parallel, model)
        rows.extend(timing)
        schedules.extend(tuning)
        plans.append(plan)
    scenarios, contrasts = scenario_tables(rows, HistoricalControls(parallel.world_size))
    return dict(input_directory=str(root), passes=plans, pass_rows=rows, scenarios=scenarios,
                whole_operation_contrasts=contrasts, tuning=schedules)


METHOD = [
    'Scenario measurement: median of the three pass last-entry medians in a single regime. '
    'The isolated all-one eager vector and timing passes with tuning markers or traced or unverified debug settings '
    'are diagnostic only. Tuning times are excluded.',
    'Arm 2 retains native (bfloat16, float32, int64); arms 1, 3 and 4 use bfloat16. '
    'The arms use the same EP communicator, with timed launches and timing events on the same current stream per rank.',
    'Only native dispatch and combine have a serving lookup, using the shipped H200 table. '
    'Uniform EP curves pool graph and eager rows at the same bytes; unequal SP rows use the exact ordered vector.',
    'The ordinary-memory label is scoped to rank zero at startup. The other ranks were not observed.',
    'Tuning shows rank-zero host submissions. Graph replays submit no fresh NCCL tasks. Mixed Broadcast has no '
    'ordinary channel tuple; see the profiled kernels. Mixed Reduce ranges do not identify equal-size roots. '
    'Overlap of channel numbers does not establish overlap in time.',
    'The contrasts measure whole operations. No per-step cost is established: D124 requires an implementation-defined '
    'occurrence and frequency and an independently measured duration.',
    'Historical controls prepared and warmed each case on every pass; the new benchmark reuses the prepared case. '
    'The historical queue check compared elapsed sleep with enqueue time; the new check queries the begin event. '
    'The latency impact of these method differences is unknown.',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='+', type=Path, help='Downloaded attempt containing clean/, isolated/, tuning/')
    parser.add_argument('--output', type=Path, required=True, help='New JSON report file')
    args = parser.parse_args()
    result = {'method': METHOD, 'runs': [report_run(root) for root in args.run]}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()

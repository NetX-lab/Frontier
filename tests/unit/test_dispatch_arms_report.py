"""CPU fixtures for the four-arm report. NCCL text below is synthetic."""

import csv
import json
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.profiling.collectives.vllm_collective_benchmark import (
    CollectiveRunner, pass_order, tuning_case_markers, tuning_log_span,
)
from frontier.profiling.collectives.vllm_dsv4_forward_collectives import DeepseekV4Shape, dsv4_plan
from frontier.profiling.collectives.vllm_forward_collectives import ServingParallelism, call_bytes
from tests.integration.dsv4_operator_costs.dispatch_arms import report, tuning, worker
from tests.integration.step5_comm.submit import resource_arguments


def definition(ep):
    return json.loads((report.PACKAGE / f'h200_ep{ep}/run.json').read_text())


def planned(config):
    parallel = ServingParallelism.from_engine(config['engine'])
    model = DeepseekV4Shape.from_hf_config(json.loads((report.ROOT / config['model_config']).read_text()))
    return parallel, dsv4_plan(model, parallel, config['grid'])


def line(op, size, lo=0, hi=1, proto='LL'):
    return (f'pod:123:456 [0] NCCL INFO {op}: {size} Bytes -> Algo RING proto {proto} '
            f'channel{{Lo..Hi}}={{{lo}..{hi}}}\n').encode()


ALIGN = line('AllReduce', 4)
WARMUP_END = line('AllReduce', 8)
WARMUP = line('AllGather', 24, 0, 0) + line('AllGather', 48, 1, 2) + line('AllGather', 8192, 2, 7)
CAPTURE = line('AllGather', 8192, 4, 15, 'LL128') + line('AllGather', 24) + line('AllGather', 48)


def framed(markers, data):
    start, end = markers
    return line('AllReduce', start) + data + line('AllReduce', end)


def append_span(path, data):
    with tuning_log_span(path) as record:
        with path.open('ab') as stream:
            stream.write(data)
    return record


def grouped_graph_t1(tmp_path):
    job = definition(16)
    config = worker.pass_benchmark(job, job['passes'][2], tmp_path)
    call = next(c for s, c in planned(config)[1] if (s.name, c.name) == ('graph_t1', report.GROUPED))
    return config, call


def test_malformed_case_rejects_the_entire_span_without_borrowing_from_the_next(tmp_path):
    config, call = grouped_graph_t1(tmp_path)
    path = tmp_path / 'nccl.node.123.log'
    with tuning_log_span(path) as absent:
        pass
    missing = tuning.decode_span(tmp_path, absent['tuning_log_span'], call, config, 'measurement', (9, 10))
    assert missing['status'] == 'unobserved' and 'file absent' in missing['reason']
    path.write_bytes(line('AllReduce', 8))
    valid = WARMUP + WARMUP_END + CAPTURE + 3 * ALIGN
    spans = [append_span(path, framed((9, 10), data))['tuning_log_span'] for data in (
        valid.replace(line('AllGather', 48, 1, 2), b''), valid + ALIGN,
        valid.replace(b'AllGather: 24', b'Reduce: 24', 1),
        valid.replace(b'AllGather: 48', b'AllGather: 24', 1),
        valid.replace(WARMUP_END, b''), valid + WARMUP_END, valid)]
    wrong_end = append_span(path, framed((9, 12), valid))['tuning_log_span']
    for span in [*spans[:-1], wrong_end]:
        result = tuning.decode_span(tmp_path, span, call, config, 'measurement', (9, 10))
        assert result['status'] == 'unobserved' and result['invocations'] == []
    warmup, capture = tuning.decode_span(tmp_path, spans[-1], call, config, 'measurement', (9, 10))['invocations']
    assert [w['tensor'] for w in warmup['tasks']] == ['topk_weights', 'topk_ids', 'hidden_states']
    assert [(t['bytes'], t['channel_range']) for t in warmup['tasks']] == [(24, [0, 0]), (48, [1, 2]), (8192, [2, 7])]
    assert (warmup['phase'], capture['phase']) == ('warmup', 'capture')
    assert capture['tasks'][0] == dict(tensor='hidden_states', operation='AllGather', bytes=8192,
                                       algorithm='RING', protocol='LL128', channel_range=[4, 15])


def test_repeated_capture_hidden_cannot_replace_a_missing_warmup_hidden(tmp_path):
    config, call = grouped_graph_t1(tmp_path)
    path = tmp_path / 'nccl.node.123.log'
    path.touch()
    warmup = WARMUP.removesuffix(line('AllGather', 8192, 2, 7))
    capture = line('AllGather', 8192, 4, 15, 'LL128') + CAPTURE
    span = append_span(path, framed((9, 10), warmup + WARMUP_END + capture + 3 * ALIGN))['tuning_log_span']
    result = tuning.decode_span(tmp_path, span, call, config, 'measurement', (9, 10))
    assert result['status'] == 'unobserved' and result['invocations'] == []
    assert 'warmup' in result['reason']


@pytest.mark.parametrize('damage,reason', [('separate-duplicate', ''), ('joined-duplicate', 'Unrecognized'),
                                           ('joined-start-marker', 'Unrecognized'), ('inverted-range', 'Inverted')])
def test_task_line_holds_one_record_with_an_ordered_channel_range(tmp_path, damage, reason):
    config, call = grouped_graph_t1(tmp_path)
    path = tmp_path / 'nccl.node.123.log'
    path.touch()
    hidden, duplicate = line('AllGather', 8192, 4, 15, 'LL128'), line('AllGather', 8192, 9, 15, 'LL128')
    valid = framed((9, 10), WARMUP + WARMUP_END + CAPTURE + 3 * ALIGN)
    damaged = {'separate-duplicate': valid.replace(hidden, hidden + duplicate),
               'joined-duplicate': valid.replace(hidden, hidden[:-1] + b' ' + duplicate),
               'joined-start-marker': b'pod:123:456 [0] NCCL INFO diagnostic ' + valid,
               'inverted-range': valid.replace(b'{2..7}', b'{9..7}')}[damage]
    for data, status in [(valid, 'matched'), (damaged, 'unobserved')]:
        span = append_span(path, data)['tuning_log_span']
        result = tuning.decode_span(tmp_path, span, call, config, 'measurement', (9, 10))
        assert result['status'] == status
    assert result['invocations'] == [] and reason in result['reason']


def test_window_starting_inside_a_character_drops_the_fragment_before_decoding(tmp_path):
    config, call = grouped_graph_t1(tmp_path)
    path = tmp_path / 'nccl.node.123.log'
    lead_in = 'pod:123:456 [0] NCCL INFO café\n'.encode()
    valid = framed((9, 10), WARMUP + WARMUP_END + CAPTURE + 3 * ALIGN)
    span = dict(file=path.name, begin=lead_in.index(b'\xa9'), end=len(lead_in) + len(valid))
    path.write_bytes(lead_in + valid)
    assert tuning.decode_span(tmp_path, span, call, config, 'measurement', (9, 10))['status'] == 'matched'
    path.write_bytes(lead_in + b'\xff' + valid[1:])
    result = tuning.decode_span(tmp_path, span, call, config, 'measurement', (9, 10))
    assert result['status'] == 'unobserved' and f'Invalid UTF-8 in tuning log at byte {len(lead_in)}' == result['reason']


@pytest.mark.parametrize('symm,invariant,verified', [(True, False, False), (False, False, True),
                                                    (True, True, True), (None, False, False)])
def test_rank_zero_startup_uses_native_gather_predicate(symm, invariant, verified):
    runtime = {'vllm_environment': {'VLLM_USE_NCCL_SYMM_MEM': {'value': symm},
                                    'VLLM_BATCH_INVARIANT': {'value': invariant}},
               'enabled_communicators': {'ep': {'symm_mem_comm': False}}}
    evidence = report.memory_evidence({'runtime': runtime})
    assert evidence['scope'] == 'rank_zero_startup'
    assert (evidence['gather_path'] == 'ordinary-memory verified') == verified


def synthetic_trace(scenario, call):
    if call.captured and call.name == report.GROUPED and scenario.name == 'graph_t1':
        return WARMUP + WARMUP_END + CAPTURE + 3 * ALIGN, b''
    if min(call.shard_rows) != max(call.shard_rows):
        group = b''
        if call.name == report.COMBINE:
            # The INFO tuple does not contain the root. Keep all repeated sizes, in scheduler order.
            group = b''.join(line('Reduce', n * 8192, i % 4, 15) for i, n in enumerate(sorted(call.shard_rows)))
        return group + WARMUP_END + group * 3 + (ALIGN + group) * 3, group
    # These cases intentionally lack tuning evidence; their timings are still valid.
    return b'', b''


def write_attempt(root, ep, write_span=append_span):
    job = definition(ep)
    with (report.ROOT / report.TABLE).open(newline='') as stream:
        samples = {int(r['pass']): float(r['last_entry_median_us']) for r in csv.DictReader(stream)
                   if (r['scenario'], r['call'], int(r['group_size'])) == ('graph_t1', report.GROUPED, ep)}
    for stage in job['passes']:
        name = stage['name']
        directory = root / name
        directory.mkdir(parents=True)
        config = worker.pass_benchmark(job, stage, directory)
        assert config.get('record_tuning_spans', False) == (name == 'tuning')
        parallel, plan = planned(config)
        case_indices = {(s.name, c.name): i for i, (s, c) in enumerate(plan)}
        rank_ids = list(range(ep))
        runner = SimpleNamespace(parallel=parallel, instance=0, groups={'ep': SimpleNamespace(world_size=ep)})
        runtime = {'vllm_environment': {'VLLM_USE_NCCL_SYMM_MEM': {'value': name == 'isolated'},
                                        'VLLM_BATCH_INVARIANT': {'value': False}},
                   'enabled_communicators': {'ep': {'symm_mem_comm': False}}}
        env = {**resource_arguments(job)['envs'], **stage['envs'], 'NCCL_DEBUG_FILE': 'nccl.%h.%p.log'}
        runtime['nccl_environment'] = {k: v for k, v in env.items() if k.startswith('NCCL_')}
        (directory / 'plan.json').write_text(json.dumps({'runtime': runtime, 'config': config, 'cases': len(plan)}))
        log = directory / 'nccl.node.123.log'
        if name == 'tuning':
            log.write_bytes(ALIGN)
        with (directory / 'measurements.jsonl').open('w') as stream:
            for p in range(config['passes']):
                for s, c in pass_order(plan, config['shuffle_seed'], p):
                    r = CollectiveRunner.call_record(runner, s, c, [{'bytes': call_bytes(c, parallel, rank)}
                                                                    for rank in rank_ids])
                    r.update({'pass': p, 'calls_per_repeat': config['calls_per_repeat']})
                    if name == 'tuning':
                        markers = tuning_case_markers(case_indices[s.name, c.name], p, len(plan))
                        r.update(write_span(log, framed(markers, synthetic_trace(s, c)[0])))
                    else:
                        value = (samples[p] if (s.name, c.name) == ('graph_t1', report.GROUPED) else
                                 10 + (report.HIDDEN, report.GROUPED, report.PACKED, report.COMBINE).index(c.name)
                                 + p + int(name == 'isolated') * 200)
                        repeats = config['repeats']
                        deltas = ([-2] * 4 + [0] * 22 + [3] * 4
                                  if s.name == 'graph_t1' and c.name == report.HIDDEN else [0] * repeats)
                        times = [[value + d for d in deltas]] + [[value + d + 1 for d in deltas]] * (ep - 1)
                        r.update(per_rank_call_us=times, per_rank_launch_call_us=times,
                                 per_rank_queue_held=[[False] + [True] * (repeats - 1)] * ep)
                    stream.write(json.dumps(r) + '\n')
        with (directory / 'kernels.jsonl').open('w') as stream:
            for i, (s, c) in enumerate(plan):
                mixed_gather = c.op == 'all_gatherv' and len(set(c.shard_rows)) > 1
                k = dict(scenario=s.name, call=c.name, profiled_calls=config['calls_per_repeat'],
                         kernels=['ncclDevKernel_AllGatherV_RING_LL' if mixed_gather else 'synthetic_kernel'],
                         per_rank_kernel_counts=[1] * ep)
                if name == 'tuning':
                    markers = tuning_case_markers(i, config['passes'], len(plan))
                    k.update(write_span(log, framed(markers, synthetic_trace(s, c)[1])))
                stream.write(json.dumps(k) + '\n')


def run_report_cli(output, *attempts):
    subprocess.run([sys.executable, '-B', str(report.PACKAGE / 'report.py'), *map(str, attempts),
                    '--output', str(output)], check=True)
    return json.loads(output.read_text())['runs']


@pytest.fixture(scope='module')
def run_reports(tmp_path_factory):
    directory = tmp_path_factory.mktemp('report')
    attempts = [directory / 'ep16', directory / 'ep32']
    for root, ep in zip(attempts, (16, 32)):
        write_attempt(root, ep)
    return run_report_cli(directory / 'report.json', *attempts)


def test_scenario_and_serving_price_reproduce_two_distinct_review_values(run_reports):
    run = run_reports[0]
    controls = [s for s in run['scenarios'] if s['regime'] == 'clean' and s['arm'] == report.GROUPED
                and s['max_input_bytes'] == 8264]
    assert {s['scenario'] for s in controls} == {'graph_t1', 'graph_t2', 'graph_t4', 'graph_t8', 'eager_t1_1'}
    s = next(s for s in controls if s['scenario'] == 'graph_t1')
    assert s['historical_control']['table_lines'] == [77, 94, 242]
    assert s['historical_control']['new_minus_historical_us'] == 0
    assert round(s['scenario_measurement_us'], 6) == 146.236801
    assert round(s['pass_min_us'], 6) == 135.985601 and round(s['pass_max_us'], 6) == 157.179201
    for s in controls:
        lookup = s['serving_lookup']
        assert lookup['curve_key'] == ['all_gatherv', 'ep', 16, None] and lookup['exact_sp_rows'] is None
        assert lookup['max_input_bytes'] == 8264 and round(lookup['price_us'], 6) == 138.435197
    for s in run['scenarios']:
        assert ('serving_lookup' in s) == (s['arm'] in report.NATIVE and not s['diagnostic_only'])
    mixed = [s for s in run['scenarios'] if s['arm'] == report.COMBINE and len(set(s['lanes'])) > 1]
    assert [(s['lanes'], s['serving_lookup']['exact_sp_rows']) for s in mixed] == [
        ([1, 6144], [1, 768]), ([6144, 1], [768, 1])]


def test_mixed_broadcast_kernel_and_per_root_reduce_ranges(run_reports):
    evidence = {s['arm']: s for s in run_reports[0]['tuning'] if s['lanes'] == [6144, 1]}
    for s in evidence.values():
        invocations = s['measurement']['invocations']
        assert [i['phase'] for i in invocations] == ['warmup', *(['eager_launch'] * 3), *(['eager_queued'] * 3)]
        [profile] = s['kernel_sweep']['invocations']
        assert profile['phase'] == 'eager_profile'
        for i in [*invocations, profile]:
            if s['arm'] == report.COMBINE:
                tasks = i['tasks']
                assert i['operation'] == 'Reduce' and i['channel_evidence'] == 'observed'
                assert [t['bytes'] for t in tasks] == [8192] * 8 + [6291456] * 8
                assert [t['channel_range'] for t in tasks] == [[n % 4, 15] for n in range(16)]
                assert all('root' not in t for t in tasks)
            else:
                assert i['operation'] == 'Broadcast' and i['channel_evidence'] == 'unobserved' and i['tasks'] == []
                assert s['kernels'] == ['ncclDevKernel_AllGatherV_RING_LL']


@pytest.mark.parametrize('index,ep,rows,cases', [(0, 16, 144, 44), (1, 32, 288, 92)])
def test_report_covers_matched_regimes_dtypes_repeats_and_all_three_contrasts(run_reports, index, ep, rows, cases):
    run = run_reports[index]
    assert len(run['pass_rows']) == rows and len(run['tuning']) == cases
    assert [(p['regime'], p['nccl_debug']['status'], p['nccl_debug']['settings']['NCCL_DEBUG'],
             p['nccl_debug']['settings']['NCCL_DEBUG_SUBSYS']) for p in run['passes']] == [
        ('clean', 'untraced', 'INFO', 'INIT,NET,GRAPH'), ('isolated', 'untraced', 'INFO', 'INIT,NET,GRAPH'),
        ('tuning', 'traced', 'INFO', 'INIT,NET,GRAPH,TUNING')]
    assert [p['gather_memory']['gather_path'] for p in run['passes']] == [
        'ordinary-memory verified', 'unverified', 'ordinary-memory verified']
    for row in run['pass_rows']:
        assert (row['tp'], row['dp'], row['ep']) == (8, ep // 8, ep)
        assert row['dtypes'] == (['bfloat16', 'float32', 'int64'] if row['arm'] == report.GROUPED else ['bfloat16'])
        clean = row['regime'] == 'clean'
        assert row['repeats'] == row['sample_count'] == (30 if clean else 100)
        assert row['calls_per_repeat'] == (10 if clean else 1)
        assert row['queue_held_fraction'] == pytest.approx(1 - 1 / row['repeats'])
        if row['arm'] == report.HIDDEN and row['scenario'] == 'graph_t1':
            assert (row['p10_us'], row['p90_us']) == (row['median_us'] - 2, row['median_us'] + 3)
        else:
            assert row['p10_us'] == row['median_us'] == row['p90_us']
        assert row['median_us'] - row['last_entry_median_us'] == pytest.approx(int(clean))
        assert row['diagnostic_only'] == (not clean and set(row['lanes']) == {1})
    contrasts = run['whole_operation_contrasts']
    assert len(contrasts) == cases // 4 * 3
    eager = [c for c in contrasts if not c['cuda_graph'] and set(c['lanes']) == {1}]
    assert [(c['left'], c['right'], c['left_minus_right_us']) for c in eager] == [
        (report.GROUPED, report.PACKED, -1), (report.GROUPED, report.HIDDEN, 1), (report.HIDDEN, report.COMBINE, -3)]
    assert all(c['regime'] == 'clean' for c in eager)


@pytest.mark.parametrize('status', ['traced', 'unverified'])
def test_recorded_debug_settings_gate_comparisons_without_losing_measurements(tmp_path, run_reports, status):
    write_attempt(tmp_path, 16)
    traced = {'NCCL_DEBUG': 'INFO', 'NCCL_DEBUG_SUBSYS': 'INIT,NET,GRAPH,TUNING'}
    for name in ('clean', 'isolated', 'tuning'):
        path = tmp_path / name / 'plan.json'
        plan = json.loads(path.read_text())
        if status == 'traced':
            plan['runtime']['nccl_environment'] = traced
        else:
            del plan['runtime']['nccl_environment']
        path.write_text(json.dumps(plan))
    [run] = run_report_cli(tmp_path / 'report.json', tmp_path)
    for p in run['passes']:
        assert p['nccl_debug']['status'] == status
        assert p['nccl_debug']['settings'] == (traced if status == 'traced' else {})
    assert run['pass_rows'] == [dict(row, diagnostic_only=True, diagnostic_reasons=[
        f'NCCL debug status: {status}', *row['diagnostic_reasons']]) for row in run_reports[0]['pass_rows']]
    assert len(run['scenarios']) == 48 and all(s['diagnostic_only'] for s in run['scenarios'])
    assert not any('historical_control' in s or 'serving_lookup' in s for s in run['scenarios'])
    assert run['whole_operation_contrasts'] == []


@pytest.mark.parametrize('marked', [True, False], ids=['enabled', 'omitted'])
def test_timing_marker_receipt_controls_primary_comparisons(tmp_path, run_reports, marked):
    write_attempt(tmp_path, 16)
    for name in ('clean', 'isolated'):
        path = tmp_path / name / 'plan.json'
        plan = json.loads(path.read_text())
        if marked:
            plan['config']['record_tuning_spans'] = True
        else:
            del plan['config']['record_tuning_spans']
        path.write_text(json.dumps(plan))
    [run] = run_report_cli(tmp_path / 'report.json', tmp_path)
    assert [p['settings']['record_tuning_spans'] for p in run['passes']] == [marked, marked, True]
    if marked:
        assert len(run['pass_rows']) == 144 and len(run['scenarios']) == 48
        for row in run['pass_rows'] + run['scenarios']:
            assert row['diagnostic_only'] and 'record_tuning_spans enabled on timing pass' in row['diagnostic_reasons']
            assert 'historical_control' not in row and 'serving_lookup' not in row
        assert run['whole_operation_contrasts'] == []
    else:
        for field in ('pass_rows', 'scenarios', 'whole_operation_contrasts'):
            assert run[field] == run_reports[0][field]
        assert sum(not r['diagnostic_only'] for r in run['pass_rows']) == 132
        assert len(run['whole_operation_contrasts']) == 33
        assert sum('historical_control' in r for r in run['scenarios']) == 22


@pytest.mark.parametrize('sweep', ['measurement', 'kernel_sweep'])
def test_delayed_ep16_combine_cannot_lend_its_channels_to_the_next_lane_order(tmp_path, sweep):
    job = definition(16)
    config = worker.pass_benchmark(job, job['passes'][2], tmp_path)
    _, plan = planned(config)
    # The measurement permutation ends in these two combines. In the profiler,
    # three mixed gathers (no ordinary task tuples) lie between them.
    order = pass_order(plan, config['shuffle_seed'], 0) + plan
    indices = range(len(plan)) if sweep == 'measurement' else range(len(plan), len(order))
    a, b = [i for i in indices if order[i][1].name == report.COMBINE and
            order[i][0].name in ('eager_t6144_1', 'eager_t1_6144')]
    assert [order[i][0].name for i in (a, b)] == ['eager_t6144_1', 'eager_t1_6144']
    assert b - a == (1 if sweep == 'measurement' else 4)

    logs = []
    for delayed in (False, True):
        root = tmp_path / ('late' if delayed else 'immediate')
        pending = []
        steps = iter(range(len(order)))

        def write_span(path, data):
            i = next(steps)
            if i in (a, b):
                chan = b'1' if i == a else b'9'
                data = re.sub(rb'(NCCL INFO Reduce:[^\n]*channel\{Lo\.\.Hi\}=\{)\d+',
                              lambda m: m[1] + chan, data)
            if delayed and a <= i <= b:
                pending.append(data)
                data = pending.pop(0) if i == b else b''
            if i == b + 1 and pending:
                with path.open('ab') as stream:
                    stream.write(b''.join(pending))
                pending.clear()
            return append_span(path, data)

        write_attempt(root, 16, write_span)
        assert not pending
        [run] = run_report_cli(root / 'report.json', root)
        for lane, channel in [([6144, 1], 1), ([1, 6144], 9)]:
            obs = next(r[sweep] for r in run['tuning'] if r['arm'] == report.COMBINE and r['lanes'] == lane)
            if delayed:
                assert obs['status'] == 'unobserved' and obs['invocations'] == []
            else:
                assert obs['status'] == 'matched'
                assert {tuple(t['channel_range']) for inv in obs['invocations'] for t in inv['tasks']} == {(channel, 15)}
        logs.append((root / 'tuning/nccl.node.123.log').read_bytes())
    assert logs[0] == logs[1]


def test_report_cli_contains_invalid_byte_and_missing_file_to_their_spans(tmp_path, run_reports):
    write_attempt(tmp_path, 16)
    path = tmp_path / 'tuning/measurements.jsonl'
    measurements = list(report.records(path))
    # Adjacent mixed Reduce spans have observable tasks on both sides of the file boundary.
    i = next(i for i, r in enumerate(measurements) if (r['scenario'], r['call']) == ('eager_t6144_1', report.COMBINE))
    damaged, following = (r['tuning_log_span'] for r in measurements[i:i + 2])
    assert damaged['end'] == following['begin']
    with (path.parent / damaged['file']).open('r+b') as log:
        log.seek(damaged['begin'])
        assert log.read(1) == b'p'
        log.seek(damaged['begin'])
        log.write(b'\xff')
    missing = next(r['tuning_log_span'] for r in measurements if (r['scenario'], r['call']) == ('graph_t1', report.GROUPED))
    missing['file'] = 'nccl.not-copied.log'
    path.write_text(''.join(json.dumps(r) + '\n' for r in measurements))

    [run] = run_report_cli(tmp_path / 'report.json', tmp_path)
    intact = run_reports[0]
    for field in ('pass_rows', 'scenarios', 'whole_operation_contrasts'):
        assert run[field] == intact[field]
    for span, reason in [(damaged, 'Invalid UTF-8'), (missing, 'missing from the downloaded attempt')]:
        observation = next(s['measurement'] for s in run['tuning'] if s['measurement']['span'] == span)
        assert observation['status'] == 'unobserved' and observation['invocations'] == []
        assert reason in observation['reason']
    assert run['tuning'][i + 1] == intact['tuning'][i + 1]
    assert run['tuning'][i + 1]['measurement']['invocations'][0]['channel_evidence'] == 'observed'


@pytest.mark.parametrize('lead_in', [b'', b'pod:123:456 [0] NCCL INFO diagnostic\n'],
                         ids=['marker-on-shared-line', 'marker-on-independent-line'])
def test_shared_newline_damage_requires_an_independent_complete_start_marker(tmp_path, run_reports, lead_in):
    write_attempt(tmp_path, 16, lambda path, data: append_span(path, lead_in + data))
    records = list(report.records(tmp_path / 'tuning/measurements.jsonl'))
    previous, following = records[-2:]
    assert [r['scenario'] for r in (previous, following)] == ['eager_t6144_1', 'eager_t1_6144']
    damaged, intact = [r['tuning_log_span'] for r in (previous, following)]
    assert damaged['end'] == intact['begin']
    with (tmp_path / 'tuning' / damaged['file']).open('r+b') as log:
        log.seek(damaged['end'] - 1)
        assert log.read(1) == b'\n'
        log.seek(damaged['end'] - 1)
        log.write(b'\xff')
    [run] = run_report_cli(tmp_path / 'report.json', tmp_path)
    assert run['pass_rows'] == run_reports[0]['pass_rows']
    a, b = [r['measurement'] for r in run['tuning'][-2:]]
    assert a['status'] == 'unobserved' and a['invocations'] == [] and 'Incomplete' in a['reason']
    if lead_in:
        assert b['status'] == 'matched' and b['invocations'] == run_reports[0]['tuning'][-1]['measurement']['invocations']
    else:
        assert b['status'] == 'unobserved' and b['invocations'] == [] and 'complete log line' in b['reason']


@pytest.mark.parametrize('offset', [None, 0])
def test_invalid_tuning_path_is_a_hard_error_even_if_file_absent(tmp_path, offset):
    with pytest.raises(ValueError, match='Invalid rank-zero tuning filename'):
        tuning.decode_span(tmp_path, dict(file='../outside.log', begin=offset, end=offset), None, {}, 'measurement', (9, 10))


@pytest.mark.parametrize('ep', [16, 32])
def test_benchmark_records_rank_zero_case_boundaries_for_both_sweeps(tmp_path, monkeypatch, ep):
    from frontier.profiling.collectives import vllm_collective_benchmark as bench

    job = definition(ep)
    config = worker.pass_benchmark(job, job['passes'][2], tmp_path)
    _, plan = planned(config)
    plan_keys = [(s.name, c.name) for s, c in plan]
    path = tmp_path / 'benchmark.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, 'argv', ['benchmark', '--vllm_version', 'step-5-preview', '--config', str(path)])
    monkeypatch.setenv('NCCL_DEBUG_FILE', str(tmp_path / 'nccl.%h.%p.log'))
    monkeypatch.setattr(bench.socket, 'gethostname', lambda: 'node0.example')
    log = tmp_path / f'nccl.node0.{bench.os.getpid()}.log'
    log.write_bytes(b'outside all spans\n')

    class Runner:
        rank = 0
        instance_cpu = None
        torch = SimpleNamespace(distributed=SimpleNamespace(barrier=lambda **kw: None))

        def __init__(self, parallel, settings, **kwargs):
            assert settings['record_tuning_spans'] is True

        def attest_runtime(self, *, vllm_version, **kw):
            from frontier.config.vllm_versions import VLLM_VERSIONS
            from frontier.profiling.common.worker_attestation import attest_worker_runtime
            from frontier.provenance.contract import DeclaredInstrumentation

            spec = VLLM_VERSIONS[vllm_version]
            versions = {
                'vllm': spec.installed_version,
                'torch': '2.9.0',
                'torch_cuda': '12.8',
                'torch_hip': None,
                'triton': '3.5.1',
                'flashinfer-python': '0.6.4',
                'flashinfer': '0.6.4',
                'deep_gemm': '2.1.0',
                'amd-aiter': None,
                'aiter': None,
            }
            return attest_worker_runtime(
                vllm_version_label=vllm_version,
                op_family='collectives',
                mode='native',
                executed_provider='vllm_group_coordinator',
                declared_instrumentation=DeclaredInstrumentation(
                    kind='collective_observer', hooks=('CollectiveRunner',)
                ),
                worker_kind='torchrun_rank',
                global_rank=0,
                local_rank=0,
                platform='cuda',
                runtime_versions=versions,
                device_name='NVIDIA H200',
                device_capability='9.0',
                device_uuid='GPU-0',
            ).to_dict()

        def gather_world(self, value):
            return [value]

        def participates(self, c, s):
            assert c.group == 'ep'
            assert all(CollectiveRunner.participates(SimpleNamespace(instance_rank=r), c, s) for r in range(ep))
            return True

        def tuning_marker(self, c, nbytes):
            with log.open('ab') as stream:
                stream.write(line('AllReduce', nbytes))

        def communicators(self):
            return {}

        def measure(self, s, c):
            with log.open('a') as stream:
                stream.write(s.name + ':measurement\n')
            return {'scenario': s.name, 'call': c.name}

        def kernel_names(self, c, s, directory):
            with log.open('a') as stream:
                stream.write(s.name + ':kernels\n')
            self._last_kernel_evidence = {}
            return []

    monkeypatch.setattr(bench, 'CollectiveRunner', Runner)
    monkeypatch.setattr(bench, 'check_vllm_version', lambda version: None)
    monkeypatch.setattr(bench, 'write_summaries', lambda *args: None)
    bench.main()
    for sweep, filename in [('measurement', 'measurements.jsonl'), ('kernels', 'kernels.jsonl')]:
        rows = list(report.records(tmp_path / filename))
        assert {(r['scenario'], r['call']) for r in rows} == set(plan_keys)
        for r in rows:
            span = r['tuning_log_span']
            assert span['file'] == log.name
            case_index = plan_keys.index((r['scenario'], r['call']))
            start = 9 + 2 * (case_index + len(plan) * int(sweep == 'kernels'))
            assert log.read_bytes()[span['begin']:span['end']] == framed(
                (start, start + 1), f"{r['scenario']}:{sweep}\n".encode())

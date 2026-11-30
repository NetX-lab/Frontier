"""CPU fixtures for the four-arm report. NCCL text below is synthetic."""

import csv
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.profiling.collectives.vllm_collective_benchmark import CollectiveRunner, pass_order, tuning_log_span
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


def append_span(path, data):
    with tuning_log_span(path) as record:
        with path.open('ab') as stream:
            stream.write(data)
    return record


def test_malformed_case_rejects_the_entire_span_without_borrowing_from_the_next(tmp_path):
    job = definition(16)
    config = worker.pass_benchmark(job, job['passes'][2], tmp_path)
    call = next(c for s, c in planned(config)[1] if (s.name, c.name) == ('graph_t1', report.GROUPED))
    path = tmp_path / 'nccl.node.123.log'
    with tuning_log_span(path) as absent:
        pass
    missing = tuning.decode_span(tmp_path, absent['tuning_log_span'], call, config, 'measurement')
    assert missing['status'] == 'unobserved' and 'file absent' in missing['reason']
    path.write_bytes(line('AllReduce', 8))
    valid = WARMUP + WARMUP_END + CAPTURE + 3 * ALIGN
    spans = [append_span(path, data)['tuning_log_span'] for data in (
        valid.replace(line('AllGather', 48, 1, 2), b''), valid + ALIGN,
        valid.replace(b'AllGather: 24', b'Reduce: 24', 1),
        valid.replace(b'AllGather: 48', b'AllGather: 24', 1),
        valid.replace(WARMUP_END, b''), valid + WARMUP_END, valid)]
    for span in spans[:-1]:
        result = tuning.decode_span(tmp_path, span, call, config, 'measurement')
        assert result['status'] == 'unobserved' and result['invocations'] == []
    warmup, capture = tuning.decode_span(tmp_path, spans[-1], call, config, 'measurement')['invocations']
    assert [w['tensor'] for w in warmup['tasks']] == ['topk_weights', 'topk_ids', 'hidden_states']
    assert [(t['bytes'], t['channel_range']) for t in warmup['tasks']] == [(24, [0, 0]), (48, [1, 2]), (8192, [2, 7])]
    assert (warmup['phase'], capture['phase']) == ('warmup', 'capture')
    assert capture['tasks'][0] == dict(tensor='hidden_states', operation='AllGather', bytes=8192,
                                       algorithm='RING', protocol='LL128', channel_range=[4, 15])


def test_repeated_capture_hidden_cannot_replace_a_missing_warmup_hidden(tmp_path):
    job = definition(16)
    config = worker.pass_benchmark(job, job['passes'][2], tmp_path)
    call = next(c for s, c in planned(config)[1] if (s.name, c.name) == ('graph_t1', report.GROUPED))
    path = tmp_path / 'nccl.node.123.log'
    path.touch()
    warmup = WARMUP.removesuffix(line('AllGather', 8192, 2, 7))
    capture = line('AllGather', 8192, 4, 15, 'LL128') + CAPTURE
    span = append_span(path, warmup + WARMUP_END + capture + 3 * ALIGN)['tuning_log_span']
    result = tuning.decode_span(tmp_path, span, call, config, 'measurement')
    assert result['status'] == 'unobserved' and result['invocations'] == []
    assert 'warmup' in result['reason']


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


def write_attempt(root, ep):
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
                        r.update(append_span(log, synthetic_trace(s, c)[0]))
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
            for s, c in plan:
                mixed_gather = c.op == 'all_gatherv' and len(set(c.shard_rows)) > 1
                k = dict(scenario=s.name, call=c.name, profiled_calls=config['calls_per_repeat'],
                         kernels=['ncclDevKernel_AllGatherV_RING_LL' if mixed_gather else 'synthetic_kernel'],
                         per_rank_kernel_counts=[1] * ep)
                if name == 'tuning':
                    k.update(append_span(log, synthetic_trace(s, c)[1]))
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
    assert run['pass_rows'] == [dict(row, diagnostic_only=True) for row in run_reports[0]['pass_rows']]
    assert len(run['scenarios']) == 48 and all(s['diagnostic_only'] for s in run['scenarios'])
    assert not any('historical_control' in s or 'serving_lookup' in s for s in run['scenarios'])
    assert run['whole_operation_contrasts'] == []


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


@pytest.mark.parametrize('offset', [None, 0])
def test_invalid_tuning_path_is_a_hard_error_even_if_file_absent(tmp_path, offset):
    with pytest.raises(ValueError, match='Invalid rank-zero tuning filename'):
        tuning.decode_span(tmp_path, dict(file='../outside.log', begin=offset, end=offset), None, {}, 'measurement')


def test_benchmark_records_rank_zero_case_boundaries_for_both_sweeps(tmp_path, monkeypatch):
    from frontier.profiling.collectives import vllm_collective_benchmark as bench

    job = definition(16)
    config = worker.pass_benchmark(job, job['passes'][2], tmp_path)
    config['grid'] = {'graph_tokens_per_lane': [1, 8], 'calls': [report.HIDDEN]}
    path = tmp_path / 'benchmark.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, 'argv', ['benchmark', '--config', str(path)])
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

        def communicators(self):
            return {}

        def measure(self, s, c):
            with log.open('a') as stream:
                stream.write(s.name + ':measurement\n')
            return {'scenario': s.name}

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
        assert {r['scenario'] for r in rows} == {'graph_t1', 'graph_t8'}
        for r in rows:
            span = r['tuning_log_span']
            assert span['file'] == log.name
            assert log.read_bytes()[span['begin']:span['end']].decode() == f"{r['scenario']}:{sweep}\n"

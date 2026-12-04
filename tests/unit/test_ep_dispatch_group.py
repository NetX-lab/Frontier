"""The three EP tensors have one price and leave the trace payload unchanged."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from frontier.operators.families import get_comm_operator
from frontier.operators.sequence_parallel_moe import ep_dispatch_group_bytes, ep_widths, ep_workload
from frontier.types import ClusterType
from tests.unit.test_collective_scaling_factors import backend as fixed_backend
from tests.unit.test_collective_sim_single_server_route import TP_TABLE, _htsim, _write_table, htsim_calls
from tests.unit.test_comm_operator_families import _moe_predictor, _predictor
from tests.unit.test_measured_cc_backend import _row
from tests.unit.test_sequence_parallel_moe_comm import context, measured_backend

DISPATCH = 'expert_parallel_alltoall_dispatch'
SIZES = (12288, 32, 32)
FACTOR = {'decode_ep_allgather': 2.0}
BINARY = Path(__file__).resolve().parents[2] / 'frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp'


@pytest.mark.parametrize('name', [DISPATCH, 'dsv4_ep_dispatch_allgather'])
def test_group_and_trace_use_the_same_physical_bytes(name):
    ctx = context(1, lanes=[1, 2, 7, 8])
    assert ep_dispatch_group_bytes(name, 'allgather', ctx) == SIZES
    workload = ep_workload(name, ctx.model_config, 8, ep_widths(ctx))
    assert set(workload) == {'collective', 'tensor_shape', 'tensor_dtype', 'data_size_bytes', 'base_size_bytes',
                             'dtype', 'dtype_bytes', 'byte_scope', 'source_sp_rows'}
    assert workload['source_sp_rows'] == (1, 1, 1, 1)
    assert workload['base_size_bytes'] == workload['data_size_bytes'] == sum(SIZES)


@pytest.mark.parametrize('name,alias,lanes', [
    ('expert_parallel_alltoall_combine', 'allgather', [1]*4), (DISPATCH, 'alltoall', [1]*4),
    (DISPATCH, 'allgather', [1, 2, 7, 9]), (DISPATCH, 'allgather', [0]*4),
])
def test_group_only_for_positive_equal_dispatch_shards(name, alias, lanes):
    assert ep_dispatch_group_bytes(name, alias, context(1, lanes=lanes)) is None


@pytest.mark.parametrize('factory', [_predictor, _moe_predictor])
def test_both_predictors_call_the_backend_group_method(factory):
    predictor, ctx = factory(), context(1)
    group = Mock(return_value=9.0)
    predictor._cc_backend = SimpleNamespace(measured_backend_for=lambda *_: None, predict_allgather_group=group)
    assert predictor._predict_comm_operator_with_context(get_comm_operator(DISPATCH), ctx) == 9.0
    group.assert_called_once_with(tensor_bytes=SIZES, num_devices=32, comm_domain='EP', cluster_type=ctx.cluster_type)


@pytest.mark.parametrize('factory,dummy,error', [
    (_predictor, True, None), (_predictor, False, RuntimeError),
    (_moe_predictor, True, NotImplementedError), (_moe_predictor, False, NotImplementedError),
])
def test_no_backend_keeps_predictor_specific_behavior(factory, dummy, error):
    predictor = factory()
    predictor._cc_backend = None
    predictor._enable_dummy_mode = dummy
    predictor._dummy_execution_time = .14
    operator, ctx = get_comm_operator(DISPATCH), context(1)
    if error:
        with pytest.raises(error):
            predictor._predict_comm_operator_with_context(operator, ctx)
    else:
        assert predictor._predict_comm_operator_with_context(operator, ctx) == .14


def test_operator_measured_lookup_is_one_original_row():
    predictor = _predictor()
    measured = predictor._cc_backend = measured_backend()
    reference = measured.predict_allgather(sum(SIZES), 32, comm_domain='EP')
    measured._lookup = Mock(wraps=measured._lookup)
    assert predictor._predict_comm_operator_with_context(get_comm_operator(DISPATCH), context(1)) == reference
    measured._lookup.assert_called_once_with(measured._curves, ('all_gatherv', 'ep', 32, None), sum(SIZES))


def test_default_backend_scales_the_original_scalar_once():
    backend = fixed_backend(ClusterType.DECODE, FACTOR)
    backend._predict_allgather = Mock(return_value=.123)
    assert (backend.predict_allgather_group(SIZES, 16, comm_domain='EP')
            == backend.predict_allgather(sum(SIZES), 16, comm_domain='EP') == .246)
    assert all(call.args == (sum(SIZES), 16, None, 'EP') for call in backend._predict_allgather.call_args_list)
    assert backend._predict_allgather.call_count == 2
    with pytest.raises(ValueError, match='positive exact integers'):
        backend.predict_allgather_group((1, 0), 16, comm_domain='EP')


def test_one_server_measured_group_scales_one_lookup(tmp_path, htsim_calls):
    row = dict(_row(size=sum(SIZES), time_us=11), call='moe_dispatch_all_gatherv', op='all_gatherv', group='ep',
               group_ranks=json.dumps([list(range(8))]))
    backend = _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=_write_table(tmp_path/'table.csv', [row]),
                     factors=FACTOR, single_server_price_source='measured')
    measured = backend._single_server_backend
    measured._lookup = Mock(wraps=measured._lookup)
    assert backend.predict_allgather_group(SIZES, 8, comm_domain='EP') == pytest.approx(.022)
    measured._lookup.assert_called_once_with(measured._curves, ('all_gatherv', 'ep', 8, None), sum(SIZES))
    assert backend.allgather_group_diagnostics(SIZES, 8, 'EP') == {}
    assert htsim_calls == []


def test_one_participant_and_invalid_bytes_do_not_enter_routing_or_cache(tmp_path, htsim_calls, monkeypatch):
    backend = _htsim(tmp_path, servers=4, attn_tp=8, attn_dp=4, table=TP_TABLE)
    assert backend.predict_allgather_group((1, 2), 32, comm_domain='EP') == 7
    stats = backend.get_prediction_cache_stats()
    for name in ('measured_backend_for', '_resolve_participants', '_predict_for_participants'):
        monkeypatch.setattr(backend, name, Mock(side_effect=AssertionError(name)))
    assert backend.predict_allgather_group([1, 2], 1, comm_domain='EP') == 0
    for count, payload in [(1, []), (32, (True, 2)), (32, (False, 2))]:
        with pytest.raises(ValueError, match='positive exact integers'):
            backend.predict_allgather_group(payload, count, comm_domain='EP')
    with pytest.raises(ValueError, match='num_devices'):
        backend.predict_allgather_group([], 0, comm_domain='EP')
    assert len(htsim_calls) == 1 and backend.get_prediction_cache_stats() == stats


@pytest.mark.skipif(not BINARY.is_file(), reason='requires built collective-sim')
def test_operator_through_runner_spec_and_ordered_cache(tmp_path, monkeypatch):
    predictor = _predictor()
    backend = predictor._cc_backend = _htsim(tmp_path, servers=4, attn_tp=8, attn_dp=4, table=TP_TABLE,
        factors=FACTOR, scenario_profile='h200_rail', nchannels=16, runner_stop_on_finished=True)
    from collective_sim_core import predictor as htsim_predictor
    run = htsim_predictor.run_htsim_runner
    observations = []

    def record(**kwargs):
        result = run(**kwargs)
        observations.append((kwargs['spec']['collective'], result, (Path(kwargs['out_dir'])/'tm.cm').read_bytes()))
        return result

    monkeypatch.setattr(htsim_predictor, 'run_htsim_runner', record)
    price = predictor._predict_comm_operator_with_context(get_comm_operator(DISPATCH), context(1))
    alternate = (sum(SIZES)//2,)*2
    second = backend.predict_allgather_group(alternate, 32, comm_domain='EP')
    assert backend.predict_allgather_group(list(SIZES), 32, comm_domain='EP') == price
    stats = backend.get_prediction_cache_stats()
    assert (stats['requests'], stats['hits'], stats['misses']) == (3, 1, 2)
    assert {key[1] for key in backend._prediction_cache} == {SIZES, alternate}
    assert [obs[0]['tensor_bytes'] for obs in observations] == [list(SIZES), list(alternate)]
    assert all(spec['protocol_source'] == raw['protocol_source'] == 'tuning_record' for spec, raw, _ in observations)
    assert price == pytest.approx(2 * observations[0][1]['makespan_us'] / 1000)
    assert price != second and observations[0][2] != observations[1][2]

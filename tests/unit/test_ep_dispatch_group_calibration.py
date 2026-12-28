"""Dispatch shape evidence, held-out rows and group diagnostics of the calibration command."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from tests.comparison.calibration import htsim_collective_error as tool
from tests.unit.test_collective_sim_single_server_route import _write_table
from tests.unit.test_ep_dispatch_group import BINARY

ROOT = Path(__file__).resolve().parents[2]
CALL = 'moe_dispatch_all_gatherv'
GROUP = 'predict_allgather_group'
RANKED = 'predict_ranked_collective'
SHAPE = dict(columns='4096/6/6', dtypes='bfloat16;float32;int64')


def table(device):
    return ROOT / f'data/profiling/vllm/v0.28.0/network/{device}_dgx/summary.csv'


def calls(device, lines):
    path = table(device)
    source = tool.DispatchShapeSource(path, hashlib.sha256(path.read_bytes()).hexdigest())
    with path.open(newline='') as stream:
        return {i: tool.map_row(i, row, {}, source) for i, row in enumerate(csv.DictReader(stream), 2) if i in lines}


def test_shipped_h800_dispatches_price_physical_rows_and_keep_the_holdout_note():
    held_out = (77, 248, 347, 466, 667, 790)
    selected = calls('h800', (*held_out, 21, 10))
    for i in held_out:
        row = selected[i]
        assert (row.method, row.arguments['tensor_bytes'], row.note) == (GROUP, (12288, 32, 32), tool.SINGLE_ACTIVE_ROW)
    assert selected[21].method == GROUP and selected[21].arguments['tensor_bytes'] == (393216, 1024, 1024)
    assert selected[10].method == RANKED and selected[10].note == tool.SINGLE_ACTIVE_ROW
    assert selected[10].arguments['rank_tensor_bytes'] == ((1572864, 4096, 4096),) * 8 + ((12288, 32, 32),) * 24


def test_shipped_h200_equal_and_unequal_dispatches():
    equal, unequal = calls('h200', (6, 12)).values()
    assert equal.method == unequal.method == RANKED
    assert equal.arguments['cuda_graph'] and not unequal.arguments['cuda_graph']
    assert equal.arguments['rank_tensor_bytes'] == ((16384, 48, 96),) * 16
    assert unequal.arguments['rank_tensor_bytes'] == ((6291456, 18432, 36864),) * 8 + ((8192, 24, 48),) * 8


def clean_row(**changes):
    # Shape of graph_t8 in the typed EP16 table; timing is arbitrary in these routing tests.
    return dict(dict(scenario='graph_t8', call=CALL, op='all_gatherv', group='ep', group_size='16',
                     cuda_graph='True', tokens_per_dp_rank='8/8', max_input_bytes='8264',
                     max_output_bytes='132224', last_entry_median_us='10', **SHAPE), **changes)


def sample_table(tmp_path, rows):
    directory = tmp_path/'v0.28.0/network/h200_dgx'
    directory.mkdir(parents=True)
    return _write_table(directory/'summary.csv', rows, device_sku='h200')


def price(path, tmp_path, **settings):
    return tool.price_table(str(path), 'h200', True, str(tmp_path/'runner'), None, settings)['results']


@pytest.mark.parametrize('mutation,detail', [
    ('no_source', 'dispatch needs'), ('wrong_digest', 'sha256'), ('wrong_call', 'does not match'),
    ('no_entry', 'dispatch_call'), ('typed_size', 'max_input_bytes'), ('bound_size', 'max_input_bytes'),
    ('partial_shape', 'dtypes'), ('zero_width', 'positive columns'), ('two_types', 'dtypes'),
    ('unknown_type', 'unknown'), ('group_size', 'group size'), ('negative_lane', 'non-negative'),
])
def test_inconsistent_shape_names_the_table_and_physical_line(tmp_path, mutation, detail):
    row = clean_row()
    if mutation in ('no_source', 'wrong_digest', 'wrong_call', 'no_entry', 'bound_size'):
        del row['columns'], row['dtypes']
    if mutation in ('typed_size', 'bound_size'):
        row['max_input_bytes'] = '8265'
    if mutation == 'partial_shape':
        del row['dtypes']
    row.update(dict(zero_width={'columns': '0/6/6'}, two_types={'dtypes': 'bfloat16;float32'},
                    unknown_type={'dtypes': 'unknown;float32;int64'}, group_size={'group_size': '15'},
                    negative_lane={'tokens_per_dp_rank': '8/-1'}).get(mutation, {}))
    path = sample_table(tmp_path, [row])
    path.write_text(path.read_text().replace('\n', '\n\n', 1))
    if mutation in ('wrong_digest', 'wrong_call', 'no_entry', 'bound_size'):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance = dict(sha256='0'*64 if mutation == 'wrong_digest' else digest)
        if mutation != 'no_entry':
            provenance['dispatch_call'] = dict(call='other' if mutation == 'wrong_call' else CALL, **SHAPE)
        path.with_name('summary_provenance.json').write_text(json.dumps(provenance))
    with pytest.raises(ValueError) as exc:
        price(path, tmp_path)
    assert f'{path}: line 3:' in str(exc.value) and detail in str(exc.value)


@pytest.mark.parametrize('call', ['moe_dispatch_packed_all_gatherv', 'moe_dispatch_hidden_all_gatherv'])
def test_controls_keep_the_existing_scalar_call(call):
    row = clean_row(call=call)
    mapped = tool.map_row(2, row, {}, tool.DispatchShapeSource(Path('h200_dgx/typed.csv'), ''))
    assert mapped.method == 'predict_allgather' and mapped.arguments['data_size_bytes'] == 8264


@pytest.mark.skipif(not BINARY.is_file(), reason='requires built collective-sim')
def test_rows_report_the_same_profile_after_a_cache_hit(tmp_path, monkeypatch):
    row = clean_row()
    path = sample_table(tmp_path, [row, clean_row(call='moe_dispatch_packed_all_gatherv'), row])
    instances = []
    make_backend = tool.CollectiveSimCCBackend

    def capture(*args):
        backend = make_backend(*args)
        instances.append(backend)
        return backend

    monkeypatch.setattr(tool, 'CollectiveSimCCBackend', capture)
    results = price(path, tmp_path, scenario_profile='h200_rail', nchannels=16, network_linkspeed_mbps=200000)
    [backend] = instances
    stats = backend.get_prediction_cache_stats()
    assert (stats['requests'], stats['hits'], stats['misses']) == (3, 1, 2)
    assert [r['method'] for r in results] == [RANKED, 'predict_allgather', RANKED]
    assert [r['protocol_source'] for r in results] == ['tuning_record', '', 'tuning_record']
    assert [r['overridden_hardware_fields'] for r in results] == [
        'network.cwnd,network.linkspeed_mbps', '', 'network.cwnd,network.linkspeed_mbps',
    ]
    assert results[0]['predicted_us'] == results[2]['predicted_us']
    for i in (0, 2):
        assert results[i]['call'] == CALL and results[i]['cuda_graph']
        assert results[i]['ranked_mode'] == 'uniform_grouped'
        assert results[i]['tensor_bytes'] == '' and json.loads(results[i]['rank_tensor_bytes']) == [[8192, 24, 48]] * 16
    assert results[1]['tensor_bytes'] == ''

    pinned_cwnd = price(path, tmp_path / 'pinned', scenario_profile='h200_rail', nchannels=16,
                        network_linkspeed_mbps=200000, network_cwnd=64)
    assert [r['overridden_hardware_fields'] for r in pinned_cwnd] == [
        'network.linkspeed_mbps', '', 'network.linkspeed_mbps',
    ]


@pytest.mark.skipif(not (BINARY.parents[2] / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
def test_measured_group_rows_have_no_protocol_source(tmp_path):
    path = sample_table(tmp_path, [clean_row(group_size='8', tokens_per_dp_rank='4/4', max_output_bytes='66112',
        cuda_graph='False', scenario='eager_uniform', group_ranks=json.dumps([list(range(8))]))])
    [result] = price(path, tmp_path, single_server_price_source='measured', summary_csv_path=str(path),
                     scenario_profile='h200_rail', nchannels=16)
    assert result['method'] == GROUP and result['predicted_us'] == 10
    assert result['protocol_source'] == result['overridden_hardware_fields'] == ''

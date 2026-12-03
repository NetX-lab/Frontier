"""All-to-Allv uses source-local EP routing counts and the physically placed group."""
from collections import UserList
import csv
from pathlib import Path

import pytest

from frontier.cc_backend import MeasuredCCOutOfRangeError
from frontier.moe_ep_workload import (
    build_all_to_allv_matrix, build_contiguous_expert_ownership, materialize_layer_ep_workload,
)
from tests.unit.test_collective_sim_single_server_route import TP_TABLE, _htsim

SIM = Path(__file__).resolve().parents[2] / 'frontier/cc_backend/backends/collective-sim'


def test_routing_matrix_uses_each_sources_counts_and_leaves_local_assignments_out():
    # Six experts, two per rank. Each row is a different source's assignments to all six experts.
    counts = ((1, 2, 1, 4, 3, 1), (2, 0, 1, 1, 0, 0), (0, 3, 2, 1, 2, 0))
    ownership = build_contiguous_expert_ownership(6, 3)
    sources = [materialize_layer_ep_workload(
        routing_ratios={i: count / sum(row) for i, count in enumerate(row)},
        target_replica_id=0, global_layer_id=2, routing_token_count=sum(row) // 2, router_topk=2,
        total_expert_num=6, moe_expert_parallel_size=3, expert_to_ep=ownership,
    ) for row in counts]
    matrix = build_all_to_allv_matrix(sources, bytes_per_token=8)
    assert matrix == ((0, 40, 32), (16, 0, 0), (24, 24, 0))
    assert tuple(map(sum, matrix)) == (72, 16, 48)  # off-rank bytes sent
    assert tuple(map(sum, zip(*matrix))) == (40, 64, 32)  # off-rank bytes received
    assert all(matrix[i][i] == 0 for i in range(3))
    with pytest.raises(ValueError, match='one source-local routing result per EP rank'):
        build_all_to_allv_matrix(sources[:1], 8)


@pytest.mark.skipif(not (SIM / 'sim/datacenter/htsim_ndp').is_file(), reason='build htsim_ndp')
@pytest.mark.parametrize('order,ranks', [('TP,CP,DP,EP', [0, 1, 2, 3]), ('DP,TP,CP,EP', [0, 2, 1, 3])])
def test_cross_server_matrix_reaches_htsim_and_cache_keeps_the_placement(tmp_path, order, ranks):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2,
                     table=TP_TABLE, single_server_price_source='measured', placement_order=order, runner_end_us=10_000)
    # Same total, same group, different pairs: two parallel NICs or one NIC.
    matrix = UserList(UserList([0] * 4) for _ in ranks)
    src, dst = ranks.index(1), ranks.index(2)
    matrix[0][dst] = matrix[src][3] = 256 * 1024
    parallel_ms = backend.predict_all_to_allv(matrix, comm_domain='EP')
    matrix[0][dst] *= 2
    matrix[src][3] = 0
    serial_ms = backend.predict_all_to_allv(matrix, comm_domain='EP')
    assert serial_ms > parallel_ms > 0
    assert (tmp_path / 'runner/tm.cm').read_text().splitlines() == [
        'Nodes 4', 'Connections 1', 'Triggers 0', '0->2 id 1 start 0 size 524288',
    ]
    assert backend.predict_all_to_allv(matrix, comm_domain='EP') == serial_ms
    stats = backend.get_prediction_cache_stats()
    assert (stats['misses'], stats['hits']) == (2, 1)
    matrix[src][3] = False  # False hashes like the cached zero; validate before lookup
    with pytest.raises(ValueError, match='non-negative integer'):
        backend.predict_all_to_allv(matrix, comm_domain='EP')


@pytest.mark.skipif(not (SIM / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
@pytest.mark.parametrize('order', ['TP,TP,EP', 'TP,EP'])
def test_omitting_active_dp_fails_before_placing_matrix_or_scalar(tmp_path, monkeypatch, order):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2,
                     table=TP_TABLE, single_server_price_source='measured', placement_order=order)
    # Both routes depend on the group. No rank may be constructed from this placement.
    monkeypatch.setattr(backend, '_build_participant_ranks', lambda **kw: pytest.fail('built invalid ranks'))
    matrix = [[0] * 4 for _ in range(4)]
    matrix[0][2] = 65536
    with pytest.raises(ValueError, match='DP.*not in placement_order'):
        backend.predict_all_to_allv(matrix, comm_domain='EP')
    with pytest.raises(ValueError, match='DP.*not in placement_order'):
        backend.predict_all_to_all(65536, 4, comm_domain='EP')


@pytest.mark.skipif(not (SIM / 'sim/datacenter/htsim_ndp').is_file(), reason='build htsim_ndp')
@pytest.mark.parametrize('order', ['TP,CP,DP,EP', 'TP,DP'])
def test_shared_ep_placement_needs_only_active_physical_dimensions(tmp_path, order):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2,
                     table=TP_TABLE, single_server_price_source='measured', placement_order=order)
    matrix = [[0] * 4 for _ in range(4)]
    matrix[0][2] = 65536
    assert backend._resolve_participants('EP', 4)[2] == (0, 1, 2, 3)
    assert backend.predict_all_to_allv(matrix, comm_domain='EP') == 0.0040704
    assert (tmp_path / 'runner/tm.cm').read_text().splitlines()[-1] == '0->2 id 1 start 0 size 65536'


@pytest.mark.skipif(not (SIM / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
@pytest.mark.parametrize('order', ['TP,CP,DP,EP', 'TP,DP'])
def test_size_one_domain_has_no_two_participant_collective(tmp_path, order):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2,
                     table=TP_TABLE, single_server_price_source='measured', placement_order=order)
    assert backend.predict_all_to_all(65536, 1, comm_domain='CP') == 0.0
    with pytest.raises(ValueError, match='CP has effective size 1; requested 2 participants'):
        backend.predict_all_to_all(65536, 2, comm_domain='CP')
    assert not list((tmp_path / 'runner').iterdir())


@pytest.mark.skipif(not (SIM / 'sim/datacenter/htsim_ndp').is_file(), reason='build htsim_ndp')
@pytest.mark.parametrize('mtu,expected_ms', [(4096, 0.0025664), (65471, 0.0050214), (0, None),
                                              (65472, None), (65535, None), (65537, None), (4294971392, None)])
def test_cross_server_price_requires_representable_ndp_mtu(tmp_path, mtu, expected_ms):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2, table=TP_TABLE,
                     placement_order='TP,DP', network_mtu=mtu, runner_end_us=100)
    matrix = [[0] * 4 for _ in range(4)]
    matrix[0][2] = 4096
    if expected_ms is None:
        with pytest.raises(RuntimeError, match=f"Invalid -mtu '{mtu}': NDP payload"):
            backend.predict_all_to_allv(matrix, comm_domain='EP')
        assert backend.get_prediction_cache_stats()['resident_entries'] == 0
    else:
        assert backend.predict_all_to_allv(matrix, comm_domain='EP') == expected_ms


@pytest.mark.skipif(not (SIM / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
@pytest.mark.parametrize('source,error', [('measured', MeasuredCCOutOfRangeError), ('htsim', ValueError)])
@pytest.mark.parametrize('order', ['TP,CP,DP,EP', 'TP,TP,CP,DP,EP'])
def test_one_server_group_fails_without_a_matrix_measurement(tmp_path, source, error, order):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2,
                     table=TP_TABLE, single_server_price_source=source, placement_order=order)
    assert backend._resolve_participants('ATTN_TP', 2)[2] == (0, 1)
    with pytest.raises(error, match='all-to-allv.*(measurement|measured)'):
        backend.predict_all_to_allv([[0, 12], [7, 0]], comm_domain='ATTN_TP')
    assert not list((tmp_path / 'runner').iterdir())
    assert backend.predict_all_to_allv([[0]], comm_domain='ATTN_TP') == 0.0


@pytest.mark.skipif(not (SIM / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
def test_matrix_validation_then_singleton_then_measured_then_htsim_schedule(tmp_path):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2, table=TP_TABLE,
                     single_server_price_source='measured', alltoall_model='pairwise_steps')
    with pytest.raises(ValueError, match='diagonal'):
        backend.predict_all_to_allv([[1]], comm_domain='ATTN_TP')
    with pytest.raises(ValueError, match='square byte matrix'):
        backend.predict_all_to_allv([[0], [7, 0]], comm_domain='ATTN_TP')
    assert backend.predict_all_to_allv(UserList([UserList([0])]), comm_domain='ATTN_TP') == 0
    with pytest.raises(MeasuredCCOutOfRangeError, match='all-to-allv.*measurement'):
        backend.predict_all_to_allv([[0, 12], [7, 0]], comm_domain='ATTN_TP')
    with pytest.raises(ValueError, match='nccl_pairwise'):
        backend.predict_all_to_allv([[0, 12], [7, 0]], comm_domain='ATTN_DP')
    assert not list((tmp_path / 'runner').iterdir())


@pytest.mark.skipif(not (SIM / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
@pytest.mark.parametrize('order,dst', [('TP,CP,DP,EP', 2), ('DP,TP,CP,EP', 1)])
def test_unequal_server_counts_rejected_before_htsim(tmp_path, order, dst):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2, table=TP_TABLE,
                     placement_order=order)
    matrix = [[0] * 3 for _ in range(3)]
    matrix[0][dst] = 4096  # rank 0 -> rank 2 in both [0,1,2] and [0,2,1]
    with pytest.raises(ValueError, match='same number of participants on each server'):
        backend.predict_all_to_allv(matrix, comm_domain='EP')
    assert backend.get_prediction_cache_stats()['requests'] == 0
    assert not list((tmp_path / 'runner').iterdir())


@pytest.mark.skipif(not (SIM / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
@pytest.mark.parametrize('cross_bytes', [0, 32768])
def test_legacy_fabric_cannot_include_local_matrix_entries(tmp_path, cross_bytes):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2, table=TP_TABLE,
                     intra_server_model='legacy_fabric', collective_exclude_intra_server=False)
    matrix = [[0] * 4 for _ in range(4)]
    matrix[0][1], matrix[0][2] = 65536, cross_bytes
    with pytest.raises(ValueError, match='legacy_fabric.*exclude_intra_server=True'):
        backend.predict_all_to_allv(matrix, comm_domain='EP')
    assert not list((tmp_path / 'runner').iterdir())


@pytest.mark.skipif(not (SIM / 'sim/datacenter/htsim_ndp').is_file(), reason='build htsim_ndp')
@pytest.mark.parametrize('config', [{}, {'intra_server_model': 'ignore', 'collective_exclude_intra_server': False}])
def test_excluded_or_ignored_local_matrix_entries_add_no_time(tmp_path, config):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2, table=TP_TABLE,
                     runner_end_us=10_000, **config)
    matrix = [[0] * 4 for _ in range(4)]
    matrix[0][1] = 65536
    assert backend.predict_all_to_allv(matrix, comm_domain='EP') == 0
    matrix[0][2] = 32768
    mixed = backend.predict_all_to_allv(matrix, comm_domain='EP')
    matrix[0][1] = 0
    assert mixed == backend.predict_all_to_allv(matrix, comm_domain='EP') > 0


@pytest.mark.skipif(not (SIM / 'sim/datacenter/htsim_ndp').is_file(), reason='build htsim_ndp')
def test_largest_eager_h200_ep32_heavy_pair_completes_as_one_flow(tmp_path):
    table = TP_TABLE.parent.parent / 'h200_dgx/summary.csv'
    n, gpus = 32, 8
    with table.open(newline='') as stream:
        largest = max(int(r['max_input_bytes']) for r in csv.DictReader(stream)
                      if r['group'] == 'ep' and int(r['group_size']) == n and r['cuda_graph'] == 'False')
    heavy = n * (n - 1) * (largest // (n - 1))
    assert heavy > 2**32
    matrix = [[0] * n for _ in range(n)]
    matrix[0][gpus] = heavy
    backend = _htsim(tmp_path, servers=n // gpus, attn_tp=gpus, attn_dp=n // gpus, table=table,
                     scenario_profile='h200_rail', runner_end_us=400_000)
    assert backend.predict_all_to_allv(matrix, comm_domain='EP') > 0
    assert (tmp_path / 'runner/tm.cm').read_text().splitlines() == [
        f'Nodes {n}', 'Connections 1', 'Triggers 0', f'0->{gpus} id 1 start 0 size {heavy}']

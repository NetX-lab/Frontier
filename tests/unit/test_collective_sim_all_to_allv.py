"""All-to-Allv uses source-local EP routing counts and the physically placed group."""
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
def test_cross_server_matrix_reaches_htsim_and_cache_keeps_the_placement(tmp_path):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2,
                     table=TP_TABLE, single_server_price_source='measured', runner_end_us=10_000)
    # Same total, same group, different pairs: two parallel NICs or one NIC.
    matrix = [[0] * 4 for _ in range(4)]
    matrix[0][2] = matrix[1][3] = 256 * 1024
    parallel_ms = backend.predict_all_to_allv(matrix, comm_domain='EP')
    matrix[0][2] *= 2
    matrix[1][3] = 0
    serial_ms = backend.predict_all_to_allv(matrix, comm_domain='EP')
    assert serial_ms > parallel_ms > 0
    assert (tmp_path / 'runner/tm.cm').read_text().splitlines() == [
        'Nodes 4', 'Connections 1', 'Triggers 0', '0->2 id 1 start 0 size 524288',
    ]
    assert backend.predict_all_to_allv(matrix, comm_domain='EP') == serial_ms
    stats = backend.get_prediction_cache_stats()
    assert (stats['misses'], stats['hits']) == (2, 1)
    matrix[1][3] = False  # False hashes like the cached zero; validate before lookup
    with pytest.raises(ValueError, match='non-negative integer'):
        backend.predict_all_to_allv(matrix, comm_domain='EP')


@pytest.mark.skipif(not (SIM / 'python/collective_sim_core').is_dir(), reason='initialize collective-sim')
@pytest.mark.parametrize('source,error', [('measured', MeasuredCCOutOfRangeError), ('htsim', ValueError)])
def test_one_server_group_fails_without_a_matrix_measurement(tmp_path, source, error):
    backend = _htsim(tmp_path, servers=2, gpus_per_server=2, attn_tp=2, attn_dp=2,
                     table=TP_TABLE, single_server_price_source=source)
    with pytest.raises(error, match='all-to-allv.*(measurement|measured)'):
        backend.predict_all_to_allv([[0, 12], [7, 0]], comm_domain='ATTN_TP')
    assert not list((tmp_path / 'runner').iterdir())
    assert backend.predict_all_to_allv([[0]], comm_domain='ATTN_TP') == 0.0

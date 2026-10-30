"""Check that previously supported empty launches cannot prove active held-out accuracy."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from frontier.config import ReplicaConfig
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame
from tests.integration.step5_pd.moe_curve_coverage import source_counts
from tests.integration.step5_pd.moe_curve_selection import WidthDemands, select_supplement, source_keys

ROOT = Path('/data/ycfeng/tmp/d31_moe_selection_20261030')
TOOL = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_selection.py')
checks = []
for dp in (2, 4):
    replica = ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h200', network_device='h200_dgx',
        attn_tensor_parallel_size=8, attn_dp=dp, moe_tensor_parallel_size=1, moe_expert_parallel_size=8*dp,
        moe_routing_distribution_type='position_cyclic', moe_all2all_backend='allgather_reducescatter')
    position_period = replica.total_expert_num // replica.router_topk
    width = 64
    active = MoERoutingProfileInput(f'active_dp{dp}', tuple(
        MoESourceFrame(lane, (1,)*position_period, tuple(range(position_period)), width, 'standalone_legacy')
        for lane in range(dp)), width*dp, 'operator_curves')
    empty = MoERoutingProfileInput(f'empty_dp{dp}', tuple(
        MoESourceFrame(lane, (), (), width, 'standalone_legacy') for lane in range(dp)), width*dp, 'operator_curves')
    experts = replica.total_expert_num // replica.moe_expert_parallel_size
    vectors = {}
    for item in (active, empty):
        values = source_counts(item, replica)
        vectors[item.moe_input_id] = {rank: tuple(values[index] for index in range(rank*experts, (rank+1)*experts))
            for rank in range(replica.moe_expert_parallel_size)}
    assert all(any(point) for point in vectors[active.moe_input_id].values())
    previous = set(vectors[empty.moe_input_id].values())
    demand = WidthDemands(source_keys=source_keys(active), required_counts=set(vectors[active.moe_input_id].values()),
        supported_counts={('FP8', 'group', 'gemm'): previous, ('BF16', 'group', 'gemm'): previous},
        input_counts=vectors)
    train, heldout, pairs, partitions = select_supplement((active, empty), {width*dp: demand}, replica)
    receipt = partitions[0]['heldout']
    actual_training = set().union(*(set(vectors[item.moe_input_id].values()) for item in train))
    old_unseen = len(set(vectors[empty.moe_input_id].values()) - actual_training)
    assert old_unseen == 1
    assert [item.moe_input_id for item in train] == [active.moe_input_id]
    assert len(pairs) == 1
    assert receipt['unseen_ordered_counts_in_new_training'] == 0
    assert receipt['nonexact_count_check'] == 'NOT_AVAILABLE_FROM_RECORDED_INPUTS'
    assert receipt['active_heldout_candidates_ready'] is False
    assert receipt['estimated_operator_accuracy_verified'] is False
    by_id = {item.moe_input_id: item for item in heldout}
    for left, right in pairs:
        for item in (by_id[left], by_id[right]):
            assert source_counts(item, replica) == source_counts(active, replica)
        assert by_id[left].source_frames != by_id[right].source_frames
    checks.append(dict(dp=dp, status='PASS', source_counts_recomputed=True, previous_empty_vectors=len(previous),
        old_unseen_including_empty=old_unseen, active_unseen=0, source_order_pairs=len(pairs),
        expected_selection_status='INSUFFICIENT_EVIDENCE', receipt=receipt))
result = dict(status='PASS', purpose='CONSTRUCTED_ACTIVE_EMPTY_REVIEW_COUNTEREXAMPLE_ONLY', checks=checks,
    tool_sha256=hashlib.sha256(TOOL.read_bytes()).hexdigest(), python=sys.version,
    native_measurements=False, canonical_position_schedule_coverage=False, price_publication=False,
    finished_at_utc=datetime.now(timezone.utc).isoformat())
(ROOT/'empty06.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))

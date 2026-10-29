"""Bounded CPU witnesses for the proposed operator input contract; no timing."""
import json
import math
import platform
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from frontier.moe_load_imbalance import MoELoadImbalanceInput, MOE_LOAD_IMBALANCE_FEATURES
from frontier.moe_routing_policy import SourceLaneRouting, TokenInterval, WaveRoutingSource, position_cyclic_expert_counts
from frontier.moe_ep_workload import build_contiguous_expert_ownership, materialize_layer_ep_workload

repo = Path.cwd()
config = json.loads((repo / 'data/config/models/stepfun-ai__Step-5-Preview.json').read_text())['text_config']
print_keys = {key: value for key, value in config.items() if key in ('hidden_size','moe_intermediate_size','moe_num_experts','num_experts_per_tok','num_experts','n_routed_experts')}
# The routing dimensions are read from the canonical run contract, not model-name heuristics.
run = json.loads((repo/'tests/integration/step5_pd/canonical_run_h200.json').read_text())
engine = run['engine']
experts = 352
k = 8
# These two values are checked against the source model before using the examples.
assert config['moe_num_experts'] == experts
assert config['moe_top_k'] == k
hidden = config['hidden_size']
expert_hidden = config['moe_intermediate_size']
period = experts // math.gcd(experts,k)

def source(dp, start=6144, physical=16, live=9):
    lanes = tuple(SourceLaneRouting(i, i, i, 1, 'FULL', 'standalone_legacy', physical, live,
        tuple(TokenInterval(start + j,1) for j in range(live))) for i in range(dp))
    return WaveRoutingSource('position_cyclic',lanes,dp*physical)

def workload(value, ep):
    return materialize_layer_ep_workload(policy_id='position_cyclic',routing_source=value,
        target_replica_id=0,global_layer_id=3,routing_token_count=value.gathered_physical_rows,
        router_topk=k,total_expert_num=experts,moe_expert_parallel_size=ep,
        expert_to_ep=build_contiguous_expert_ownership(experts,ep))

def features(counts, physical):
    obj = MoELoadImbalanceInput(num_tokens=physical,num_experts_per_device=len(counts),
        hidden_dim=hidden,expert_hidden_dim=expert_hidden,router_topk=k,
        expert_token_counts=list(counts),load_distribution='runtime')
    return {key: obj.to_features_dict()[key] for key in MOE_LOAD_IMBALANCE_FEATURES}

rows=[]
for dp in (2,4):
    ep=8*dp
    base=source(dp)
    original=workload(base,ep)
    shifted=replace(base,source_lanes=tuple(replace(lane,intervals=tuple(TokenInterval(x.start+period,x.length) for x in lane.intervals)) for lane in base.source_lanes))
    shift=workload(shifted,ep)
    padded=replace(base,gathered_physical_rows=dp*24,source_lanes=tuple(replace(lane,physical_rows=24) for lane in base.source_lanes))
    pad=workload(padded,ep)
    empty=replace(base,source_lanes=tuple(replace(lane,live_rows=0,intervals=()) for lane in base.source_lanes))
    no_live=workload(empty,ep)
    assert original.global_per_expert_tokens == shift.global_per_expert_tokens == pad.global_per_expert_tokens
    assert no_live.total_routed_assignments==0 and no_live.routing_token_count==base.gathered_physical_rows
    nonuniform=next(original.lane(rank) for rank in range(ep) if len(set(original.lane(rank).local_token_counts))>1)
    vector=tuple(nonuniform.local_token_counts)
    permuted=tuple(reversed(vector))
    assert vector!=permuted
    f1=features(vector,base.gathered_physical_rows)
    f2=features(vector,padded.gathered_physical_rows)
    f3=features(permuted,base.gathered_physical_rows)
    width_equal=f1==f2
    permutation_equal=all(math.isclose(f1[key],f3[key],rel_tol=1e-14,abs_tol=1e-14) for key in f1)
    assert width_equal and permutation_equal
    counts_per_bin=[]
    local_width=experts//ep
    for rank in range(ep):
        bins=len({expert//k for expert in range(rank*local_width,(rank+1)*local_width)})
        counts_per_bin.append(bins)
    max_bins=max(counts_per_bin)
    formal_requests=128
    lower_bound=math.comb(formal_requests+max_bins,max_bins)
    rows.append(dict(dp=dp,ep=ep,position_period=period,shift_preserves_counts=True,
        gathered_widths=[base.gathered_physical_rows,padded.gathered_physical_rows],
        old_load_features_alias_width=width_equal,example_ep_id=nonuniform.ep_id,
        local_counts=vector,permuted_local_counts=permuted,
        old_load_features_alias_permutation=permutation_equal,
        all_dummy_physical_width=base.gathered_physical_rows,all_dummy_live_assignments=no_live.total_routed_assignments,
        max_distinct_position_bins_per_ep_rank=max_bins,
        possible_local_count_keys_at_128_global_decode_rows=lower_bound,
        key_count_scope='Domain-valid position combinations, not proven reachable in the fixed arrival trace; excludes dimensions/roles/families/width multiplicity.'))

ledger = Path('/data/ycfeng/tmp/d31_diag/dp4_tpot/curve/metrics/stepfun_ai_step_5_preview/online_serving/curve/frontier_stage_batch_ledger.jsonl')
ledger_rows = 0
ledger_keys = set()
with ledger.open() as handle:
    for line in handle:
        row = json.loads(line)
        ledger_rows += 1
        ledger_keys.update(row)
print(json.dumps(dict(kind='CPU_SOURCE_FEATURE_WITNESSES_ONLY',observed_at_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),source_config=str(repo/'data/config/models/stepfun-ai__Step-5-Preview.json'),examples=rows,
    retained_stage_ledger=dict(path=str(ledger),rows_inspected=ledger_rows,top_level_keys=sorted(ledger_keys),has_request_context_lens='request_context_lens' in ledger_keys,has_dp_physical_shape='dp_forward_shape' in ledger_keys),
    limitations=['No profiler, simulator, native timing, CV or prediction acceptance was run.',
        'Examples are constructed valid source descriptors and establish count/key properties only.',
        'The existing stage ledger lacks explicit source contexts and DP physical widths; a complete source-key campaign census cannot be claimed from these fields.']),indent=2))

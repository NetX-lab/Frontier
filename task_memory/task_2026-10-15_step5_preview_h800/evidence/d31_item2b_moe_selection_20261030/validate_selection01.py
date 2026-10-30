"""Verify planned source selection on explicitly constructed inputs only."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from frontier.config import ReplicaConfig
from frontier.execution_time_predictor.moe_operator_curves import MoECountDomain
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame, read_routing_profile_inputs
from frontier.types import MeasurementType
from tests.integration.step5_pd.moe_curve_selection import (
    WidthDemands, read_demands, select_supplement, select_training, source_keys,
)
from tests.integration.step5_pd.moe_curve_coverage import source_counts

ROOT = Path('/data/ycfeng/tmp/d31_moe_selection_20261030')
FIXTURE = Path('/data/ycfeng/tmp/d31_inventory_20261030/coverage_validation03/output')
SOURCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TOOL = SOURCE / 'tests/integration/step5_pd/moe_curve_selection.py'
results = []
def check(label, condition, observed):
    if not condition:
        raise AssertionError(label + ': ' + str(observed))
    results.append(dict(label=label, status='PASS', observed=observed))

def replica(dp):
    return ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h200', network_device='h200_dgx',
        attn_tensor_parallel_size=8, attn_dp=dp, moe_tensor_parallel_size=1, moe_expert_parallel_size=8*dp,
        moe_routing_distribution_type='position_cyclic', moe_all2all_backend='allgather_reducescatter')

def counts(item, model):
    global_counts = source_counts(item, model)
    experts = model.total_expert_num // model.moe_expert_parallel_size
    return {rank: tuple(global_counts[index] for index in range(rank*experts, (rank+1)*experts))
            for rank in range(model.moe_expert_parallel_size)}

def positions(item):
    return Counter(pos for frame in item.source_frames for start, length in zip(frame.context_lens, frame.query_lens)
                   for pos in range(start, start+length))

model=replica(4)
for role, expected_measurements in [('DECODE', False), ('PREFILL', True)]:
    items=read_routing_profile_inputs(FIXTURE / (role.lower() + '_inputs.json'))
    widths, rows=read_demands(FIXTURE / 'queries.jsonl.gz', items, role, MeasurementType.KERNEL_ONLY, model)
    train, heldout, pairs, parts=select_supplement(items, widths, model)
    check(role+'_required_measurements', bool(train)==expected_measurements,
          dict(train=len(train), heldout=len(heldout), pairs=len(pairs), queries=rows))
    check(role+'_disjoint_ids', not ({x.moe_input_id for x in train}&{x.moe_input_id for x in heldout}),
          dict(train_ids=[x.moe_input_id for x in train], heldout_ids=[x.moe_input_id for x in heldout]))
    if train:
        check(role+'_width_partitions', {x.gathered_physical_rows for x in train}=={x.gathered_physical_rows for x in heldout}, parts)
        lookup={x.moe_input_id:x for x in heldout}
        for left,right in pairs:
            check(role+'_preserved_global_positions', positions(lookup[left])==positions(lookup[right]), [left,right])
            check(role+'_actual_variant', lookup[left].source_frames != lookup[right].source_frames, [left,right])
        (ROOT/'prefill_train.json').write_text(json.dumps(dict(schema_version='moe.position_cyclic.inputs.v1',
            routing_runtime_path='position_cyclic',purpose='CONSTRUCTED_SELECTION_VALIDATION_ONLY',
            inputs=[x.to_json() for x in train]),indent=2)+'\n')
        (ROOT/'prefill_heldout.json').write_text(json.dumps(dict(schema_version='moe.position_cyclic.inputs.v1',
            routing_runtime_path='position_cyclic',purpose='CONSTRUCTED_SELECTION_VALIDATION_ONLY',
            inputs=[x.to_json() for x in heldout]),indent=2)+'\n')

for dp in [2,4]:
    model=replica(dp)
    def item(name, assignments):
        frames=[]
        for lane in range(dp):
            ctx=assignments[lane] if lane<len(assignments) else ()
            frames.append(MoESourceFrame(lane, (1,)*len(ctx), tuple(ctx),4,'standalone_legacy'))
        return MoERoutingProfileInput('fixture_'+str(dp)+'_'+name,tuple(frames),4*dp,'operator_curves')
    samples=[item('empty',[(),()]), item('axis0',[(0,0),()]),
             item('axis1',[(1,1),()]), item('outside',[(0,0),(1,1)])]
    by_id={x.moe_input_id:x for x in samples}
    vectors={x.moe_input_id:counts(x,model) for x in samples}
    prior=set(vectors[samples[1].moe_input_id].values())|set(vectors[samples[2].moe_input_id].values())
    query=vectors[samples[3].moe_input_id][0]
    rectangular=all(min(point[i] for point in prior)<=query[i]<=max(point[i] for point in prior) for i in range(len(query)))
    check(f'dp{dp}_outside_joint_inside_rectangle', rectangular and not MoECountDomain(prior).contains(query),
          dict(query=query, prior=list(prior)))
    demand=WidthDemands(required_counts={query},input_counts=vectors,
        supported_counts={('groupA','FP8','gemm'):prior,('groupB','BF16','gemm'):prior|{query}})
    selected,receipt,domain=select_training(samples,demand)
    check(f'dp{dp}_intersection_of_previous_support', [x.moe_input_id for x in selected]==[samples[3].moe_input_id],receipt)
    check(f'dp{dp}_new_source_owner_support',domain.contains(query),receipt)
    demand.empty_kinds={False,True};demand.source_keys={(4,0,'standalone_legacy'),(4,2,'standalone_legacy')}
    chosen,held,pair,parts=select_supplement(samples,{4*dp:demand},model)
    chosen_kinds={not any(frame.live_rows for frame in x.source_frames)
                  for x in chosen if any(not any(point) for point in vectors[x.moe_input_id].values())}
    chosen_keys=set().union(*(source_keys(x) for x in chosen))
    check(f'dp{dp}_both_empty_launch_kinds',chosen_kinds=={True,False},parts)
    check(f'dp{dp}_exact_source_launch_keys',demand.source_keys<=chosen_keys,parts)
    lookup={x.moe_input_id:x for x in held}
    for left,right in pair:
        check(f'dp{dp}_paired_positions',positions(lookup[left])==positions(lookup[right]),[left,right])

argv=[sys.executable,'-B',str(TOOL),'--coverage-dir',str(FIXTURE),'--role','PREFILL',
      '--method','KERNEL_ONLY','--output-dir',str(ROOT/'rejected_constructed_inventory')]
completed=subprocess.run(argv,cwd=SOURCE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
(ROOT/'constructed_rejection.log').write_text(completed.stdout)
check('reject_noncanonical_inventory',completed.returncode !=0 and
      'Selection requires the complete canonical balanced-source inventory' in completed.stdout and
      not (ROOT/'rejected_constructed_inventory').exists(),dict(returncode=completed.returncode))
result=dict(status='PASS',purpose='CONSTRUCTED_SELECTION_VALIDATION_ONLY',checks=results,
    source_inventory_complete=False,canonical_position_schedule_coverage=False,price_publication=False,
    tool_sha256=hashlib.sha256(TOOL.read_bytes()).hexdigest(),python=sys.version,
    finished_at_utc=datetime.now(timezone.utc).isoformat())
(ROOT/'validation01.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
print('PASS_CHECKS',len(results))

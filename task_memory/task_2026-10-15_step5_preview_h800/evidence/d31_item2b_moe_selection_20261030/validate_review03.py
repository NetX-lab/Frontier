"""Verify the concrete review counterexamples without native measurement claims."""
from collections import Counter
from datetime import datetime,timezone
import gzip,json
from pathlib import Path

from frontier.config import ReplicaConfig
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame, read_routing_profile_inputs
from frontier.types import MeasurementType
from tests.integration.step5_pd.moe_curve_selection import (
    WidthDemands, read_demands, select_supplement, source_keys, source_order_variant,
)
from tests.integration.step5_pd.moe_curve_coverage import source_counts

ROOT=Path('/data/ycfeng/tmp/d31_moe_selection_20261030')
FIXTURE=Path('/data/ycfeng/tmp/d31_inventory_20261030/coverage_validation03/output')
results=[]
def check(label,condition,observed):
    if not condition:raise AssertionError(label+': '+str(observed))
    results.append(dict(label=label,status='PASS',observed=observed))
def model(dp):
    return ReplicaConfig(model_name='stepfun-ai/Step-5-Preview',device='h200',network_device='h200_dgx',
        attn_tensor_parallel_size=8,attn_dp=dp,moe_tensor_parallel_size=1,moe_expert_parallel_size=8*dp,
        moe_routing_distribution_type='position_cyclic',moe_all2all_backend='allgather_reducescatter')
def counts(item,replica):
    global_counts=source_counts(item,replica)
    experts=replica.total_expert_num//replica.moe_expert_parallel_size
    return {rank:tuple(global_counts[i] for i in range(rank*experts,(rank+1)*experts))
            for rank in range(replica.moe_expert_parallel_size)}
replica=model(4)
items=read_routing_profile_inputs(FIXTURE/'decode_inputs.json')
bad=ROOT/'malformed_prior_queries03.jsonl.gz'
with gzip.open(FIXTURE/'queries.jsonl.gz','rt') as source,gzip.open(bad,'xt') as output:
    for line in source:
        row=json.loads(line)
        if row['role']=='DECODE' and row['moe_input_id']==items[0].moe_input_id and row['ep_rank']==0:
            assert row['supported'] is True
            row['ordered_local_counts']=[999]*11
        output.write(json.dumps(row)+'\n')
try:
    read_demands(bad,items,'DECODE',MeasurementType.KERNEL_ONLY,replica)
except ValueError as error:
    check('reject_corrupted_previous_support',str(error)=='Coverage counts differ from actual source routing',str(error))
else:
    raise AssertionError('Corrupted previous support was accepted')
for dp in (2,4):
    replica=model(dp)
    for active in (False,True):
        frames=tuple(MoESourceFrame(lane,(1,) if active else (), (0,) if active else (),1,'standalone_legacy')
                     for lane in range(dp))
        item=MoERoutingProfileInput(f'symmetric_{dp}_{active}',frames,dp,'operator_curves')
        rank_counts=counts(item,replica)
        demand=WidthDemands(source_keys=source_keys(item),empty_kinds={not active},
            required_counts=set(rank_counts.values()),supported_counts={('group','FP8','gemm'):set()},
            input_counts={item.moe_input_id:rank_counts})
        train,held,pairs,parts=select_supplement((item,),{dp:demand},replica)
        receipt=parts[0]['heldout']
        check(f'dp{dp}_{active}_symmetric_has_no_fabricated_pair',len(train)==len(held)==1 and not pairs,receipt)
        check(f'dp{dp}_{active}_nonexact_not_falsely_verified',receipt['estimated_operator_accuracy_verified'] is False
            and receipt['unseen_ordered_counts_in_new_training']==0,receipt)
        check(f'dp{dp}_{active}_active_acceptance_pending',receipt['active_heldout_candidates_ready']==(not active),receipt)
    # Reversal and lane rotation cancel in the old combined transform.
    frames=tuple(MoESourceFrame(lane,(1,1),((0,1) if lane%2==0 else (1,0)),2,'standalone_legacy')
                 for lane in range(dp))
    item=MoERoutingProfileInput('cancellation_'+str(dp),frames,2*dp,'operator_curves')
    variant=source_order_variant(item)
    check(f'dp{dp}_distinct_order_survives_rotation_cancellation',variant is not None and variant!=frames,
          [x.context_lens for x in variant])
result=dict(status='PASS',purpose='CONSTRUCTED_REVIEW_COUNTEREXAMPLES_ONLY',checks=results,
    canonical_position_schedule_coverage=False,native_measurements=False,
    finished_at_utc=datetime.now(timezone.utc).isoformat())
(ROOT/'review03.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS_CHECKS',len(results))

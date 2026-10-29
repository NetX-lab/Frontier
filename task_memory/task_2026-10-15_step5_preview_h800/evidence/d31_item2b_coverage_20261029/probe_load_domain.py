"""Compare measured-domain candidates using source-valid CPU load examples only."""
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from frontier.moe_load_imbalance import MOE_LOAD_IMBALANCE_FEATURES, MoELoadImbalanceInput
from frontier.moe_routing_policy import TokenInterval, position_cyclic_expert_counts

repo=Path.cwd()
config=json.loads((repo/'data/config/models/stepfun-ai__Step-5-Preview.json').read_text())['text_config']
experts=config['moe_num_experts']
topk=config['moe_top_k']
period=experts//math.gcd(experts,topk)
seed=0
rng=np.random.default_rng(seed)


def summarize(counts,physical):
    item=MoELoadImbalanceInput(num_tokens=physical,num_experts_per_device=len(counts),
        hidden_dim=config['hidden_size'],expert_hidden_dim=config['moe_intermediate_size'],
        router_topk=topk,expert_token_counts=list(counts),load_distribution='runtime')
    features=item.to_features_dict()
    return np.array([features[k] for k in MOE_LOAD_IMBALANCE_FEATURES],dtype=float)


def count_row(positions,rank,width):
    all_counts=position_cyclic_expert_counts(tuple(TokenInterval(int(x),1) for x in positions),topk,experts)
    return np.array([all_counts[i] for i in range(rank*width,(rank+1)*width)],dtype=int)


def member(samples,query):
    # Scaling and removal of constant coordinates affect only this CPU feasibility probe.
    scale=np.ptp(samples,axis=0)
    varies=scale!=0
    if np.any(query[~varies]!=samples[0,~varies]):
        return dict(inside=False,status='CONSTANT_MISMATCH')
    scaled=(samples[:,varies]-samples[0,varies])/scale[varies]
    target=(query[varies]-samples[0,varies])/scale[varies]
    a=np.vstack([scaled.T,np.ones(len(samples))])
    b=np.append(target,1.)
    result=linprog(np.zeros(len(samples)),A_eq=a,b_eq=b,bounds=(0,None),method='highs')
    if result.status not in (0,2):
        raise RuntimeError(f'Unexpected feasibility status {result.status}: {result.message}')
    detail=dict(inside=bool(result.success),status=int(result.status))
    if result.success:
        detail.update(max_residual=float(np.max(np.abs(a@result.x-b))),
            min_weight=float(np.min(result.x)),weight_sum=float(np.sum(result.x)))
    return detail

results=[]
for dp in (2,4):
    ep=dp*8
    width=experts//ep
    rank=max(range(ep),key=lambda r:len({e//topk for e in range(r*width,(r+1)*width)}))
    physical=dp*16
    bins=sorted({e//topk for e in range(rank*width,(rank+1)*width)})
    remote=next(i for i in range(period) if i not in bins)
    # All positions are legal decode contexts and each source lane owns 16 physical/live rows.
    base=6144+(-6144%period)
    vertices=np.array([count_row([base+b]*physical,rank,width) for b in [remote,*bins]])
    vertex_features=np.array([summarize(c,physical) for c in vertices])
    counts=[]
    for _ in range(128):
        allocation=rng.multinomial(physical,np.full(len(bins)+1,1/(len(bins)+1)))
        positions=np.repeat(np.array([remote,*bins])+base,allocation)
        counts.append(count_row(positions,rank,width))
    counts=np.array(counts)
    training=np.vstack([vertices,counts[:96]])
    feature_training=np.array([summarize(c,physical) for c in training])
    holdouts=[]
    for c in counts[96:]:
        f=summarize(c,physical)
        if any(np.array_equal(c,x) for x in training):continue
        holdouts.append((c,f))
    feature_results=[member(feature_training,f) for c,f in holdouts]
    count_results=[member(vertices,c) for c,f in holdouts]
    assert holdouts and all(item['inside'] for item in count_results)
    assert max(item['max_residual'] for item in count_results)<1e-10
    # A source-valid load at the next physical width must not enter this fixed-width domain.
    outside=count_row([base+bins[0]]*(physical+dp*8),rank,width)
    outside_result=member(vertices,outside)
    assert not outside_result['inside']
    results.append(dict(dp=dp,ep=ep,ep_rank=rank,physical_width=physical,
        source_lane_width=16,position_bins=bins,remote_bin=remote,
        measured_domain_vertices=len(vertices),nonexact_queries=len(holdouts),
        full_statistics_training_rows=len(training),
        full_statistics_hull_inside=sum(x['inside'] for x in feature_results),
        ordered_count_hull_inside=sum(x['inside'] for x in count_results),
        maximum_count_hull_residual=max(x['max_residual'] for x in count_results),
        wider_launch_rejected=not outside_result['inside'],
        example_nonexact_counts=holdouts[0][0].tolist(),
        full_statistics_results=feature_results,count_results=count_results))
print(json.dumps(dict(kind='CPU_DOMAIN_FEASIBILITY_ONLY',observed_at_utc=datetime.now(timezone.utc).isoformat(),
    python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,seed=seed,
    source_commit='c6526b391c0d9911858570efebf12af2cdb12a37',cases=results,
    limits=['The domain vertices are constructed operator inputs, not measured GPU rows.',
           'No latency/count predictor, native selector, CV, accuracy gate or canonical schedule coverage was evaluated.',
           'Count-domain membership does not establish performance invariance or the accuracy of a model trained on summary features.']),indent=2))

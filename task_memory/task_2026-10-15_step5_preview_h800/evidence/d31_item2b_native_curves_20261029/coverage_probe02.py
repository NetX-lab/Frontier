"""Inspect finite-model support on legal source inputs, not a canonical replay."""
import hashlib,json,pickle
from pathlib import Path
from frontier.moe_load_imbalance import moe_operator_curve_features
from frontier.moe_routing_policy import TokenInterval,position_cyclic_expert_counts

root=Path('/data/ycfeng/tmp/d31_item2b_analysis_20261029')
cache=root/'native01/KERNEL_ONLY/cache'
rows=[]
models={}
for precision,model_hash in [('FP8','48154775'),('BF16','db8377e3')]:
    path=cache/f'moe_grouped_gemm_{model_hash}.pkl'
    with path.open('rb') as f: model=pickle.load(f)
    models[precision]={'model_hash':model_hash,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    support=model._frontier_moe_curve_support
    dimensions=support._dimensions
    width=dimensions['num_experts_per_device']
    for size in (9,16):
        for position in range(6160,6204):
            counts=position_cyclic_expert_counts([TokenInterval(position,1)]*(4*size),dimensions['router_topk'],width*32)
            for rank in range(32):
                local=[counts[i] for i in range(rank*width,(rank+1)*width)]
                features=moe_operator_curve_features(physical_rows=64,expert_token_counts=local,hidden_dim=dimensions['hidden_dim'],expert_hidden_dim=dimensions['expert_hidden_dim'],router_topk=dimensions['router_topk'])
                result={'precision':precision,'source_requests':size,'context':position,'ep_rank':rank,'local_counts':local,'admitted':True}
                try: support.validate(model,features,gathered_width=64,ordered_counts=local,all_dummy=False)
                except ValueError as exc: result.update(admitted=False,reason=str(exc))
                rows.append(result)
summary={'purpose':'Constructed legal source inputs expose finite count-domain limits; not canonical schedule evidence.','physical_rows_per_source':16,'gathered_physical_rows':64,'dp':4,'tp':8,'ep':32,'models':models,'queries':len(rows),'admitted':sum(r['admitted'] for r in rows),'by_precision':{p:{'complete_contexts_by_source_size':{str(s):[position for position in range(6160,6204) if all(r['admitted'] for r in rows if r['precision']==p and r['source_requests']==s and r['context']==position)] for s in (9,16)}} for p in models},'first_rejected':next(r for r in rows if not r['admitted']),'canonical_coverage':False}
(root/'resume02/coverage_probe.json').write_text(json.dumps({'summary':summary,'rows':rows},indent=2)+'\n')
print(json.dumps(summary,indent=2))

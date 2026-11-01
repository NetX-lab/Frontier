import copy, json, pickle, runpy, sys
from pathlib import Path
import numpy as np
sys.argv=['x','__none__']
src=open("/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/normal_acceptance05/compare_seed_rewrites05.py").read().split("rows = []")[0].replace("manifest = json.loads((ROOT / case / 'seed_manifest02.json').read_text())","manifest = json.loads((ROOT / 'h200_64' / 'seed_manifest02.json').read_text())")
ns={'__name__':'cmp'}; exec(src,ns); diff=ns['diff']
m=ns['manifest']['copies']; item=next(x for x in m if x['name'].startswith('moe_grouped_gemm_') and 'kernel_count' not in x['name'])
cache=Path('/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/h200_64/normal_init02/cache')
old=pickle.load(open(item['source'],'rb')); new=pickle.load(open(cache/item['name'],'rb'))
def run(a,b):
    o=[]; diff(a,b,'model',set(),o); return o
print('self', run(old,new)[:1])
other=next(x for x in m if x['name'].startswith('moe_grouped_gemm_') and 'kernel_count' not in x['name'] and x['name']!=item['name'])
print('different_key_model_detected', len(run(old,pickle.load(open(other['source'],'rb')))))
e=pickle.load(open(item['source'],'rb'))
est=e.best_estimator_ if hasattr(e,'best_estimator_') else e
print('type',type(e).__name__, [k for k in vars(e) if k.startswith('_frontier')][:12])
t=getattr(est,'estimators_',None)
if t is not None:
    tree=t[0].tree_; st=tree.__getstate__(); print('tree', type(tree).__name__, type(st).__name__)
    tree2=pickle.loads(pickle.dumps(tree)); st2=tree2.__getstate__(); st2['values'][0]=st2['values'][0]+1.0; tree2.__setstate__(st2)
    print('tree_value_perturbation_detected', run(tree,tree2)[:1])
c=copy.deepcopy(new); c._frontier_target_col=c._frontier_target_col+'x'; print('marker_perturbation_detected', run(new,c)[:1])
c=copy.deepcopy(new); k=next(iter(c._frontier_exact_lookup)); c._frontier_exact_lookup[k]=-1.0; print('lookup_perturbation_detected', run(new,c)[:1])
c=copy.deepcopy(new); ck=c._frontier_kernel_count_model; ck._frontier_target_col+='x'; print('count_perturbation_detected', run(new,c)[:1])
def ids(x,seen):
    if id(x) in seen or isinstance(x,(int,float,bool,type(None))): return seen
    seen.add(id(x))
    for v in (x.values() if isinstance(x,dict) else x if isinstance(x,(list,tuple,set,frozenset)) else vars(x).values() if hasattr(x,'__dict__') else ()):
        ids(v,seen)
    return seen
def shared(m):
    c=m._frontier_kernel_count_model; d=dict(vars(m)); d.pop('_frontier_kernel_count_model')
    a=ids(d,set()); b=ids(c,set()); return len(a&b)
print('shared_objects_with_count_model old/new', shared(old), shared(new), 'bytes file old/new', item['bytes'], (cache/item['name']).stat().st_size, 'redump old/new', len(pickle.dumps(old)), len(pickle.dumps(new)))

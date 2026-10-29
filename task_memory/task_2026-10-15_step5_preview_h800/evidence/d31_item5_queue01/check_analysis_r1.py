"""Direct synthetic checks of the queue diagnostic's duration boundaries."""
import importlib.util
import json
from pathlib import Path

repo=Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
p=repo/'tests/integration/step5_comm/analyze_queued_replay.py'
spec=importlib.util.spec_from_file_location('queue_analysis',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def event(name,kind,start,end):
 return dict(name=name,kind=kind,start_us=start,end_us=end)
sample=dict(repeat=0,scope='scope',skipped=False,queue_held=False,enqueue_us=12,call_us=12,event_total_us=60)
rank=dict(rank=0,host='synthetic',errors=[],events=[event('scope','scope',0,150),event('sleep','device',1,10)])
for i in range(5):rank['events'].append(event('nccl_AllGather','device',20+i*11,30+i*11))
row=m.decompose(rank,sample,5)
assert row['kernel_busy_us']==50 and row['kernel_envelope_us']==54
assert row['internal_gaps_us']==4 and row['outer_residual_us']==6
assert row['per_call_outer_residual_us']==1.2 and row['sleep_end_to_first_kernel_us']==10
assert row['queue_held'] is False and not row['errors']
negative=m.decompose(rank,{**sample,'event_total_us':53},5)
assert negative['outer_residual_us']==-1 and negative['errors']
missing=m.decompose(rank,sample,1)
assert missing['selected_kernel_count']==5 and missing['errors']
skipped=m.decompose(rank,{**sample,'skipped':True},5)
assert skipped['skipped'] and skipped['errors']
received=m.numeric_stats(dict(phase='before5',**{'pass':0},per_rank_call_us=[[1,4],[2,3],[9,8],[7,10]],
 group_ranks=[[0,1],[2,3]],per_rank_queue_held=[[True,False]]*4,per_rank_queue_sleep_us=[10,20,30,40]))
assert received['max_rank']['median']==9.5 and received['group_min']['median']==7.5 and received['queue_failures']==4
for partial in [dict(name='partial',kind='device',start_us=1), dict(name='scope',kind='scope',start_us=None,end_us=100), {}]:
 broken=m.decompose({**rank,'events':rank['events']+[partial]},sample,5)
 assert broken['errors'] and 'outer_residual_us' not in broken
report=dict(status='PASS',checks=6,script=str(p),limits='Synthetic arithmetic and failure-retention checks only; GPU trace semantics unverified')
Path('/data/ycfeng/tmp/d31_item5_queue_20261029/analysis_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))

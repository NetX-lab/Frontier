"""Replay exact failed native source scopes against the unchanged CV gate."""
from pathlib import Path
import csv,json,sys
csv.field_size_limit(sys.maxsize)
root=Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
labels=['item2b_h20032_prefill_cuda_event_20261030_01','item2b_h20032_prefill_kernel_only_20261030_01','item2b_h20064_prefill_cuda_event_20261030_01']
failed=[]
for label in labels:
 receipt=json.loads((root/'results'/label/'collection.json').read_text())
 for f in receipt['files']:
  if '/train/' not in f['path']:continue
  with Path(f['path']).open() as stream:
   reader=csv.DictReader(stream)
   for row in reader:
    if row['moe_frame_scope']!='source_local':continue
    for op in ('moe_gating_linear','moe_gating_routing_topk'):
     prefix='time_stats.'+op+'.';mean=float(row[prefix+'mean']);cv=float(row[prefix+'std'])/mean
     if cv>0.05:
      item={'run_id':label,'input_id':row['moe_input_id'],'group':row['moe_layer_ids'],'lane':row['moe_source_lane_id'],'operator':op,'cv':cv,'statistics':{name:float(row[prefix+name]) for name in ('min','max','mean','median','std','count','kernel_count')}}
      failed.append(item)
(root/'source_cv_reproduction01.json').write_text(json.dumps({'status':'FAIL','failed_scopes':failed},indent=2)+'\n')
for row in failed:print(row['run_id'],row['group'],row['lane'],row['operator'],'cv='+format(row['cv'],'.4%'),row['statistics'])
assert not failed, 'Native source-local observations exceed unchanged CV<=5% gate'

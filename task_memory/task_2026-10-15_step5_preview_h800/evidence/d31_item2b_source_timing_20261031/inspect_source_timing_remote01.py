"""Read only selected original native source traces and export small timing evidence."""
from pathlib import Path
import csv,hashlib,json,math,resource,statistics,sys
resource.setrlimit(resource.RLIMIT_AS,(30*1024**3,30*1024**3))
csv.field_size_limit(sys.maxsize)
base=Path('/mnt/ws-jfs/ycfeng/frontier/step5_profiling')
labels=['item2b_h20032_prefill_cuda_event_20261030_01','item2b_h20032_prefill_kernel_only_20261030_01','item2b_h20064_prefill_cuda_event_20261030_01']
results=[]
def stats(values):
 mean=statistics.mean(values)
 return dict(count=len(values),min=min(values),max=max(values),mean=mean,median=statistics.median(values),std=statistics.pstdev(values),cv=statistics.pstdev(values)/mean if mean else None)
for label in labels:
 root=base/label/'train/moe'
 file=root/'compute/h200/stepfun-ai/Step-5-Preview'/('moe_kernel_only.csv' if 'kernel_only' in label else 'moe.csv')
 with file.open() as stream:
  rows=[{k:v for k,v in row.items() if k in ('moe_input_id','moe_layer_ids','moe_frame_scope','moe_source_lane_id','moe_ep_rank') or k.startswith('time_stats.')} for row in csv.DictReader(stream)]
 traces=sorted((root/'profiler_traces').glob('*.json'),key=lambda p:(p.stat().st_mtime_ns,p.name))
 assert len(traces)==len(rows)
 assert len({p.stat().st_mtime_ns for p in traces})==len(traces)
 for index,row in enumerate(rows):
  if row['moe_frame_scope']!='source_local':continue
  path=traces[index];raw=path.read_bytes();events=json.loads(raw)['traceEvents']
  users=[e for e in events if e.get('cat')=='user_annotation' and str(e.get('name','')).startswith('vidur_')]
  assert len(users)==(60 if row['moe_layer_ids']=='3-87' else 40),(path,len(users))
  kernels={e.get('args',{}).get('correlation'):e for e in events if e.get('cat')=='kernel' and 'correlation' in e.get('args',{})}
  calls=[]
  for event in sorted(users,key=lambda e:e['ts']):
   name=event['name'].removeprefix('vidur_')
   if name not in ('moe_gating_linear','moe_gating_routing_topk'):continue
   launches=[e for e in events if e.get('cat') in ('cuda_runtime','cuda_driver') and 'dur' in e and e['ts']>event['ts'] and e['ts']+e['dur']<event['ts']+event['dur']]
   ks=[kernels[e['args']['correlation']] for e in launches if e.get('args',{}).get('correlation') in kernels]
   assert ks,(path,name)
   intervals=sorted((float(e['ts']),float(e['ts']+e['dur'])) for e in ks)
   begin,end=intervals[0];busy=0
   for start,stop in intervals[1:]:
    if start<=end:end=max(end,stop)
    else:busy+=end-begin;begin,end=start,stop
   busy+=end-begin
   calls.append({'operator':name,'kernel_ms':sum(e['dur'] for e in ks)*1e-3,'kernel_count':len(ks),'device_span_ms':(intervals[-1][1]-intervals[0][0])*1e-3,'device_gap_ms':(intervals[-1][1]-intervals[0][0]-busy)*1e-3,'cpu_scope_ms':float(event['dur'])*1e-3,'first_kernel':ks[0]['name'],'kernel_durations_us':[e['dur'] for e in ks]})
  for op in ('moe_gating_linear','moe_gating_routing_topk'):
   selected=[r for r in calls if r['operator']==op];assert len(selected)==20
   assert len({c['kernel_count'] for c in selected})==1
   measured={name:float(row[f'time_stats.{op}.{name}']) for name in ('min','max','mean','median','std','count','kernel_count')}
   traced=stats([c['kernel_ms'] for c in selected])
   if 'kernel_only' in label:
    for key,value in traced.items():
     if key!='cv':assert math.isclose(value,measured[key],rel_tol=1e-12,abs_tol=1e-12),(path,key,value,measured[key])
   results.append(dict(run_id=label,row_index=index,input_id=row['moe_input_id'],group=row['moe_layer_ids'],source_lane=row['moe_source_lane_id'],operator=op,trace_path=str(path),trace_sha256=hashlib.sha256(raw).hexdigest(),trace_bytes=len(raw),row_mapping='Sequential single-GPU row order plus unique trace mtimes; operation counts checked; KERNEL_ONLY exact statistics also checked',original_summary=measured,original_cv=measured['std']/measured['mean'],traced_kernel_stats=traced,first_sample_ms=selected[0]['kernel_ms'],remaining_kernel_stats=stats([c['kernel_ms'] for c in selected[1:]]),traced_cpu_scope_stats=stats([c['cpu_scope_ms'] for c in selected]),device_gap_stats=stats([c['device_gap_ms'] for c in selected]),calls=selected))
print(json.dumps({'status':'OBSERVED_NOT_REPAIRED','original_event_samples_persisted':False,'source_trace_observations':results},indent=2))

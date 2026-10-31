from pathlib import Path
from collections import defaultdict
import csv,json,math,sys
csv.field_size_limit(sys.maxsize)
root=Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results')
observations=[];groups=defaultdict(list)
for tag in ('item2b_l2_linear_prefill_20261030_01','item2b_l2_linear_decode_20261030_01'):
 role='PREFILL' if 'prefill' in tag else 'DECODE'
 for p in (root/tag/'artifacts').rglob('*.csv'):
  method='KERNEL_ONLY' if 'kernel_only' in p.name else 'CUDA_EVENT'
  with p.open(newline='') as f: rows=list(csv.DictReader(f))
  operators=sorted({key[len('time_stats.'):-len('.median')] for key in rows[0] if key.startswith('time_stats.') and key.endswith('.median')})
  for index,row in enumerate(rows):
   for op in operators:
    prefix='time_stats.'+op+'.'
    if not row[prefix+'median']: continue
    values={name:float(row[prefix+name]) for name in ('min','max','mean','median','std','count')}
    cv=values['std']/values['mean'];positive=all(math.isfinite(v) for v in values.values()) and 0<values['min']<=values['median']<=values['max'] and values['min']<=values['mean']<=values['max'] and values['std']>=0
    count=values['count'];kernel=row.get(prefix+'kernel_count');kernels=float(kernel) if kernel else None
    obs={'run_id':tag,'row_index':index,'role':role,'method':method,'operator':op,'num_tokens':int(row['num_tokens']),'median_ms':values['median'],'mean_ms':values['mean'],'std_ms':values['std'],'cv':cv,'samples':count,'kernel_count':kernels,'positive_statistics':positive,'sample_count_integral_and_at_least20':count>=20 and count==int(count),'cv_le_0_05':cv<=.05,'kernel_count_available':kernels is not None,'positive_integral_kernel_count':None if kernels is None else kernels>0 and kernels==int(kernels)}
    observations.append(obs);groups[(role,method,op)].append(obs)
summary=[]
for (role,method,op),rows in groups.items():
 summary.append({'role':role,'method':method,'operator':op,'observations':len(rows),'cv_pass':sum(x['cv_le_0_05'] for x in rows),'max_cv':max(x['cv'] for x in rows),'median_min_ms':min(x['median_ms'] for x in rows),'median_max_ms':max(x['median_ms'] for x in rows),'sample_counts':sorted({x['samples'] for x in rows}),'kernel_counts':sorted({x['kernel_count'] for x in rows if x['kernel_count'] is not None})})
receipt={'status':'OBSERVATIONS_COMPLETE_ADMISSION_PENDING','physical_csv_rows':44,'operator_observations':len(observations),'cv_pass':sum(x['cv_le_0_05'] for x in observations),'positive_statistics':sum(x['positive_statistics'] for x in observations),'samples_at_least20':sum(x['sample_count_integral_and_at_least20'] for x in observations),'kernel_only_positive_count':sum(x['positive_integral_kernel_count'] is True for x in observations),'kernel_only_observations':sum(x['method']=='KERNEL_ONLY' for x in observations),'cuda_event_kernel_counts':'NOT_COLLECTED_BY_EXISTING_LINEAR_TIMER','summary':summary,'admitted':False,'prices_published':False,'observations':observations}
(root.parent/'l2_quality01.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k not in ('observations','summary')},indent=2))
for r in summary:print(r['role'],r['method'],r['operator'],f"CV_PASS={r['cv_pass']}/{r['observations']}",f"MAX_CV={100*r['max_cv']:.3f}%",'SAMPLES',r['sample_counts'])

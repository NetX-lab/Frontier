"""Same-process host intervals and observed all-dummy ordinal runs; diagnostic only."""
from collections import defaultdict, Counter
import gzip, json, statistics
from pathlib import Path
base=Path('/data/ycfeng/tmp/step5_d31_workload_20261027/h200_64_hostprobe01/stage/evidence')
s=json.loads((base/'replay/canonical_summary.json').read_text())
bounds={b['boundary']:b['observations'][-1] for b in s['idle_boundaries']}
wins=[]
for rep in s['repetitions']:
 f=rep['phases']['formal'];off=f['origin_wall']-f['origin_monotonic']
 wins.append(tuple(bounds[f'after_repeat{rep["repeat"]:02d}_{phase}']['monotonic']+off for phase in ('warmup','formal')))
cohorts=defaultdict(dict)
for p in sorted((base/'nodes').glob('*/host_probe/prefill_*.jsonl.gz')):
 with gzip.open(p,'rt') as f:
  h=json.loads(next(f))
  for l in f:
   r=json.loads(l)
   if r['kind']!='step' or 'launch' not in r:continue
   wi=next((i for i,(lo,hi) in enumerate(wins) if lo<=r['wall_ns']/1e9<=hi),None)
   if wi is not None:cohorts[wi,r['sync']['ordinal']][h['dp_rank'],h['tp_rank']]=r
cohorts={key:rows for key,rows in cohorts.items() if len(rows)==32}
waits=[];groups=[];runs=[];tail=0;last=None
for (wi,o),rows in sorted(cohorts.items()):
 if last is None or (wi,o-1)!=last:
  if tail:runs.append(tail)
  tail=0
 real=any(not r['dummy'] for r in rows.values())
 if real:
  if tail:runs.append(tail)
  tail=0
 else:tail+=1
 last=(wi,o)
 for dp in range(4):
  ranks=[rows[dp,tp] for tp in range(8)]
  if all('first_sync' in r.get('zero',{}) for r in ranks):
   groups.append(dict(window=wi,ordinal=o,dp=dp,
                      first_hook_wait_ms=(min(r['zero']['first_sync'] for r in ranks)-min(r['zero']['first_enter'] for r in ranks))/1e6,
                      pending_ranks=sum(r['zero']['prior_pending'] for r in ranks)))
   waits += [(r['zero']['first_sync']-r['zero']['first_enter'])/1e6 for r in ranks]
if tail:runs.append(tail)
def stats(x):
 z=sorted(x);return dict(n=len(x),mean=statistics.fmean(x),p50=statistics.median(x),p90=z[int(.9*(len(x)-1))],max=max(x))
out=dict(first_hook_wait_per_rank_ms=stats(waits),first_hook_wait_per_engine_ms=stats([r['first_hook_wait_ms'] for r in groups]),pending_rank_histogram=dict(Counter(str(r['pending_ranks']) for r in groups)),consecutive_all_dummy_cohort_runs=dict(Counter(str(x) for x in runs)),resetting_engine_steps=len(groups))
print(json.dumps(out,indent=2))
Path('/data/ycfeng/tmp/d31_item4_20261029/native/host_blocks.json').write_text(json.dumps(out,indent=2)+'\n')

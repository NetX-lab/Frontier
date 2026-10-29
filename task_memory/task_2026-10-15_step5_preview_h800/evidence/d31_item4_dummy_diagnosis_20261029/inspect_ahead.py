"""Read retained PREFILL host stamps; report conservative device-in-flight bounds."""
import gzip,json,statistics,sys
from pathlib import Path
base=Path('/data/ycfeng/tmp/step5_d31_workload_20261027/h200_64_hostprobe01/stage')
s=json.loads((base/'evidence/replay/canonical_summary.json').read_text())
# Existing verified formal windows, without loading DECODE stamp files.
bounds={b['boundary']:b['observations'][-1] for b in s['idle_boundaries']}
wins=[]
for rep in s['repetitions']:
 f=rep['phases']['formal']; off=f['origin_wall']-f['origin_monotonic'];n=rep['repeat']
 wins.append(tuple(bounds[f'after_repeat{n:02d}_{ph}']['monotonic']+off for ph in ['warmup','formal']))
results=[]
for path in sorted((base/'evidence/nodes').glob('*/host_probe/prefill_*.jsonl.gz')):
 with gzip.open(path,'rt') as f:
  header=json.loads(next(f)); rows=[json.loads(l) for l in f]
 # Keep every launch. Zero-token iterations have no event and do not break the device chain.
 for wi,(lo,hi) in enumerate(wins):
  rr=[r for r in rows if r.get('kind')=='step' and lo <= r['wall_ns']/1e9 <= hi and 'launch' in r]
  if not rr:continue
  starts=[];ends=[];valid=[];g=0
  for i,r in enumerate(rr):
   if 'span_ms' not in r or (i and 'gap_ms' not in r):raise ValueError((path,r['seq'],'missing device interval'))
   g += r['gap_ms'] if i else 0
   starts.append(g);g+=r['span_ms'];ends.append(g)
  # Convert a single rank's relative CUDA intervals into constraints on their host offset.
  # GPU launch follows the host timestamp; each reset's blocking .tolist completes after prior device end.
  origin=rr[0]['launch']/1e6
  lows=[(r['launch']/1e6-origin)-starts[i] for i,r in enumerate(rr)]
  highs=[]
  for i,r in enumerate(rr):
   z=r.get('zero',{})
   if i and 'first_sync' in z:
    highs.append((z['first_sync']/1e6-origin)-ends[i-1])
    if z.get('prior_pending') is False: highs.append((z['first_enter']/1e6-origin)-ends[i-1])
    if z.get('prior_pending') is True: lows.append((z['first_enter']/1e6-origin)-ends[i-1])
  lower=max(lows);upper=min(highs) if highs else None
  if upper is not None and upper>=lower:
   ahead=[]
   for j,r in enumerate(rr):
    if not r['dummy']:continue
    host=r['launch']/1e6-origin
    low=sum(p['dummy'] and ends[i]+lower>host for i,p in enumerate(rr[:j]))
    high=sum(p['dummy'] and ends[i]+upper>host for i,p in enumerate(rr[:j]))
    ahead.append((low,high,r['sync']['ordinal']))
   maxlow=max(x[0] for x in ahead);maxhigh=max(x[1] for x in ahead)
  else:maxlow=maxhigh=None
  results.append(dict(dp=header['dp_rank'],tp=header['tp_rank'],window=wi,steps=len(rr),lower_offset_ms=lower,upper_offset_ms=upper,feasible=upper is not None and upper>=lower,max_preceding_dummy_pending_low=maxlow,max_preceding_dummy_pending_high=maxhigh))
  if header['tp_rank']==0:print(results[-1])
out=Path('/data/ycfeng/tmp/d31_item4_20261029/native/clock_bounds.json')
out.write_text(json.dumps(results,indent=2)+'\n')
print('TOTAL',len(results),'feasible',sum(r['feasible'] for r in results))

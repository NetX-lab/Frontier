"""Reconcile disjoint native trace batches without rereading the large row files."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, subprocess
root=Path('/data/ycfeng/tmp/d31_gating_live_domain_20261031_01')
summary=json.loads((root/'summary04.json').read_text())
rows=summary['observations'];assert len(rows)==34
remote='''from pathlib import Path
import hashlib,json,resource
resource.setrlimit(resource.RLIMIT_AS,(30*1024**3,30*1024**3))
root=Path('/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_gating_live_domain_20261031_01/diagnostic')
verified=[]
for record in records:
    path=root/record['trace'];path.resolve().relative_to(root.resolve())
    raw=path.read_bytes();events=json.loads(raw)['traceEvents']
    kernels={e.get('args',{}).get('correlation'):e for e in events if e.get('cat')=='kernel'}
    scopes=[e for e in events if e.get('cat')=='user_annotation' and e.get('name')=='vidur_moe_gating_linear']
    assert len(scopes)==20
    samples=[]
    for scope in scopes:
        launches=[e for e in events if e.get('cat') in ('cuda_runtime','cuda_driver') and 'dur' in e
                  and e['ts']>scope['ts'] and e['ts']+e['dur']<scope['ts']+scope['dur']]
        selected=[kernels[e['args']['correlation']] for e in launches if e.get('args',{}).get('correlation') in kernels]
        samples.append(dict(duration_ms=sum(e['dur'] for e in selected)/1000,
            kernels=[dict(name=e['name'],duration_us=e['dur'],grid=e.get('args',{}).get('grid'),block=e.get('args',{}).get('block')) for e in selected]))
    assert samples==record['gating_samples'],record['name']
    verified.append(dict(name=record['name'],trace=record['trace'],trace_sha256=hashlib.sha256(raw).hexdigest(),
        trace_bytes=len(raw),samples_verified=len(samples)))
print(json.dumps(dict(status='PASS',traces=verified)))
'''
def check(index):
    work=root/'trace_checks03'/f'batch{index:02d}';work.mkdir(parents=True,exist_ok=False)
    selected=[{k:r[k] for k in ('name','trace','gating_samples')} for r in rows[index*6:(index+1)*6]]
    source='records='+repr(selected)+'\n'+remote
    (work/'remote.py').write_text(source)
    command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','shai-ycfeng','timeout 55s python3 -']
    started=datetime.now(timezone.utc).isoformat()
    r=subprocess.run(command,input=source,text=True,capture_output=True,timeout=65)
    (work/'stderr.log').write_text(r.stderr)
    (work/'stdout.json').write_text(r.stdout)
    receipt=dict(argv=command,script_sha256=hashlib.sha256(source.encode()).hexdigest(),
        started_at_utc=started,finished_at_utc=datetime.now(timezone.utc).isoformat(),exit_code=r.returncode,
        expected_traces=len(selected))
    (work/'command.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if r.returncode:raise RuntimeError(f'batch{index:02d} failed: '+r.stderr[:300])
    result=json.loads(r.stdout);assert len(result['traces'])==len(selected)
    print('TRACE_BATCH_PASS',index,len(selected),flush=True)
    return result['traces']
with ThreadPoolExecutor(max_workers=3) as executor:
    batches=list(executor.map(check,range(6)))
traces={r['name']:r for batch in batches for r in batch};assert len(traces)==34
for row in rows:
    verified=traces[row['name']];assert verified['trace']==row['trace']
    row.update(trace_sha256=verified['trace_sha256'],trace_bytes=verified['trace_bytes'])
summary.update(status='NATIVE_DIAGNOSTIC_COLLECTED',all_34_traces_reconciled=True)
(root/'results03.json').write_text(json.dumps(summary,indent=2)+'\n')
print('ALL34_TRACE_CHECKS_PASS',flush=True)

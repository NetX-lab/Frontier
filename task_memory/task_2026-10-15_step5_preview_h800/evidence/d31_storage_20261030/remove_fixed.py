import json, os, subprocess, time
from pathlib import Path
base=Path('/data/ycfeng/tmp/d31_storage_20261030')
plan=json.loads((base/'removal_plan.json').read_text())
allowed={Path('/data/ycfeng/tmp')/n for n in ('d31_pytest','d31_bisect','d31_e_smoke')}
paths=[Path(s) for s in plan['paths']]
assert len(paths)==199 and len(set(paths))==199
for p in paths:
    assert p.parent in allowed and not p.is_symlink(), p
    assert not (p/'.git').exists(), p
refs=[]
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit() or int(proc.name)==os.getpid(): continue
    try:
        links=[proc/'cwd',*(proc/'fd').iterdir()]
        for link in links:
            try: value=os.readlink(link)
            except OSError: continue
            if any(value==str(p) or value.startswith(str(p)+'/') for p in paths):
                refs.append({'pid':proc.name,'path':value})
    except OSError: pass
assert not refs, refs
v=os.statvfs('/data/ycfeng/tmp')
receipt={'started_at':time.time(),'plan':str(base/'removal_plan.json'),'available_before':v.f_bavail*v.f_frsize,'entries':[]}
for p in paths:
    r=subprocess.run(['rm','-rf','--',str(p)],capture_output=True,text=True,timeout=120)
    receipt['entries'].append({'path':str(p),'exit':r.returncode,'removed':not p.exists(),'error':r.stderr[:3000]})
    (base/'removal_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
v=os.statvfs('/data/ycfeng/tmp'); receipt.update(finished_at=time.time(),available_after=v.f_bavail*v.f_frsize,removed_count=sum(x['removed'] for x in receipt['entries']))
(base/'removal_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='entries'}));print('Failures',[(x['path'],x['error'][:200]) for x in receipt['entries'] if not x['removed']])

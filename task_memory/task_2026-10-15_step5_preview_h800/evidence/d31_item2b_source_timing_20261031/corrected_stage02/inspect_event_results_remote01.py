"""Read the exact task-owned event diagnostic, retaining every sample and trace binding."""
from pathlib import Path
import hashlib,json,math,resource,statistics
resource.setrlimit(resource.RLIMIT_AS,(30*1024**3,30*1024**3))
root=Path('/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02')
assert (root/'diagnostic/COMPLETE').is_file()
raw=(root/'diagnostic/observations.json').read_bytes();records=json.loads(raw)
assert len(records)==10
results=[]
def stats(values):
    mean=statistics.mean(values)
    return dict(count=len(values),min=min(values),max=max(values),mean=mean,median=statistics.median(values),std=statistics.pstdev(values),cv=statistics.pstdev(values)/mean if mean else None)
for case in ('h20032_active_dummy_source','h20064_active_source','h20032_all_dummy_source'):
    selected=[r for r in records if r['case']==case]
    expected=['baseline','baseline'] if case=='h20032_all_dummy_source' else ['baseline','prepared_events','prepared_events','baseline']
    assert [r['variant'] for r in selected]==expected
    paths=sorted((root/'diagnostic'/case/'profiler_traces').glob('*.json'),key=lambda p:(p.stat().st_mtime_ns,p.name))
    assert len(paths)==len(selected) and len({p.stat().st_mtime_ns for p in paths})==len(paths)
    for record,path in zip(selected,paths):
        trace_bytes=path.read_bytes();events=json.loads(trace_bytes)['traceEvents']
        scopes=sorted([e for e in events if e.get('cat')=='user_annotation' and str(e.get('name','')).startswith('vidur_')],key=lambda e:e['ts'])
        assert len(scopes)==40
        kernels={e.get('args',{}).get('correlation'):e for e in events if e.get('cat')=='kernel' and 'correlation' in e.get('args',{})}
        calls=[]
        for scope in scopes:
            op=scope['name'].removeprefix('vidur_');assert op in record['statistics']
            launches=[e for e in events if e.get('cat') in ('cuda_runtime','cuda_driver') and 'dur' in e and e['ts']>scope['ts'] and e['ts']+e['dur']<scope['ts']+scope['dur']]
            ks=[kernels[e['args']['correlation']] for e in launches if e.get('args',{}).get('correlation') in kernels]
            assert ks
            intervals=sorted((float(e['ts']),float(e['ts']+e['dur'])) for e in ks)
            start,end=intervals[0];busy=0
            for a,b in intervals[1:]:
                if a<=end:end=max(end,b)
                else:busy+=end-start;start,end=a,b
            busy+=end-start
            calls.append(dict(operator=op,kernel_ms=sum(e['dur'] for e in ks)*1e-3,kernel_count=len(ks),cpu_scope_ms=scope['dur']*1e-3,device_gap_ms=(intervals[-1][1]-intervals[0][0]-busy)*1e-3,kernel_durations_us=[e['dur'] for e in ks]))
        ops={}
        for op,native in record['statistics'].items():
            items=[c for c in calls if c['operator']==op]
            assert len(items)==20 and {c['kernel_count'] for c in items}=={native['kernel_count']}
            kernel=stats([c['kernel_ms'] for c in items])
            if record['method']=='record_function':
                assert not record['event_samples_ms']
                for k in ('min','max','mean','median','std','count'):assert math.isclose(native[k],kernel[k],rel_tol=1e-12,abs_tol=1e-12)
            else:
                assert len(record['event_samples_ms'])==1
                event=stats(record['event_samples_ms'][0][op]);assert event['count']==20
                for k in ('min','max','mean','median','std','count'):assert math.isclose(native[k],event[k],rel_tol=1e-12,abs_tol=1e-12)
            duration={**native,'cv':native['std']/native['mean']}
            ops[op]=dict(duration=duration,quality_pass=duration['cv']<=0.05,paired_kernel=kernel,paired_kernel_quality_pass=kernel['cv']<=0.05,cpu_scope=stats([c['cpu_scope_ms'] for c in items]),device_gap=stats([c['device_gap_ms'] for c in items]),calls=items)
        assert (record['prepared_events'],record['consumed_events'])==((88,88) if record['variant']=='prepared_events' else (0,0))
        results.append(dict(case=case,variant=record['variant'],order_index=record['order_index'],trace_path=str(path),trace_sha256=hashlib.sha256(trace_bytes).hexdigest(),trace_bytes=len(trace_bytes),mtime_ns=path.stat().st_mtime_ns,operators=ops))
files=[]
for relative in ['worker.log','diagnostic/observations.json','diagnostic/COMPLETE']:
    p=root/relative;b=p.read_bytes();files.append(dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
print(json.dumps(dict(status='DIAGNOSTIC_COLLECTED_NOT_PRICE_ADMISSION',root=str(root),observations=json.loads(raw),file_hashes=files,trace_observations=results,all_samples_retained=True,price_publication=False,routing_switch=False),indent=2))

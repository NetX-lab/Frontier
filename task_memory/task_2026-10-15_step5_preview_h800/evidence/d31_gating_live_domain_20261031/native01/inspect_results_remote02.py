"""Verify every planned native call against its retained trace; do not admit prices."""
from pathlib import Path
import csv, hashlib, json, math, resource, statistics, sys
resource.setrlimit(resource.RLIMIT_AS, (30*1024**3,30*1024**3))
root=Path('/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_gating_live_domain_20261031_01/diagnostic')
assert (root/'COMPLETE').is_file()
records=json.loads((root/'observations.json').read_text())
assert len(records)==34 and sum(r['controlled'] for r in records)==26
assert len({r['name'] for r in records})==34
csv.field_size_limit(sys.maxsize)
with (root/'measurements.csv').open() as stream:
    measurements={row['diagnostic_call']:row for row in csv.DictReader(stream)}
missing_producer_columns=('runtime_stack_signature','evidence_kind')
assert all(field not in next(iter(measurements.values())) for field in missing_producer_columns)
identity_fields=('native_binding','measurement_type','moe_routed_precision','gating_runtime_context',
    'gating_runtime_context_impl','profiling_precision','quant_signature','runtime_versions',
    'runtime_fingerprint','source_revision','model_config_revision','model_config_sha256','weight_source',
    'device_name','device_capability','parallel_groups','graph_mode','typed_operator_contracts')
assert len(measurements)==34
observations=[]
for index,record in enumerate(records):
    assert record['order']==index
    path=root/record['trace']; path.resolve().relative_to(root.resolve())
    raw=path.read_bytes(); events=json.loads(raw)['traceEvents']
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
    assert samples==record['gating_samples']
    times=[s['duration_ms'] for s in samples]
    stats=dict(count=len(times),min=min(times),max=max(times),mean=statistics.mean(times),
               median=statistics.median(times),std=statistics.pstdev(times))
    native=record['row']['time_stats']['moe_gating_linear']
    for key,value in stats.items():
        assert math.isclose(value,native[key],rel_tol=1e-12,abs_tol=1e-12),(record['name'],key)
    stats['cv']=stats['std']/stats['mean']
    counts={len(s['kernels']) for s in samples}
    assert len(counts)==1 and next(iter(counts))==native['kernel_count']>0
    quality=stats['cv']<=0.05 and min(times)>0
    assert quality==record['quality_pass']
    facts=json.loads(record['row']['native_facts'])
    selected_record={k:v for k,v in record.items() if k not in ('row','gating_samples')}
    selected_record.update(measurement_identity={k:measurements[record['name']][k] for k in identity_fields},statistics=stats,kernel_count=native['kernel_count'],gating_samples=samples,
       trace_cloud_path=str(path).replace('/mnt/ws-jfs/ycfeng','/mnt/codesign-exp/ycfeng'),
       trace_sha256=hashlib.sha256(raw).hexdigest(),trace_bytes=len(raw),
       native_binding=json.loads(record['row']['native_binding']),native_shared=facts['shared'],
       gate_callables={k:v for k,v in facts['callables'].items() if 'GateLinear' in k},
       gate_backend=record['row']['moe_gating_linear_backend'])
    observations.append(selected_record)
files=[]
for relative in ('observations.json','measurements.csv','COMPLETE'):
    path=root/relative;h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    files.append(dict(path=str(path).replace('/mnt/ws-jfs/ycfeng','/mnt/codesign-exp/ycfeng'),bytes=path.stat().st_size,sha256=h.hexdigest()))
print(json.dumps(dict(status='NATIVE_DIAGNOSTIC_COLLECTED',observations=observations,files=files,
    all_34_traces_reconciled=True,missing_producer_columns=missing_producer_columns,
    identity_limit='The immutable native CSV omitted Step bundle labels; compare recorded runtime versions, image and 17 original identity fields without synthesizing the absent signature.',price_publication=False,routing_switch=False)))

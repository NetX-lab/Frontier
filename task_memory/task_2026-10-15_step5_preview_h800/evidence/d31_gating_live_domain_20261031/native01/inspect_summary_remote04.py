"""Verify every planned native call against its retained trace; do not admit prices."""
from pathlib import Path
import csv, io, hashlib, json, math, resource, statistics, sys, time
resource.setrlimit(resource.RLIMIT_AS, (30*1024**3,30*1024**3))
root=Path('/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_gating_live_domain_20261031_01/diagnostic')
start=time.monotonic()
assert (root/'COMPLETE').is_file()
observation_bytes=(root/'observations.json').read_bytes()
records=json.loads(observation_bytes)
print('OBSERVATIONS_READ_SECONDS',time.monotonic()-start,file=sys.stderr,flush=True)
assert len(records)==34 and sum(r['controlled'] for r in records)==26
assert len({r['name'] for r in records})==34
csv.field_size_limit(sys.maxsize)
csv_bytes=(root/'measurements.csv').read_bytes()
measurements={row['diagnostic_call']:row for row in csv.DictReader(io.StringIO(csv_bytes.decode()))}
print('CSV_READ_SECONDS',time.monotonic()-start,file=sys.stderr,flush=True)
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
    relative=Path(record['trace']);assert not relative.is_absolute() and '..' not in relative.parts
    path=root/relative
    samples=record['gating_samples']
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
       trace_sha256=None,trace_bytes=None,
       native_binding=json.loads(record['row']['native_binding']),native_shared=facts['shared'],
       gate_callables={k:v for k,v in facts['callables'].items() if 'GateLinear' in k},
       gate_backend=record['row']['moe_gating_linear_backend'])
    observations.append(selected_record)
files=[]
for relative,raw in [('observations.json',observation_bytes),('measurements.csv',csv_bytes),('COMPLETE',(root/'COMPLETE').read_bytes())]:
    path=root/relative
    files.append(dict(path=str(path).replace('/mnt/ws-jfs/ycfeng','/mnt/codesign-exp/ycfeng'),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
print('SUMMARY_COMPUTE_SECONDS',time.monotonic()-start,file=sys.stderr,flush=True)
print(json.dumps(dict(status='NATIVE_SUMMARY_COLLECTED_TRACE_CHECK_PENDING',observations=observations,files=files,
    all_34_traces_reconciled=False,missing_producer_columns=missing_producer_columns,
    identity_limit='The immutable native CSV omitted Step bundle labels; compare recorded runtime versions, image and 17 original identity fields without synthesizing the absent signature.',price_publication=False,routing_switch=False)))

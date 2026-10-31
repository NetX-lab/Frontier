"""Complete memory-activity and wait attribution for the same six exact neighborhoods."""
from pathlib import Path
from collections import Counter
import hashlib,json,resource
resource.setrlimit(resource.RLIMIT_AS,(30*1024**3,30*1024**3))
base=Path('/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02/diagnostic/h20032_all_dummy_source/profiler_traces')
specs=[('profiler_trace_e344dfd2.json','355ea2ca366b79851aa9a12a65e1df911790d5ba945b59088719bc569daeb492',11),('profiler_trace_3d55773b.json','6ccdd7b20dffc50f8233111909dcb05da2352c888a0d1558335b50c24d406514',8)]
def finish(event):return float(event['ts'])+float(event.get('dur',0))
def compact(event):
    return {**{key:event[key] for key in ('name','cat','ph','ts','dur','pid','tid') if key in event},'args':{key:value for key,value in event.get('args',{}).items() if key in ('External id','correlation','stream','device','context','cbid','bytes','memory bandwidth (GB/s)','Device Id','name','labels')}}
results=[]
for filename,expected,target in specs:
    path=base/filename;raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest();assert digest==expected
    events=json.loads(raw)['traceEvents']
    cpu=[event for event in events if event.get('cat')=='cpu_op' and 'dur' in event]
    runtime=[event for event in events if event.get('cat') in ('cuda_runtime','cuda_driver') and 'dur' in event]
    device=[event for event in events if event.get('cat') in ('kernel','gpu_memset','gpu_memcpy') and 'dur' in event]
    kernels={event['args']['correlation']:event for event in device if event.get('cat')=='kernel' and 'correlation' in event.get('args',{})}
    linear=sorted((event for event in events if event.get('cat')=='user_annotation' and event.get('name')=='vidur_moe_gating_linear'),key=lambda event:event['ts'])
    routing=sorted((event for event in events if event.get('cat')=='user_annotation' and event.get('name')=='vidur_moe_gating_routing_topk'),key=lambda event:event['ts'])
    assert len(linear)==len(routing)==20
    selected=[]
    for number in (target-1,target,target+1):
        i=number-1;scope=linear[i]
        launches=[event for event in runtime if event['ts']>scope['ts'] and finish(event)<finish(scope) and event.get('args',{}).get('correlation') in kernels]
        assert len(launches)==1;gemm=kernels[launches[0]['args']['correlation']]
        before=finish(routing[i-1])
        sums=[event for event in cpu if event['name']=='aten::sum' and event['ts']>=before and finish(event)<=scope['ts']]
        eviction=min(sums,key=lambda event:event['ts'])
        eviction_runtime=[event for event in runtime if event['ts']>eviction['ts'] and finish(event)<finish(eviction)]
        correlations={event.get('args',{}).get('correlation') for event in eviction_runtime}
        eviction_device=[event for event in device if event.get('args',{}).get('correlation') in correlations]
        lower=min(event['ts'] for event in eviction_device)
        route_launches=[event for event in runtime if event['ts']>routing[i]['ts'] and finish(event)<finish(routing[i]) and event.get('args',{}).get('correlation') in kernels]
        upper=max(finish(kernels[event['args']['correlation']]) for event in route_launches)
        memory=[event for event in device if event.get('cat') in ('gpu_memset','gpu_memcpy') and event['ts']<upper and finish(event)>lower]
        overlaps=[event for event in device if event is not gemm and event['ts']<finish(gemm) and finish(event)>gemm['ts']]
        prior=sorted((event for event in device if event is not gemm and event.get('args',{}).get('stream')==gemm['args'].get('stream') and event.get('args',{}).get('device')==gemm['args'].get('device') and event['ts']<gemm['ts']),key=lambda event:event['ts'])
        selected.append(dict(active_call=number,is_outlier=number==target,eviction_device_events=[compact(event) for event in sorted(eviction_device,key=lambda event:event['ts'])],selected_gpu_memory_events=[compact(event) for event in sorted(memory,key=lambda event:event['ts'])],device_activities_overlapping_gemm=[compact(event) for event in overlaps],same_stream_predecessor=compact(prior[-1]) if prior else None))
    results.append(dict(path=str(path),sha256=digest,bytes=len(raw),device_activity_streams=sorted({str((event.get('cat'),event.get('args',{}).get('device'),event.get('args',{}).get('stream'))) for event in device}),trace_wait_events=[compact(event) for event in runtime if any(token in event['name'].lower() for token in ('wait','synchroniz'))],selected_calls=selected))
print(json.dumps(dict(status='EXACT_TWO_TRACE_MEMORY_SLICES',memory_limit_bytes=30*1024**3,traces=results),indent=2))

"""Inspect L2/launch neighborhoods in the three bound original traces only."""
import json,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parent
items=json.loads((OUT/"original_trace_samples.json").read_text())
all_scopes=json.loads((OUT/"all_tp1_scope_samples.json").read_text())
results=[]
neighborhoods=[]
for item in items:
    events=json.loads(Path(item["local_path"]).read_text())["traceEvents"]
    gpu=sorted([(i,e) for i,e in enumerate(events) if e.get("cat") in ("kernel","gpu_memset")],key=lambda p:p[1]["ts"])
    by_corr={}
    for i,e in gpu:
        if "correlation" in e.get("args",{}):by_corr.setdefault(e["args"]["correlation"],(i,e))
    sums=[(i,e) for i,e in enumerate(events) if e.get("cat")=="cpu_op" and e.get("name")=="aten::sum"]
    outer_sums=[]
    for i,e in sums:
        if not any(j!=i and parent["pid"]==e["pid"] and parent["tid"]==e["tid"] and parent["ts"]<=e["ts"] and parent["ts"]+parent["dur"]>=e["ts"]+e["dur"] for j,parent in sums):
            outer_sums.append((i,e))
    outer_sums.sort(key=lambda p:p[1]["ts"])
    assert len(outer_sums)==20
    l2=[]
    for call_index,(sum_index,scope) in enumerate(outer_sums):
        matched=[]
        for launch_index,launch in enumerate(events):
            if launch.get("cat") not in ("cuda_runtime","cuda_driver") or not all(k in launch for k in ("ts","dur")):
                continue
            if not (launch["ts"]>scope["ts"] and launch["ts"]+launch["dur"]<scope["ts"]+scope["dur"]):continue
            pair=by_corr.get(launch.get("args",{}).get("correlation"))
            if pair:
                gpu_index,gpu_event=pair
                matched.append({"launch_event_index":launch_index,"launch":launch,"gpu_event_index":gpu_index,"gpu_event":gpu_event})
        matched.sort(key=lambda p:p["gpu_event"]["ts"])
        assert len(matched)==3 and [p["gpu_event"]["cat"] for p in matched]==["kernel","gpu_memset","kernel"]
        assert "direct_copy_kernel" in matched[0]["gpu_event"]["name"] and "reduce_kernel" in matched[-1]["gpu_event"]["name"]
        start=matched[0]["gpu_event"]["ts"]
        end=matched[-1]["gpu_event"]["ts"]+matched[-1]["gpu_event"]["dur"]
        target=item["target_samples"][call_index]
        target_gpu=target["kernels"][0]["kernel"]
        assert end<=target_gpu["ts"]
        l2.append({"call_index_zero_based":call_index,"cpu_sum_event_index":sum_index,"cpu_sum":scope,
            "preceding_l2_gpu_events":matched,"copy_kernel_us":matched[0]["gpu_event"]["dur"],
            "reduce_kernel_us":matched[-1]["gpu_event"]["dur"],"l2_gpu_span_us":end-start,
            "l2_end_to_target_start_us":target_gpu["ts"]-end,
            "l2_target_streams":sorted({p["gpu_event"]["args"]["stream"] for p in matched}|{target_gpu["args"]["stream"]})})
    target_samples=item["target_samples"]
    values=[s["kernels"][0]["kernel"]["dur"] for s in target_samples]
    max_index=item["target_max_call_index_zero_based"]
    kernels=[s["kernels"][0]["kernel"] for s in target_samples]
    stable_fields=("grid","block","registers per thread","shared memory","stream","device","context")
    signatures=[json.dumps({"name":k["name"],**{f:k["args"][f] for f in stable_fields}},sort_keys=True) for k in kernels]
    assert len(set(signatures))==1
    launch_durations=[s["kernels"][0]["launch"]["dur"] for s in target_samples]
    cpu_scopes=[s["scope"]["dur"] for s in target_samples]
    launch_to_start=[s["kernels"][0]["kernel"]["ts"]-s["kernels"][0]["launch"]["ts"] for s in target_samples]
    mu=statistics.fmean(values)
    total_squared=sum((v-mu)**2 for v in values)
    summary={"role":item["role"],"width":item["num_tokens"],"operator":item["operator"],
        "trace":item["local_path"],"target_max_index":max_index,"kernel_us_at_max":values[max_index],
        "kernel_median_us":statistics.median(values),"kernel_max_over_median":values[max_index]/statistics.median(values),
        "max_sample_share_of_squared_deviation":(values[max_index]-mu)**2/total_squared,
        "diagnostic_cv_excluding_first":statistics.pstdev(values[1:])/statistics.fmean(values[1:]),
        "count_kernel_name_launch_geometry_stable":True,"kernel_launch_signature":json.loads(signatures[0]),
        "cpu_scope_at_max_us":cpu_scopes[max_index],"cpu_scope_median_us":statistics.median(cpu_scopes),
        "launch_duration_at_max_us":launch_durations[max_index],"launch_duration_median_us":statistics.median(launch_durations),
        "launch_duration_max_us":max(launch_durations),"launch_duration_max_index":launch_durations.index(max(launch_durations)),
        "launch_to_start_at_max_us":launch_to_start[max_index],"launch_to_start_first_last_us":[launch_to_start[0],launch_to_start[-1]],
        "l2_copy_at_max_us":l2[max_index]["copy_kernel_us"],"l2_copy_median_us":statistics.median(x["copy_kernel_us"] for x in l2),
        "l2_reduce_at_max_us":l2[max_index]["reduce_kernel_us"],"l2_reduce_median_us":statistics.median(x["reduce_kernel_us"] for x in l2),
        "l2_span_at_max_us":l2[max_index]["l2_gpu_span_us"],"l2_span_median_us":statistics.median(x["l2_gpu_span_us"] for x in l2),
        "l2_span_min_max_us":[min(x["l2_gpu_span_us"] for x in l2),max(x["l2_gpu_span_us"] for x in l2)],
        "l2_duration_spike_coincides_with_target_max":l2[max_index]["l2_gpu_span_us"]==max(x["l2_gpu_span_us"] for x in l2),
        "all_l2_and_target_on_one_stream":all(len(x["l2_target_streams"])==1 for x in l2),
        "underlying_cause":"UNKNOWN","confirmed_discriminator":"Original variance is in a single CUDA kernel duration, with constant count/name/launch geometry; host scope and queue waiting are not added to the KERNEL_ONLY statistic."}
    selected_calls=range(max(max_index-1,0),min(max_index+2,20))
    for call_index in selected_calls:
        sample=target_samples[call_index]
        kernel_index=sample["kernels"][0]["kernel_event_index"]
        position=next(j for j,(i,e) in enumerate(gpu) if i==kernel_index)
        earliest=l2[call_index]["preceding_l2_gpu_events"][0]["gpu_event_index"]
        start_position=next(j for j,(i,e) in enumerate(gpu) if i==earliest)
        slice_events=[]
        for event_index,event in gpu[start_position:position+3]:
            launches=[{"event_index":j,"event":launch} for j,launch in enumerate(events)
                if launch.get("cat") in ("cuda_runtime","cuda_driver") and "correlation" in event.get("args",{})
                and launch.get("args",{}).get("correlation")==event["args"]["correlation"]]
            slice_events.append({"gpu_event_index":event_index,"gpu_event":event,"matching_launches":launches,
                "start_relative_to_target_us":event["ts"]-sample["kernels"][0]["kernel"]["ts"]})
        scope_samples=[s for s in all_scopes if s["trace_filename"]==Path(item["local_path"]).name
            and s["operator"]!="emb" and s["scope_call_index_zero_based"]==call_index]
        neighborhoods.append({"role":item["role"],"width":item["num_tokens"],"operator":item["operator"],
            "call_index_zero_based":call_index,"is_target_max":call_index==max_index,
            "trace_sha256":item["local_sha256"],"l2":l2[call_index],"target_sample":sample,
            "gpu_launch_neighborhood":slice_events,"same_repeat_native_scope_samples":scope_samples})
    results.append({"summary":summary,"all_20_l2_repeats":l2})
(OUT/"l2_launch_discriminators.json").write_text(json.dumps(results,indent=2)+"\n")
(OUT/"outlier_neighborhoods.json").write_text(json.dumps(neighborhoods,indent=2)+"\n")
print(json.dumps([x["summary"] for x in results],indent=2))

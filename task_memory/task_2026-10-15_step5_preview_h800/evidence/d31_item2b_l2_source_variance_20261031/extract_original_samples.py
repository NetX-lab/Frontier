"""Project the three original traces using the producer's exact correlation rules."""
import csv,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent
DIRECT=Path("/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results")
csv.field_size_limit(16*1024*1024)
index=json.loads((OUT/"recovered_trace_index.json").read_text())
result=[]
all_samples=[]
for item in index:
    raw=Path(item["local_path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==item["remote_sha256"]
    trace=json.loads(raw)
    events=trace["traceEvents"]
    kernels={}
    for i,event in enumerate(events):
        if event.get("cat")=="kernel" and "correlation" in event.get("args",{}):
            kernels.setdefault(event["args"]["correlation"],(i,event))
    operations={}
    for scope_index,scope in enumerate(events):
        if scope.get("cat")!="user_annotation" or not scope.get("name","").startswith("vidur_"):
            continue
        assert "ts" in scope and "dur" in scope
        operator=scope["name"].removeprefix("vidur_")
        samples=operations.setdefault(operator,[])
        matched=[]
        for launch_index,launch in enumerate(events):
            if not ("ts" in launch and "dur" in launch and launch["ts"]>scope["ts"] and launch["ts"]+launch["dur"]<scope["ts"]+scope["dur"]):
                continue
            if launch.get("cat") not in ("cuda_runtime","cuda_driver"):
                continue
            kernel=kernels.get(launch.get("args",{}).get("correlation"))
            if kernel is not None:
                kernel_index,kernel_event=kernel
                matched.append({"launch_event_index":launch_index,"launch":launch,
                    "kernel_event_index":kernel_index,"kernel":kernel_event})
        sample={"scope_call_index_zero_based":len(samples),"scope_event_index":scope_index,
            "operator":operator,"scope":scope,"kernel_count":len(matched),
            "kernel_ms":sum(k["kernel"]["dur"] for k in matched)*1e-3,
            "kernels":matched}
        assert sample["kernel_ms"]>0
        samples.append(sample)
    source=DIRECT/f"item2b_l2_linear_{item['role'].lower()}_20261030_01"/"collection.json"
    collection=json.loads(source.read_text())
    receipt=next(f for f in collection["files"] if f["method"]=="KERNEL_ONLY")
    with open(receipt["path"]) as handle: rows=list(csv.DictReader(handle))
    row=rows[item["original_csv_row_index"]]
    assert row["num_tensor_parallel_workers"]=="1" and int(row["num_tokens"])==item["num_tokens"]
    comparisons={}
    for operator,samples in operations.items():
        values=[s["kernel_ms"] for s in samples]
        count_values=[s["kernel_count"] for s in samples]
        assert len(set(count_values))==1
        stats={"min":min(values),"max":max(values),"mean":statistics.fmean(values),
            "median":statistics.median(values),"std":statistics.pstdev(values),
            "count":len(values),"kernel_count":count_values[0]}
        original={k:float(row[f"time_stats.{operator}.{k}"]) for k in stats}
        errors={k:abs(stats[k]-original[k]) for k in stats}
        assert max(errors.values())<=1e-12,(item["operator"],operator,errors)
        comparisons[operator]={"original":original,"recovered":stats,"absolute_errors":errors,
            "cv":stats["std"]/stats["mean"]}
        if operator!="emb": assert len(samples)==20 and count_values==[1]*20
        for sample in samples:
            all_samples.append({"trace_filename":Path(item["local_path"]).name,"role":item["role"],"num_tokens":item["num_tokens"],**sample})
    assert set(operations)=={"emb","input_cast","input_layernorm","post_attention_layernorm","final_residual"}
    target=operations[item["operator"]]
    assert len(target)==20
    cv=comparisons[item["operator"]]["cv"]
    assert cv>0.05
    trace_metadata={k:v for k,v in trace.items() if k!="traceEvents"}
    result.append({**item,"original_csv_receipt":receipt,"trace_metadata":trace_metadata,
        "binding":"Single-GPU TP1 first plan; descending token order and unique trace mtimes; all five original TP1 scope summaries/counts match within 1e-12.",
        "statistics_match":comparisons,"target_samples":target,
        "target_cv":cv,"target_cv_gate_pass":False,
        "scope_sample_counts":{k:len(v) for k,v in operations.items()},
        "target_max_call_index_zero_based":max(range(20),key=lambda j:target[j]["kernel_ms"]),
        "target_kernel_ms":[s["kernel_ms"] for s in target]})
(OUT/"original_trace_samples.json").write_text(json.dumps(result,indent=2)+"\n")
(OUT/"all_tp1_scope_samples.json").write_text(json.dumps(all_samples,indent=2)+"\n")
with (OUT/"target_kernel_samples.csv").open("w",newline="") as handle:
    fields=["role","num_tokens","operator","call_index_zero_based","kernel_duration_us","kernel_name","scope_duration_us","launch_duration_us","launch_to_kernel_start_us","trace_sha256","kernel_event_index"]
    writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
    for item in result:
        for sample in item["target_samples"]:
            k=sample["kernels"][0];kernel,launch=k["kernel"],k["launch"]
            writer.writerow({"role":item["role"],"num_tokens":item["num_tokens"],"operator":item["operator"],
                "call_index_zero_based":sample["scope_call_index_zero_based"],"kernel_duration_us":kernel["dur"],
                "kernel_name":kernel["name"],"scope_duration_us":sample["scope"]["dur"],
                "launch_duration_us":launch["dur"],"launch_to_kernel_start_us":kernel["ts"]-launch["ts"],
                "trace_sha256":item["local_sha256"],"kernel_event_index":k["kernel_event_index"]})
summary={"status":"ORIGINAL_TRACE_BINDING_AND_CV_REPRODUCTION_PASS","traces":len(result),
    "target_kernel_samples":sum(len(x["target_samples"]) for x in result),
    "original_scope_summaries_matched":sum(len(x["statistics_match"]) for x in result),
    "original_statistic_fields_matched":sum(len(s["absolute_errors"]) for x in result for s in x["statistics_match"].values()),
    "targets":[{"role":x["role"],"width":x["num_tokens"],"operator":x["operator"],"cv":x["target_cv"],
        "kernel_ms":x["target_kernel_ms"],"max_sample_index":x["target_max_call_index_zero_based"],
        "max_abs_statistic_error":max(e for s in x["statistics_match"].values() for e in s["absolute_errors"].values())} for x in result]}
(OUT/"original_variance_reproduction.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))

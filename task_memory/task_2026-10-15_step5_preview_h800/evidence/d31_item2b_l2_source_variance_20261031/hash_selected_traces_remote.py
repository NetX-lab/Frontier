"""Hash only the three selected original traces; never inspect platform state."""
import json,hashlib
from pathlib import Path
SELECTION = [{'role': 'DECODE', 'method': 'KERNEL_ONLY', 'num_tokens': 2, 'operator': 'final_residual', 'original_csv_row_index': 7, 'producer_tp': 1, 'trace_mtime_order_index': 7, 'expected_role_trace_count': 18, 'path': '/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_f27be4e9.json', 'bytes': 460980, 'mtime_ns': 1793419694235413405}, {'role': 'DECODE', 'method': 'KERNEL_ONLY', 'num_tokens': 4, 'operator': 'post_attention_layernorm', 'original_csv_row_index': 6, 'producer_tp': 1, 'trace_mtime_order_index': 6, 'expected_role_trace_count': 18, 'path': '/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_ca232908.json', 'bytes': 461005, 'mtime_ns': 1793419694017971471}, {'role': 'PREFILL', 'method': 'KERNEL_ONLY', 'num_tokens': 1, 'operator': 'input_layernorm', 'original_csv_row_index': 1, 'producer_tp': 1, 'trace_mtime_order_index': 1, 'expected_role_trace_count': 4, 'path': '/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_fbb99f4c.json', 'bytes': 460342, 'mtime_ns': 1793419643191970449}]
result=[]
for item in SELECTION:
    path=Path(item["path"])
    before=path.stat()
    assert before.st_mtime_ns==item["mtime_ns"] and before.st_size==item["bytes"]
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    result.append({**item,"remote_sha256":digest})
print(json.dumps(result,indent=2))

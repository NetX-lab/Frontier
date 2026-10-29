"""Diagnostic only (D31.10): clone the G (h200_64) queue-of-two command for a Frontier decode
step-time-versus-batch run with the stage-batch and EP-wave ledgers.

84 requests of 6144/1024 arrive every 0.2 s, so each of the four decode engines grows to about
21 running requests. The predictor cache of the finished G host run is reused.
Usage: build_curve.py <label> <time_limit_s>"""
import csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
label, time_limit = sys.argv[1], sys.argv[2]
trace = HERE / "trace.csv"
with trace.open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["arrived_at", "num_prefill_tokens", "num_decode_tokens"])
    for index in range(84):
        writer.writerow([round(0.2 * index, 3), 6144, 1024])
command = json.loads(Path("/data/ycfeng/tmp/d31_e05_run/h200_64_w01_q2/command.json").read_text())
flag_values = {
    "--trace_request_generator_config_trace_file": str(trace),
    "--metrics_config_output_dir": str(HERE / label / "metrics"),
    "--metrics_config_cache_dir": "/data/ycfeng/tmp/d31_e05_run/h200_64_m04_host/cache",
    "--metrics_config_run_id": label,
}
out, index = [], 0
while index < len(command):
    token = command[index]
    if token in flag_values:
        out += [token, flag_values.pop(token)]
        index += 2
        continue
    if token == "--no-metrics_config_store_frontier_stage_batch_ledger":
        token = "--metrics_config_store_frontier_stage_batch_ledger"
    out.append(token)
    index += 1
assert not flag_values, flag_values
out += ["--time_limit", time_limit]
(HERE / label).mkdir(exist_ok=True)
(HERE / label / "command.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out)[:300])

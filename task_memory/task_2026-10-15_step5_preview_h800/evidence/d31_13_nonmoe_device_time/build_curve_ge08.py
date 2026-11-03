"""Diagnostic only (D31.13 follow-up 2): ge08 G (h200_64) command turned into a decode
step-time-versus-batch run with the stage-batch and EP-wave ledgers.

Same construction as the D31.10 curve (evidence/d31_diag_scripts_20261029/build_curve.py), but
from the ge08 command on frozen source 604385e0: 84 requests of 6144/1024 arrive every 0.2 s,
so each of the four decode engines grows to about 21 running requests within the time limit.
The predictor cache is a copy of the finished ge08 G cache. The post-option-4 budget
(D31.13 review 8e619d45) reuses this builder on the ge10 G command with run ID curve_ge10.
Usage: build_curve_ge08.py <G command.json> <output dir> <cache dir> <time_limit_s> [run_id]"""
import csv
import json
import sys
from pathlib import Path

ge08_command, output, cache, time_limit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
run_id = sys.argv[5] if len(sys.argv) > 5 else "curve_ge08"
output.mkdir(parents=True, exist_ok=True)
trace = output / "trace.csv"
with trace.open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["arrived_at", "num_prefill_tokens", "num_decode_tokens"])
    for index in range(84):
        writer.writerow([round(0.2 * index, 3), 6144, 1024])
command = json.loads(ge08_command.read_text())
flag_values = {
    "--trace_request_generator_config_trace_file": str(trace),
    "--metrics_config_output_dir": str(output / "metrics"),
    "--metrics_config_cache_dir": cache,
    "--metrics_config_run_id": run_id,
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
if flag_values or "--metrics_config_store_frontier_stage_batch_ledger" not in out:
    raise SystemExit(f"The G command lacks expected flags: {flag_values}")
out += ["--time_limit", time_limit]
(output / "command.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out)[:400])

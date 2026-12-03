"""Run each model config that the roofline predictor type covers on H200 and print its request times.

From the repository root, with an output directory that does not exist yet:

    python tests/integration/run_roofline_model_configs.py --output-root <dir> [--case <name> ...]

A roofline run stops at start-up when an operator of its model has no roofline work
model, so a case that exits with 0 has priced every operator the simulator asked for.
Each case runs under the audit of tests/integration/test_roofline_matrix.py, and it
passes only when it also read nothing under data/profiling, trained nothing, left
its predictor cache empty, and wrote one system_metrics.json that names the roofline
predictor type and reports every request of the case as completed.
The Qwen configs run the co-location MoE or dense example with one short request;
DeepSeek-V4-Flash runs two pinned v0.28.0 reference cases with roofline timing instead
of their dummy timing; Step-5-Preview runs the H200 P/D workload command with one
request. The times are idealized estimates, not calibration evidence.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
AUDITED_SIMULATOR = REPO / "tests/integration/test_roofline_matrix.py"
ROOFLINE = ("--execution_time_predictor_config_type", "roofline")
H200_FLAGS = {"replica_config_device": "h200", "replica_config_network_device": "h200_dgx"}
SMOKE_WORKLOAD = {"ENABLE_DUMMY_MODE": "false", "NUM_REQUESTS": "1", "PREFILL_TOKENS": "8", "DECODE_TOKENS": "2"}
# The memory planner counts 602.8 GB of parameters per device on eight H200, above their 136.3 GB budget.
EXPLICIT_KV_BLOCKS = (
    "--vllm_v1_scheduler_config_num_blocks_mode", "explicit", "--vllm_v1_scheduler_config_num_blocks", "4096",
)
# The stage-batch ledger requires its operator times to sum to the stage time, which for
# DeepSeek-V4 is the critical path of its parallel streams.
DSV4_FLAGS = (
    "--no-metrics_config_store_frontier_stage_batch_ledger",
    "--no-metrics_config_store_frontier_stage_batch_ledger_summary",
    "--no-metrics_config_enable_op_level_tracing",
    "--no-metrics_config_enable_per_layer_expansion",
)
DUMMY_TIMING_FLAGS = {
    "--random_forrest_execution_time_predictor_config_enable_dummy_mode": 0,
    "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms": 1,
}


def _moe(model, experts, topk, attn_tp, moe_tp, moe_ep, *extra):
    settings = {"MODEL_NAME": model, "TOTAL_EXPERTS": experts, "ROUTER_TOPK": topk,
                "ATTN_TP": attn_tp, "MOE_TP": moe_tp, "MOE_EP": moe_ep}
    return "moe", {key: str(value) for key, value in settings.items()}, extra


COLOCATION_CASES = {
    "qwen3_235b": _moe("Qwen3-235B-A22B", 128, 8, 8, 1, 8),
    "qwen3_235b_layers96": _moe("Qwen3-235B-A22B__layers96", 128, 8, 8, 1, 8),
    "qwen3_30b_tiny": _moe("Qwen3-30B-A3B-tiny", 16, 8, 4, 2, 2),
    "qwen3_8_mxfp4": _moe("Qwen3.8-2.4T-A95B-Quark-MXFP4", 512, 10, 8, 8, 1, *EXPLICIT_KV_BLOCKS),
    "qwen2_dense": ("dense", {"MODEL_NAME": "qwen2_dense_test", "ATTN_TP": "2"}, ()),
    "qwen2_moe": _moe("qwen2_moe_example", 60, 4, 4, 1, 4),
    "qwen3_30b": _moe("qwen3-a3b-30b-moe", 128, 8, 4, 1, 4),
    "qwen3_next_l2": _moe("qwen3-next-80b-a3b-instruct-reduced-l2", 512, 10, 4, 1, 4),
    "qwen3_next_l20": _moe("qwen3-next-80b-a3b-instruct-reduced-l20", 512, 10, 4, 1, 4),
}
DSV4_CASES = {"deepseek_v4_colocation": "dsv4_colocation_offline_dp4", "deepseek_v4_pdd": "dsv4_pdd_offline_engine_step"}
# Requests, prompt tokens and decode tokens of the Step-5-Preview trace.
STEP5_CASES = {"step5_preview_pdd": (1, 2048, 3)}
CASES = (*COLOCATION_CASES, *DSV4_CASES, *STEP5_CASES)


def _metrics_flags(name: str, out: Path) -> list[str]:
    return ["--metrics_config_output_dir", str(out / "metrics"), "--metrics_config_cache_dir", str(out / "cache"),
            "--metrics_config_run_id", name]


def _audited(argv: list[str]) -> list[str]:
    module = argv.index("-m")
    return [*argv[:module], str(AUDITED_SIMULATOR), *argv[module:]]


def _colocation_command(name: str, out: Path) -> tuple[list[str], dict[str, str], int]:
    example, settings, extra = COLOCATION_CASES[name]
    python = out / "audited-python"
    python.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(AUDITED_SIMULATOR))} \"$@\"\n")
    python.chmod(0o700)
    environment = {**SMOKE_WORKLOAD, **settings, "PYTHON_BIN": str(python),
                   "METRICS_OUTPUT_DIR": str(out / "metrics"), "RUN_ID": name}
    device_flags = [item for flag, value in H200_FLAGS.items() for item in (f"--{flag}", value)]
    script = REPO / f"examples/architecture/co-location/offline/{example}_model_basic.sh"
    return ["bash", str(script), "--", *device_flags, *ROOFLINE, *extra,
            "--metrics_config_cache_dir", str(out / "cache")], environment, int(SMOKE_WORKLOAD["NUM_REQUESTS"])


def _on_h200(flag: str, value: str) -> str:
    for suffix, device in H200_FLAGS.items():
        if flag == f"--{suffix}" or flag.endswith(f"_{suffix}"):
            return device
    return value


def _dsv4_command(name: str, out: Path) -> tuple[list[str], dict[str, str], int]:
    fixtures = REPO / "tests/fixtures/vllm_versions/v0.28.0"
    cases = {case["case_id"]: case for case in json.loads((fixtures / "reference_cases.json").read_text())["cases"]}
    case_id = DSV4_CASES[name]
    args = [*cases[case_id]["args"], *cases[case_id]["merged_args"]]
    kept: list[str] = []
    index = 0
    while index < len(args):
        if args[index] in DUMMY_TIMING_FLAGS:
            index += 1 + DUMMY_TIMING_FLAGS[args[index]]
            continue
        value = args[index].replace("{inputs}", str(fixtures / "inputs" / case_id))
        kept.append(_on_h200(kept[-1], value) if kept else value)
        index += 1
    requests = len((fixtures / "inputs" / case_id / "requests.csv").read_text().splitlines()) - 1
    return _audited([sys.executable, "-m", "frontier.main", *kept, *ROOFLINE, *DSV4_FLAGS,
                     *_metrics_flags(name, out)]), {}, requests


def _step5_command(name: str, out: Path) -> tuple[list[str], dict[str, str], int]:
    from tests.integration.step5_pd.frontier_workload import command

    requests, prompt_tokens, decode_tokens = STEP5_CASES[name]
    trace = out / "trace.csv"
    trace.write_text("arrived_at,num_prefill_tokens,num_decode_tokens\n" + "".join(
        f"{index}.0,{prompt_tokens},{decode_tokens}\n" for index in range(requests)))
    engine = json.loads((REPO / "tests/integration/step5_pd/canonical_run_h200.json").read_text())["engine"]
    return _audited([*command("h200_32", engine, trace, out, {}, False, None, False), *ROOFLINE]), {}, requests


def request_times(out: Path, expected_requests: int) -> dict:
    """Request times of a case, with each reason its output is not that of a completed roofline run."""
    files = sorted(out.rglob("system_metrics.json"))
    if len(files) != 1:
        return {"result_failures": [f"{len(files)} system_metrics.json files, expected 1"]}
    metrics = json.loads(files[0].read_text())
    metadata = metrics["simulation_metadata"]
    reported = {
        "predictor_type": metadata["execution_time_predictor_type"],
        "requests": metadata["total_requests"],
        "completed_requests": metadata["completed_requests"],
    }
    expected = {"predictor_type": "roofline", "requests": expected_requests, "completed_requests": expected_requests}
    times = {f"{section}_mean_ms": metrics[f"{section}_statistics"]["mean"]
             for section in ("ttft", "tpot", "request_e2e_time")}
    failures = [f"{key}={reported[key]}, expected {value}" for key, value in expected.items() if reported[key] != value]
    failures += [f"{name}={times[name]}, expected a time above zero"
                 for name in ("ttft_mean_ms", "request_e2e_time_mean_ms") if not (times[name] or 0) > 0]
    return {**reported, **times, "result_failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append", help="run only these cases (default: all)")
    args = parser.parse_args()
    builders = {**dict.fromkeys(COLOCATION_CASES, _colocation_command), **dict.fromkeys(DSV4_CASES, _dsv4_command),
                **dict.fromkeys(STEP5_CASES, _step5_command)}
    results = {}
    for name in args.case or CASES:
        out = args.output_root.resolve() / name
        cache = out / "cache"
        cache.mkdir(parents=True)
        audit_failures = out / "audit-failures"
        command, overrides, expected_requests = builders[name](name, out)
        environment = {**os.environ, "PYTHONPATH": str(REPO), "WANDB_DISABLED": "true", "VIDUR_DISABLE_WANDB": "1",
                       "ROOFLINE_EMPTY_CACHE": str(cache), "ROOFLINE_PROBE_FAILURES": str(audit_failures),
                       **overrides}
        with (out / "run.log").open("w") as log:
            code = subprocess.run(command, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
        results[name] = {
            "exit_code": code,
            "audited": "Roofline probes installed." in (out / "run.log").read_text(),
            "measured_input_accesses": audit_failures.read_text().splitlines() if audit_failures.exists() else [],
            "predictor_cache_entries": len(list(cache.iterdir())),
            **(request_times(out, expected_requests) if code == 0 else {}),
        }
        print(name, json.dumps(results[name]), flush=True)
    (args.output_root / "summary.json").write_text(json.dumps(results, indent=1) + "\n")
    return int(any(
        result["exit_code"] or not result["audited"] or result["measured_input_accesses"]
        or result["predictor_cache_entries"] or result.get("result_failures")
        for result in results.values()
    ))


if __name__ == "__main__":
    sys.exit(main())

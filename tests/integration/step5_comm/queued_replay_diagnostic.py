"""Observe queue-matched Step5 b16 replays after every unprofiled measurement.

Run under torchrun with the benchmark JSON plus explicit diagnostic phases.
Profiler clocks are local to each rank and capture; no price is exported.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from frontier.logger import set_log_level
from frontier.profiling.collectives.vllm_collective_benchmark import (
    CollectiveRunner, RUN_SETTINGS, active_dp_rails,
)
from frontier.profiling.collectives.vllm_forward_collectives import (
    ModelShape, ServingParallelism, call_bytes, forward_collectives,
    group_members, scenarios_from_grid,
)


def plan_case(config):
    """Validate the single native payload using the existing CPU planner."""
    parallel = ServingParallelism.from_engine(config["engine"])
    if (parallel.tensor_parallel_size, parallel.data_parallel_size,
            parallel.pipeline_parallel_size) != (8, 4, 1):
        raise ValueError("This diagnostic requires TP8/DP4/PP1")
    model = ModelShape.from_hf_config(json.loads(Path(config["model_config"]).read_text()))
    cases = [(s, c) for s in scenarios_from_grid(parallel, config["grid"])
             for c in forward_collectives(model, parallel, s,
                 native_call_names=config["grid"].get("native_call_names"))]
    if len(cases) != 1:
        raise ValueError("Select exactly one scenario and native call")
    scenario, call = cases[0]
    if (scenario.name != "graph_decode_b16" or not call.captured
            or scenario.tokens_per_dp_rank != (16,) * parallel.data_parallel_size
            or call.name != "moe_dispatch_all_gatherv_bf16"
            or active_dp_rails(parallel, call, scenario, False) != tuple(range(8))):
        raise ValueError("Select graph_decode_b16 / moe_dispatch_all_gatherv_bf16 on all eight rails")
    phases = [(p["name"], p["calls_per_repeat"]) for p in config["phases"]]
    if phases != [("before5", 5), ("single1", 1), ("after5", 5)]:
        raise ValueError("phases must explicitly specify before5/5, single1/1, after5/5")
    settings = {key: int(config[key]) for key in RUN_SETTINGS}
    if (settings["repeats"], settings["passes"], config["diagnostic_repeats"]) != (30, 3, 3):
        raise ValueError("Use repeats=30, passes=3 and diagnostic_repeats=3")
    plan = dict(config=config, cases=1, scenario=asdict(scenario), call=asdict(call),
                group_ranks=[group_members(parallel, call.group, r) for r in range(8)],
                bytes=call_bytes(call, parallel, 0), measurements=len(phases) * settings["passes"],
                clock_scope="rank_local_profiler_us_per_capture; host clocks are uncalibrated",
                interpretation="Raw observations only; cross-rank device start simultaneity is UNVERIFIED")
    return parallel, scenario, call, settings, plan


def advisory(errors, label, operation):
    """Keep auxiliary failures separate from native execution failures."""
    try:
        return operation()
    except Exception as error:
        message = f"{label}: {error!r}"
        errors.append(message)
        print("STEP5_COMM_ADVISORY", message, flush=True, file=sys.stderr)
        return None


def close_observer(context, errors, label):
    exception = sys.exc_info()
    advisory(errors, label, lambda: context.__exit__(*exception))


def enter_observer(runner, factory, errors, label):
    """All ranks agree to enter native collectives only after observer entry."""
    context, entered = None, False
    try:
        context = factory()
        context.__enter__()
        entered = True
    except Exception as error:
        errors.append(f"{label}: {error!r}")
    ready = [None] * runner.parallel.world_size
    runner.torch.distributed.all_gather_object(ready, entered, group=runner.instance_cpu)
    failed = [rank for rank, ok in enumerate(ready) if not ok]
    if failed:
        message = f"{label}: skipped on every rank; entry failed on ranks {failed}"
        errors.append(message)
        print("STEP5_COMM_ADVISORY", message, flush=True, file=sys.stderr)
        if context is not None:
            close_observer(context, errors, label + " cleanup")
        return None
    return context


def runtime_receipt(runner, config):
    errors = []
    runtime = advisory(errors, "runtime", runner.communicators)
    native_facts = None
    if "profile_manifest" in config:
        def verify():
            import os
            from frontier.profiling.common.runtime_identity import verify_step5_profile_runtime
            if (os.environ.get("FRONTIER_STEP5_PROFILE_MANIFEST") != config["profile_manifest"]
                    or any(os.environ.get(k) != v for k, v in config["native_environment"].items())):
                raise ValueError("Actual collector binding/environment differs from prepared input")
            return verify_step5_profile_runtime(config["profile_manifest"],
                callables=[runner.groups["dp"].all_gatherv])
        native_facts = advisory(errors, "native_identity", verify)
    return dict(runtime=runtime, native_facts=native_facts, errors=errors)


def raw_events(profile, torch, scopes, errors):
    rows = []
    events = advisory(errors, "profiler events", lambda: list(profile.events()))
    for event in events or []:
        row = {}
        def read():
            row.update(name=event.name, device_type=str(event.device_type),
                       kind="device" if event.device_type == torch.autograd.DeviceType.CUDA
                       else "graph_launch" if event.name == "cudaGraphLaunch"
                       else "scope" if event.name in scopes else "cpu",
                       id=event.id, thread=event.thread, device_index=event.device_index)
            row.update(start_us=event.time_range.start, end_us=event.time_range.end)
        advisory(errors, "event fields", read)
        rows.append(row)
    return rows


def diagnose(runner, call, run, phase, pass_index, sleep_cycles, sleep_us, cycles_per_us, config):
    torch = runner.torch
    errors = []
    prefix = f"queued_replay/{phase['name']}/pass{pass_index}"
    samples = [dict(repeat=i, scope=f"{prefix}/repeat{i}", skipped=True,
                    call_us=None, event_total_us=None, queue_held=None, enqueue_us=None)
               for i in range(config["diagnostic_repeats"])]
    local = dict(rank=runner.rank, host=runner.hosts[runner.instance_rank],
                 device=str(runner.device), queue_sleep_cycles=sleep_cycles,
                 queue_sleep_us=sleep_us, sleep_cycles_per_us=cycles_per_us,
                 host_wall_ns=time.time_ns(), host_perf_counter_ns=time.perf_counter_ns(),
                 clock_scope=f"rank{runner.rank}/{prefix}; rank-local profiler microseconds",
                 samples=samples, events=[], trace_path=None, errors=errors)
    profile = enter_observer(runner, lambda: torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]), errors, "profiler enter")
    if profile is None:
        return local
    try:
        for sample in samples:
            scope = enter_observer(runner, lambda: torch.profiler.record_function(sample["scope"]),
                                   errors, sample["scope"])
            if scope is None:
                continue
            try:
                sample.update(host_wall_ns=time.time_ns(), host_perf_counter_ns=time.perf_counter_ns())
                per_call, held, enqueue = runner.gpu_repeat(run, runner.groups[call.group], sleep_cycles)
                sample.update(skipped=False, call_us=per_call,
                              event_total_us=per_call * phase["calls_per_repeat"],
                              queue_held=held, enqueue_us=enqueue)
            finally:
                close_observer(scope, errors, sample["scope"] + " exit")
    finally:
        close_observer(profile, errors, "profiler exit")
    local["events"] = raw_events(profile, torch, {s["scope"] for s in samples}, errors)
    trace = Path(config["output_dir"]) / f"rank{runner.rank}_{phase['name']}_pass{pass_index}.trace.json"
    def export():
        trace.parent.mkdir(parents=True, exist_ok=True)
        profile.export_chrome_trace(str(trace))
        return str(trace)
    local["trace_path"] = advisory(errors, "trace export", export)
    return local


def execute(config, parallel, scenario, call, settings, plan):
    runner = CollectiveRunner(parallel, settings, engine=config["engine"])
    output = Path(config["output_dir"])
    receipts = runner.gather(runtime_receipt(runner, config))
    if runner.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        with (output / "plan.json").open("x") as log:
            json.dump({**plan, "runtime": receipts[0]["runtime"], "per_rank_runtime": receipts}, log, indent=2)
    prepared = {}
    for phase in config["phases"]:
        count = phase["calls_per_repeat"]
        if count not in prepared:
            runner.settings["calls_per_repeat"] = count
            prepared[count] = runner.prepare(call)
    numeric_fields = ("call_us", "launch_call_us", "queue_held", "launch_enqueue_us", "enqueue_us",
                      "queue_sleep_us", "queue_sleep_cycles", "sleep_cycles_per_us")
    schedule = []
    with ((output / "measurements.jsonl").open("x") if runner.rank == 0 else nullcontext()) as log:
        for phase in config["phases"]:
            count = phase["calls_per_repeat"]
            runner.settings["calls_per_repeat"] = count
            issue, run = prepared[count]  # Keep the captured tensor owners alive through diagnostics.
            for pass_index in range(settings["passes"]):
                runner.torch.distributed.barrier(group=runner.instance_cpu)
                local = runner.time_call(call, run)
                sleep_cycles = round(local["queue_sleep_us"] * runner.sleep_cycles_per_us)
                schedule.append((phase, pass_index, sleep_cycles, local["queue_sleep_us"], runner.sleep_cycles_per_us))
                local.update(queue_sleep_cycles=sleep_cycles, sleep_cycles_per_us=runner.sleep_cycles_per_us,
                             bytes=call_bytes(call, parallel, runner.instance_rank))
                for field in ("buffer_receipt", "execution_policy"):
                    if hasattr(issue, field):
                        local[field] = getattr(issue, field)
                gathered = runner.gather(local)
                if gathered is not None:
                    record = dict(runner.call_record(scenario, call, gathered), phase=phase["name"],
                                  calls_per_repeat=count, **{"pass": pass_index})
                    record.update({f"per_rank_{field}": [r[field] for r in gathered] for field in numeric_fields})
                    for field in ("buffer_receipt", "execution_policy"):
                        if any(field in r for r in gathered):
                            record[field] = {str(i): r[field] for i, r in enumerate(gathered) if field in r}
                    log.write(json.dumps(record) + "\n")
                    log.flush()
    # Rank zero must close all numeric records before any rank enters a profiler.
    runner.torch.distributed.barrier(group=runner.instance_cpu)
    with ((output / "queued_diagnostics.jsonl").open("x") if runner.rank == 0 else nullcontext()) as log:
        for phase, pass_index, sleep_cycles, sleep_us, cycles_per_us in schedule:
            count = phase["calls_per_repeat"]
            runner.settings["calls_per_repeat"] = count
            issue, run = prepared[count]
            local = diagnose(runner, call, run, phase, pass_index, sleep_cycles, sleep_us, cycles_per_us, config)
            gathered = runner.gather(local)
            if gathered is not None:
                record = dict(phase=phase["name"], calls_per_repeat=count, scenario=scenario.name,
                              call=call.name, per_rank=gathered, **{"pass": pass_index})
                record.update(per_rank_host_wall_ns=[r["host_wall_ns"] for r in gathered],
                              per_rank_host_perf_counter_ns=[r["host_perf_counter_ns"] for r in gathered])
                log.write(json.dumps(record) + "\n")
                log.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--list-cases", action="store_true", help="Validate and print the case without CUDA")
    args = parser.parse_args(argv)
    if args.list_cases:
        set_log_level("error")  # Frontier logs INFO and WARNING to stdout, which carries the plan.
    config = json.loads(args.config.read_text())
    parallel, scenario, call, settings, plan = plan_case(config)
    if args.list_cases:
        print(json.dumps(plan, indent=2))
        return
    execute(config, parallel, scenario, call, settings, plan)


if __name__ == "__main__":
    main()

"""CUDA-only execution of the optional decode sequence (D31.13 design §3).

Imports of torch/vLLM stay in CollectiveRunner; pure planning and admission can
run in the release CPU environment. Event support and absolute Kineto clocks
are mandatory and never fall back to process-relative timestamps.

Validation verdicts never stop the job: every rank reaches each gather, and
failed checks are recorded in sequence_checks.json for the CPU admission.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import statistics

from frontier.profiling.collectives.step5_decode_sequence import (
    COMBINE_OP, DISPATCH_OP, EVENT_NAMES, EXPORTED_CALLS, MEASURED_REPLAYS,
    PASSES, PREFLIGHT_DELAYS_US, PREFLIGHT_SLEEP_US, PROFILE_REPLAYS, TP_OP,
    WARMUP_REPLAYS, replay_statistics, sequence_summary, validate_preflight,
)
from frontier.profiling.collectives.vllm_collective_benchmark import (
    collective_runtime_policy, pass_order, write_csv,
)
from frontier.profiling.collectives.vllm_forward_collectives import call_bytes
from frontier.provenance import atomic_write_text

# Design §3.6 numerical tolerance: exact gathers and BF16 relative 1e-2 sums.
SUM_RELATIVE_TOLERANCE = 1e-2


def absolute_kernels(profile, torch) -> list:
    """Compact native export kernels, using absolute Kineto nanoseconds only."""
    events = profile.profiler.kineto_results.events()
    result = []
    for event in events:
        if event.device_type() != torch.autograd.DeviceType.CUDA:
            continue
        # Memcpy/memset activity has a CUDA device_type as well. Keep its
        # category distinct so native classification cannot mistake a copy.
        name = event.name()
        category = "gpu_memcpy" if "memcpy" in name.lower() else "gpu_memset" if "memset" in name.lower() else "kernel"
        start, end = event.start_ns(), event.end_ns()
        if not isinstance(start, int) or not isinstance(end, int) or start <= 0 or end < start:
            raise ValueError("Invalid absolute Kineto start_ns/end_ns")
        result.append([start / 1000., (end - start) / 1000., name, category])
    if not result:
        raise ValueError("Profiler did not export absolute CUDA kernel timestamps")
    return sorted(result, key=lambda k: k[0])


class SequenceRunner:
    def __init__(self, runner, cases, output: Path):
        self.runner, self.torch = runner, runner.torch
        self.cases, self.output = cases, output
        self.staged_output = Path(output)
        self.prepared = {}
        self.preflight_complete = False
        self.checks = {"preflight": None, "numerical": {}, "runtime": {}, "errors": []}
        self.measurements, self.profiled = None, None
        self.summary, self.totals = [], []
        self.profiles = defaultdict(list)
        self.call_records = {}

    def preflight(self):
        torch, runner = self.torch, self.runner
        # Constructor TypeError is fatal; an alternate event implementation
        # would change the design's measurement domain.
        e0, e1 = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        graph = torch.cuda.CUDAGraph()
        with runner.ps.graph_capture(runner.device) as context:
            with torch.cuda.graph(graph, stream=context.stream):
                e0.record()
                torch.cuda._sleep(round(PREFLIGHT_SLEEP_US * runner.sleep_cycles_per_us))
                e1.record()
        torch.cuda.synchronize()
        readings = []
        for delay in PREFLIGHT_DELAYS_US:
            def run():
                torch.cuda._sleep(round(delay * runner.sleep_cycles_per_us))
                graph.replay()
            offsets = {}
            def read(begin, end):
                offsets.update(e0_us=begin.elapsed_time(e0) * 1000.,
                               e1_us=begin.elapsed_time(e1) * 1000.)
            total, _, _ = runner.gpu_repeat(run, runner.groups["ep"], 0,
                                           calls_per_repeat=1, read_events=read)
            readings.append(dict(delay_us=delay, outer_us=total, **offsets))
        try:
            local = validate_preflight(readings)
        except ValueError as error:
            local = {"passed": False, "external_events": True, "readings": readings, "error": str(error)}
        gathered = runner.gather(local)
        if runner.rank == 0:
            self.checks["preflight"] = {"passed": all(r["passed"] for r in gathered),
                                         "per_rank": gathered}
        self.preflight_complete = True
        return local

    def _prepare(self, case):
        if case.key in self.prepared:
            return self.prepared[case.key]
        runner, torch = self.runner, self.torch
        calls = {p.call.name: p.call for p in case.positions}
        issues = {}
        for name, call in calls.items():
            # The control ran first on the same allocation. Keep the original
            # issue buffers, and recapture the diagnostic forward around them.
            prepared = runner._prepared_calls.get((case.scenario.name, name))
            issues[name] = prepared[0] if prepared else runner._issue(call)
            if prepared is None:
                for _ in range(WARMUP_REPLAYS):
                    issues[name]()
        torch.cuda.synchronize()
        graphs, events, outputs = {}, [], {}
        for _ in case.layer_dispatch:
            events.append({name: torch.cuda.Event(enable_timing=True, external=True)
                           for name in EVENT_NAMES})
        combine_layer = None
        for variant in ("timed", "plain", "spin_only"):
            graph = torch.cuda.CUDAGraph()
            variant_outputs = {}
            with runner.ps.graph_capture(runner.device) as context:
                with torch.cuda.graph(graph, stream=context.stream):
                    for position in case.positions:
                        layer = position.layer
                        if variant == "timed" and position.op == DISPATCH_OP:
                            events[layer]["ref"].record()
                        gap = case.gap_us(position)
                        if gap:
                            torch.cuda._sleep(round(gap * runner.sleep_cycles_per_us))
                        if variant == "timed" and position.op in (DISPATCH_OP, COMBINE_OP):
                            events[layer]["a0" if position.op == DISPATCH_OP else "r0"].record()
                        if variant != "spin_only":
                            variant_outputs[position.call.name] = issues[position.call.name]()
                        if variant == "timed" and position.op in (DISPATCH_OP, COMBINE_OP):
                            events[layer]["a1" if position.op == DISPATCH_OP else "r1"].record()
                        if position.op == COMBINE_OP:
                            combine_layer = layer
                        elif position.op == TP_OP and combine_layer is not None:
                            if variant == "timed":
                                events[combine_layer]["t1"].record()
                            combine_layer = None
            torch.cuda.synchronize()
            graphs[variant], outputs[variant] = graph, variant_outputs
        self.prepared[case.key] = dict(graphs=graphs, events=events, issues=issues,
                                       outputs=outputs, calls=calls)
        return self.prepared[case.key]

    def _time_variant(self, case, prepared, variant, pass_index):
        runner = self.runner
        graph = prepared["graphs"][variant]
        for _ in range(WARMUP_REPLAYS):
            graph.replay()
        self.torch.cuda.synchronize()
        # Same queued timing as gpu_repeat, with one full forward per repeat.
        launch = [runner.gpu_repeat(graph.replay, runner.groups["ep"], 0,
                                   calls_per_repeat=1) for _ in range(WARMUP_REPLAYS)]
        cycles = runner.queue_sleep_cycles([r[2] for r in launch], runner.groups["ep"])
        result = []
        for replay in range(MEASURED_REPLAYS):
            layers = []
            def read(begin, end):
                if variant == "timed":
                    layers.extend({name: begin.elapsed_time(event) * 1000.
                                   for name, event in layer.items()} for layer in prepared["events"])
            outer, held, enqueue = runner.gpu_repeat(graph.replay, runner.groups["ep"], cycles,
                calls_per_repeat=1, read_events=read)
            local = dict(rank=runner.instance_rank, outer_us=outer, layers=layers,
                         queue_held=held, enqueue_us=enqueue,
                         queue_sleep_us=cycles / runner.sleep_cycles_per_us)
            ranks = runner.gather(local)
            if runner.rank == 0:
                record = dict(case=case.key, scenario=case.scenario.name,
                              spin_scale=case.spin_scale, expert_gap_scale=case.expert_gap_scale,
                              variant=variant, **{"pass": pass_index}, replay=replay, ranks=ranks)
                if variant == "timed":
                    try:
                        record["statistics"] = replay_statistics(ranks, case.layer_dispatch,
                            tp_size=runner.parallel.tensor_parallel_size,
                            dp_size=runner.parallel.data_parallel_size)
                    except ValueError as error:
                        record["statistics_error"] = str(error)
                        self._record_error("timed_statistics", case, pass_index, replay, error)
                    else:
                        diagnostics = record["statistics"]["diagnostics"]
                        for op, metric in ((DISPATCH_OP, "dispatch_sleep_us"), (COMBINE_OP, "expert_sleep_us")):
                            programmed = statistics.fmean(case.gap_us(p) for p in case.positions if p.op == op)
                            diagnostics["programmed_" + metric] = programmed
                            diagnostics[metric + "_minus_programmed"] = diagnostics[metric] - programmed
                self.measurements.write(json.dumps(record) + "\n")
                self.measurements.flush()
                result.append(record)
        return result

    def _profile(self, case, prepared, pass_index):
        runner, torch = self.runner, self.torch
        records = []
        for replay in range(PROFILE_REPLAYS):
            # Profile only the event-free graph, never the start alignment,
            # queued sleep, or timing events. Every rank brackets the same one
            # replay and synchronizes its completion before leaving Kineto.
            torch.distributed.barrier(group=runner.instance_cpu)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profile:
                prepared["graphs"]["plain"].replay()
                torch.cuda.synchronize()
            dp, tp = divmod(runner.instance_rank, runner.parallel.tensor_parallel_size)
            try:
                kernels = absolute_kernels(profile, torch)
                local = dict(dp=dp, tp=tp, steps=[dict(ts=kernels[0][0], context=False,
                    decode=case.scenario.logit_rows_per_dp_rank[dp], kernels=kernels)])
            except ValueError as error:
                local = dict(dp=dp, tp=tp, steps=[], error=str(error))
            exports = runner.gather(local)
            if runner.rank == 0:
                # CPU analyzer adds selections and per-call values using the
                # same path it uses for native exports, rather than CUDA code.
                from frontier.profiling.collectives.step5_decode_sequence_profile import profiled_replay_statistics
                record = dict(case=case.key, scenario=case.scenario.name,
                              **{"pass": pass_index}, replay=replay,
                              timestamp_domain="absolute_kineto_ns_to_us", exports=exports)
                try:
                    export_errors = [f"dp{r['dp']} tp{r['tp']}: {r['error']}" for r in exports if "error" in r]
                    if export_errors:
                        raise ValueError("; ".join(export_errors))
                    record["statistics"] = profiled_replay_statistics(exports, case.layer_dispatch)
                except ValueError as error:
                    record["statistics_error"] = str(error)
                    self._record_error("profiled_statistics", case, pass_index, replay, error)
                self.profiled.write(json.dumps(record) + "\n")
                self.profiled.flush()
                records.append(record)
        return records

    def _numerical(self, case, prepared):
        runner, torch = self.runner, self.torch
        expected = {}
        for name, issue in prepared["issues"].items():
            call = prepared["calls"][name]
            group = runner.groups[call.group]
            local_index = group.ranks.index(runner.rank)
            # Small integers are exactly representable in FP8 and BF16, and
            # differ by rank within the participating group.
            value = local_index + 1
            for tensor in issue.inputs:
                fill = torch.full(tensor.shape, value, dtype=torch.bfloat16, device=runner.device)
                tensor.copy_(fill.to(dtype=tensor.dtype))
            tensors = issue.inputs
            if call.op in ("all_gather", "all_gatherv"):
                axis = call.dim % tensors[0].ndim
                expected[name] = [torch.cat([
                    torch.full(t.shape, index + 1, dtype=torch.bfloat16, device=runner.device).to(dtype=t.dtype)
                    for index in range(len(group.ranks))], dim=axis) for t in tensors]
            else:
                target = prepared["outputs"]["plain"][name]
                total = sum(range(1, len(group.ranks) + 1))
                expected[name] = [torch.full(target.shape, total, dtype=target.dtype, device=runner.device)]
        prepared["graphs"]["plain"].replay()
        torch.cuda.synchronize()
        calls = {}
        for name, targets in expected.items():
            output = prepared["outputs"]["plain"][name]
            outputs = list(output) if isinstance(output, (list, tuple)) else [output]
            exact = prepared["calls"][name].op in ("all_gather", "all_gatherv")
            calls[name] = (len(outputs) == len(targets) and all(
                bool(torch.isfinite(actual.float()).all().item()) and
                (torch.equal(actual.float(), target.float()) if exact else
                 torch.allclose(actual.float(), target.float(), rtol=SUM_RELATIVE_TOLERANCE, atol=0.))
                for actual, target in zip(outputs, targets)))
        local = dict(passed=all(calls.values()), calls=calls)
        gathered = runner.gather(local)
        if runner.rank == 0:
            self.checks["numerical"][case.key] = dict(passed=all(r["passed"] for r in gathered),
                                                       per_rank=gathered)

    def _record_error(self, stage, case, pass_index, replay, error):
        self.checks["errors"].append(dict(stage=stage, case=case.key, **{"pass": pass_index},
                                          replay=replay, error=str(error)))

    def run(self):
        runner = self.runner
        if not self.preflight_complete:
            self.preflight()
        runtimes = runner.gather(collective_runtime_policy(runner.communicators()))
        if runner.rank == 0:
            self.checks["runtime"] = {"communicator_selection": runtimes}
            self.measurements = (self.output / "sequence_measurements.jsonl").open("w")
            self.profiled = (self.output / "sequence_profiled.jsonl").open("w")
        try:
            for pass_index in range(PASSES):
                for case in pass_order(self.cases, runner.settings["shuffle_seed"], pass_index):
                    prepared = self._prepare(case)
                    records = {variant: self._time_variant(case, prepared, variant, pass_index)
                               for variant in ("timed", "plain", "spin_only")}
                    # Design §3.5 specifies five profiled replays per baseline
                    # case. Run after its last timed pass, so there are exactly
                    # five, and no profiler starts before any timed pass.
                    if runner.rank == 0:
                        medians = {v: statistics.median(max(r["outer_us"] for r in row["ranks"])
                                                       for row in values)
                                   for v, values in records.items()}
                        timed = [row["statistics"] for row in records["timed"] if "statistics" in row]
                        dp_total = statistics.median(sum(
                            prepared["calls"][name].calls_per_forward * stats["calls"][name]
                            for name in EXPORTED_CALLS) for stats in timed) if timed else ""
                        self.totals.append(dict(case=case.key, scenario=case.scenario.name,
                            spin_scale=case.spin_scale, expert_gap_scale=case.expert_gap_scale,
                            **{"pass": pass_index}, timed_us=medians["timed"], plain_us=medians["plain"],
                            spin_only_us=medians["spin_only"], event_perturbation=medians["timed"] / medians["plain"] - 1,
                            event_free_collective_us=medians["plain"] - medians["spin_only"],
                            event_attributed_dp_us=dp_total))
                    for name in EXPORTED_CALLS:
                        call = prepared["calls"][name]
                        gathered = runner.gather({"bytes": call_bytes(call, runner.parallel, runner.instance_rank)})
                        if runner.rank == 0:
                            receipt = runner.call_record(case.scenario, call, gathered)
                            self.call_records[case.key, name] = receipt
                            try:
                                self.summary.append(sequence_summary(receipt,
                                    [stats["calls"][name] for stats in timed], case, pass_index, []))
                            except ValueError as error:
                                self._record_error("sequence_summary " + name, case, pass_index, None, error)
            # Profile only after every unprofiled timing has completed (§3.5).
            for case in self.cases:
                if case.baseline:
                    self.profiles[case.key] = self._profile(case, self._prepare(case), PASSES - 1)
                self._numerical(case, self._prepare(case))
            if runner.rank == 0:
                for total in self.totals:
                    profiles = [p for p in self.profiles.get(total["case"], []) if "statistics" in p]
                    total["profiled_plain_us"] = statistics.median(max(
                        max(k[0] + k[1] for k in rank["steps"][0]["kernels"]) -
                        min(k[0] for k in rank["steps"][0]["kernels"])
                        for rank in p["exports"]) for p in profiles) if profiles else ""
                for row in self.summary:
                    profiles = [p for p in self.profiles.get(row["case"], []) if "statistics" in p]
                    if profiles:
                        from frontier.profiling.collectives.step5_decode_sequence import KERNEL_COUNTS
                        names = sorted({k[2] for p in profiles for r in p["exports"]
                                        for k in r["steps"][0]["kernels"]
                                        if any(marker in k[2] for marker in KERNEL_COUNTS)})
                        marker = "ReduceScatter" if row["call"] == EXPORTED_CALLS[2] else "AllGather"
                        row["kernels"] = ";".join(name for name in names if marker in name)
                        row["communicator"] = "nccl"
                staged_dir = Path(self.staged_output)
                staged_dir.mkdir(parents=True, exist_ok=True)
                write_csv(staged_dir / "sequence_summary.csv", self.summary)
                write_csv(staged_dir / "sequence_totals.csv", self.totals)
        finally:
            if runner.rank == 0 and not getattr(self, "_quarantined", False):
                if self.measurements:
                    self.measurements.close()
                if self.profiled:
                    self.profiled.close()
                atomic_write_text(
                    Path(self.staged_output) / "sequence_checks.json",
                    json.dumps(self.checks, indent=2) + "\n",
                )

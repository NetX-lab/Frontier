"""Decode a single bounded rank-zero NCCL 2.30.7 host submission sequence."""

from collections import Counter
from pathlib import Path
import re

from frontier.profiling.collectives.vllm_forward_collectives import DTYPE_BYTES


TENSORS = {
    "moe_dispatch_hidden_all_gatherv": ("hidden_states",),
    "moe_dispatch_all_gatherv": ("hidden_states", "topk_weights", "topk_ids"),
    "moe_dispatch_packed_all_gatherv": ("packed",),
    "moe_combine_reduce_scatterv": ("hidden_states",),
}
# NCCL src/enqueue.cc logs task->count * ncclTypeSize(task->datatype).
TUPLE = re.compile(r"NCCL INFO (\w+): (\d+) Bytes -> Algo (\S+) proto (\S+) "
                   r"channel\{Lo\.\.Hi\}=\{(\d+)\.\.(\d+)\}$")


def task_layout(call):
    """Operation, byte count and tensor of each expected *ordinary* task."""
    rows = call.shard_rows
    widths = [cols * DTYPE_BYTES[dtype] for cols, dtype in zip(call.columns, call.dtypes)]
    if len(set(rows)) != 1:
        if call.op == "all_gatherv":
            return "Broadcast", []  # Dedicated multi-root scheduler has no ordinary INFO tuple.
        return "Reduce", [(n * widths[0], "hidden_states") for n in rows]
    op = "AllGather" if call.op == "all_gatherv" else "ReduceScatter"
    return op, [(rows[0] * w, name) for w, name in zip(widths, TENSORS[call.name])]


def host_invocations(call, config, sweep):
    """Graph replays enqueue no new NCCL tasks; queued repeats still align the ranks."""
    count = config["calls_per_repeat"]
    if sweep == "kernels":
        if not call.captured:
            yield from ["eager_profile"] * count
        return
    yield from ["warmup"] * config["warmup_calls"]
    if call.captured:
        yield from ["capture"] * count
    else:
        yield from ["eager_launch"] * (config["repeats"] * count)
    for _ in range(config["repeats"]):
        yield "align"
        if not call.captured:
            yield from ["eager_queued"] * count


def decode_span(directory, span, call, config, sweep):
    """Only publish attributions if the entire case (or profile sweep case) reconciles."""
    name, begin, end = span['file'], span['begin'], span['end']
    result = {"rank": 0, "span": span}

    def ambiguous(reason):
        return {**result, "status": "unobserved", "reason": reason, "invocations": []}

    if begin is None or end is None:
        return ambiguous("Rank-zero NCCL file absent at the case boundary")
    if Path(name).name != name or not 0 <= begin <= end:
        raise ValueError(f"Invalid rank-zero tuning span: {span}")
    with (directory / name).open('rb') as log:
        if begin:
            log.seek(begin - 1)
            if log.read(1) != b'\n':
                return ambiguous("Tuning span does not begin on a log line")
        data = log.read(end - begin)
    if len(data) != end - begin or (data and not data.endswith(b'\n')):
        return ambiguous("Incomplete tuning log span")
    tasks = []
    for line in data.decode().splitlines():
        if " Bytes ->" not in line and "channel{Lo..Hi}=" not in line:
            continue
        match = TUPLE.search(line)
        if not match:
            return ambiguous(f"Unrecognized tuning tuple: {line}")
        op, nbytes, algo, proto, lo, hi = match.groups()
        tasks.append(dict(operation=op, bytes=int(nbytes), algorithm=algo, protocol=proto,
                          channel_range=[int(lo), int(hi)]))

    operation, layout = task_layout(call)
    labels = dict(layout)
    if any(labels[nbytes] != label for nbytes, label in layout):
        return ambiguous("Distinct tensors have the same task bytes")
    invocations, offset = [], 0
    for phase in host_invocations(call, config, sweep):
        op, expected = ("AllReduce", [(4, "alignment")]) if phase == "align" else (operation, layout)
        group = tasks[offset:offset + len(expected)]
        if Counter((t['operation'], t['bytes']) for t in group) != Counter((op, n) for n, _ in expected):
            return ambiguous(f"{phase} operation/byte multiset mismatch at task {offset}")
        offset += len(expected)
        if phase != "align":
            invocations.append({"phase": phase, "operation": op,
                                "channel_evidence": "observed" if group else "unobserved",
                                "tasks": [dict(t, tensor=labels[t['bytes']]) for t in group]})
    if offset != len(tasks):
        return ambiguous(f"{len(tasks) - offset} extra tuning tasks")
    return {**result, "status": "matched", "invocations": invocations}

"""Decode a single bounded rank-zero NCCL 2.30.7 host submission sequence."""

from collections import Counter
from pathlib import Path
import re

from frontier.profiling.collectives.vllm_collective_benchmark import TUNING_WARMUP_END_BYTES
from frontier.profiling.collectives.vllm_forward_collectives import DTYPE_BYTES


TENSORS = {
    "moe_dispatch_hidden_all_gatherv": ("hidden_states",),
    "moe_dispatch_all_gatherv": ("hidden_states", "topk_weights", "topk_ids"),
    "moe_dispatch_packed_all_gatherv": ("packed",),
    "moe_combine_reduce_scatterv": ("hidden_states",),
}
# NCCL src/enqueue.cc logs task->count * ncclTypeSize(task->datatype). The host prefix holds no
# earlier NCCL record, so a line joining two records cannot hide a task.
TUPLE = re.compile(r"(?:(?!NCCL ).)*NCCL INFO (\w+): (\d+) Bytes -> Algo (\S+) proto (\S+) "
                   r"channel\{Lo\.\.Hi\}=\{(\d+)\.\.(\d+)\}")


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


def post_warmup_invocations(call, config):
    """Graph replays enqueue no new NCCL tasks; queued repeats still align the ranks."""
    count = config["calls_per_repeat"]
    if call.captured:
        yield from ["capture"] * count
    else:
        yield from ["eager_launch"] * (config["repeats"] * count)
    for _ in range(config["repeats"]):
        yield "align"
        if not call.captured:
            yield from ["eager_queued"] * count


def decode_span(directory, span, call, config, sweep, markers):
    """Only publish attributions if the entire case (or profile sweep case) reconciles."""
    name, begin, end = span['file'], span['begin'], span['end']
    result = {"rank": 0, "span": span}

    def ambiguous(reason):
        return {**result, "status": "unobserved", "reason": reason, "invocations": []}

    if not name or name == '..' or Path(name).name != name:
        raise ValueError(f"Invalid rank-zero tuning filename: {name!r}")
    if begin is None or end is None:
        return ambiguous("Rank-zero NCCL file absent at the case boundary")
    if not 0 <= begin <= end:
        raise ValueError(f"Invalid rank-zero tuning span: {span}")
    try:
        log = (directory / name).open('rb')
    except FileNotFoundError:
        return ambiguous("Recorded rank-zero NCCL file missing from the downloaded attempt")
    with log:
        log.seek(max(0, begin - 1))
        starts_on_line = begin == 0 or log.read(1) == b'\n'
        data = log.read(end - begin)
    if len(data) != end - begin or (data and not data.endswith(b'\n')):
        return ambiguous("Incomplete tuning log span")
    tasks = []
    # Only a marker on a subsequent complete line can establish this case's start, so the
    # initial fragment is dropped before decoding.
    skipped = 0 if starts_on_line else data.find(b'\n') + 1
    try:
        text = data[skipped:].decode()
    except UnicodeDecodeError as error:
        return ambiguous(f"Invalid UTF-8 in tuning log at byte {begin + skipped + error.start}")
    for line in text.split('\n'):
        if " Bytes ->" not in line and "channel{Lo..Hi}=" not in line:
            continue
        match = TUPLE.fullmatch(line)
        if not match:
            return ambiguous(f"Unrecognized tuning tuple: {line}")
        op, nbytes, algo, proto, lo, hi = match.groups()
        if int(lo) > int(hi):
            return ambiguous(f"Inverted channel range: {line}")
        tasks.append(dict(operation=op, bytes=int(nbytes), algorithm=algo, protocol=proto,
                          channel_range=[int(lo), int(hi)]))

    start, end = markers
    if not tasks or (tasks[0]['operation'], tasks[0]['bytes']) != ('AllReduce', start):
        return ambiguous(f"Missing case start AllReduce ({start} bytes) on a complete log line")
    if (tasks[-1]['operation'], tasks[-1]['bytes']) != ('AllReduce', end):
        return ambiguous(f"Missing case end AllReduce ({end} bytes)")
    tasks = tasks[1:-1]
    operation, layout = task_layout(call)
    labels = dict(layout)
    if any(labels[nbytes] != label for nbytes, label in layout):
        return ambiguous("Distinct tensors have the same task bytes")
    if sweep == "measurement":
        markers = [i for i, t in enumerate(tasks)
                   if (t['operation'], t['bytes']) == ("AllReduce", TUNING_WARMUP_END_BYTES)]
        if len(markers) != 1:
            return ambiguous(f"Expected one warm-up boundary AllReduce, found {len(markers)}")
        [boundary] = markers
        sections = [(["warmup"] * config["warmup_calls"], tasks[:boundary]),
                    (post_warmup_invocations(call, config), tasks[boundary + 1:])]
    else:
        profiles = [] if call.captured else ["eager_profile"] * config["calls_per_repeat"]
        sections = [(profiles, tasks)]

    invocations = []
    for phases, section in sections:
        offset = 0
        for phase in phases:
            op, expected = ("AllReduce", [(4, "alignment")]) if phase == "align" else (operation, layout)
            group = section[offset:offset + len(expected)]
            if Counter((t['operation'], t['bytes']) for t in group) != Counter((op, n) for n, _ in expected):
                return ambiguous(f"{phase} operation/byte multiset mismatch at section task {offset}")
            offset += len(expected)
            if phase != "align":
                invocations.append({"phase": phase, "operation": op,
                                    "channel_evidence": "observed" if group else "unobserved",
                                    "tasks": [dict(t, tensor=labels[t['bytes']]) for t in group]})
        if offset != len(section):
            return ambiguous(f"{len(section) - offset} extra tuning tasks in section")
    return {**result, "status": "matched", "invocations": invocations}

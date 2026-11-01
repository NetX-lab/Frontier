"""Associate annotated CUDA_EVENT timer scopes with same-pass device activity; observation only."""
import json
import math
import statistics
from collections import defaultdict

ANNOTATION_PREFIX = "d31attr|"
STREAM_MARKER = "stream_marker"
DEVICE_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
LAUNCH_CATEGORIES = ("cuda_runtime", "cuda_driver")
DEVICE_WORK_CALLS = ("Launch", "Memcpy", "Memset")
# Kineto exports microsecond timestamps at nanosecond resolution; smaller overlaps are not observable.
TIMESTAMP_RESOLUTION_US = 0.001


def annotation_name(operator, ordinal):
    return f"{ANNOTATION_PREFIX}{operator}|{ordinal}"


def parse_annotation(name):
    if not isinstance(name, str) or not name.startswith(ANNOTATION_PREFIX):
        return None
    operator, ordinal = name[len(ANNOTATION_PREFIX):].rsplit("|", 1)
    return operator, int(ordinal)


def _summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    mean = statistics.fmean(values)
    std = statistics.pstdev(values)
    return dict(count=len(values), min=min(values), median=statistics.median(values),
                mean=mean, max=max(values), std=std, cv=std / mean if mean else None)


def _correlation(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3 or len({x for x, _ in pairs}) < 2 or len({y for _, y in pairs}) < 2:
        return None
    return statistics.correlation([x for x, _ in pairs], [y for _, y in pairs])


def _identity(event):
    args = event.get("args") or {}
    return args.get("device"), args.get("stream")


class _Trace:
    def __init__(self, events, find_children):
        self.events, self.find_children = events, find_children
        self.launches, self.devices = defaultdict(list), defaultdict(list)
        self.threads, self.streams = defaultdict(list), defaultdict(list)
        for event in events:
            correlation = (event.get("args") or {}).get("correlation")
            if event.get("cat") in LAUNCH_CATEGORIES:
                self.threads[(event.get("pid"), event.get("tid"))].append(event)
                if correlation is not None:
                    self.launches[correlation].append(event)
            elif event.get("cat") in DEVICE_CATEGORIES:
                self.streams[_identity(event)].append(event)
                if correlation is not None:
                    self.devices[correlation].append(event)

    def enqueued_before(self, activity, ts):
        """True when the activity's only launch call ended before ts, so stream order puts it before the start event."""
        launches = self.launches.get((activity.get("args") or {}).get("correlation"), [])
        return len(launches) == 1 and launches[0]["ts"] + launches[0]["dur"] <= ts

    def enqueued_after(self, activity, ts):
        """True when the activity's only launch call started after ts, so stream order puts it after the end event."""
        launches = self.launches.get((activity.get("args") or {}).get("correlation"), [])
        return len(launches) == 1 and launches[0]["ts"] >= ts

    def scope(self, scope):
        """Return same-thread launch calls inside one annotation, their device activity and failure reasons."""
        reasons, calls, activity = [], [], []
        thread = (scope.get("pid"), scope.get("tid"))
        contained = [c for c in self.find_children(self.events, scope) or [] if c.get("cat") in LAUNCH_CATEGORIES]
        own = sorted((c for c in contained if (c.get("pid"), c.get("tid")) == thread), key=lambda c: c["ts"])
        own_ids, end = {id(c) for c in own}, scope["ts"] + scope["dur"]
        crossing = [c for c in self.threads[thread]
                    if c["ts"] < end and c["ts"] + c["dur"] > scope["ts"] and id(c) not in own_ids]
        if crossing:
            reasons.append(f"{len(crossing)} same-thread runtime calls cross the annotation boundary")
        for child in own:
            correlation = (child.get("args") or {}).get("correlation")
            device_work = any(word in child["name"] for word in DEVICE_WORK_CALLS)
            calls.append([child["name"], child["ts"] - scope["ts"], child["dur"], correlation, device_work])
            if correlation is None:
                if device_work:
                    reasons.append(f"{child['name']} has no correlation")
                continue
            if len(self.launches[correlation]) != 1:
                reasons.append(f"correlation {correlation}: {len(self.launches[correlation])} launch aliases")
            found = self.devices.get(correlation, [])
            if len(found) > 1:
                reasons.append(f"correlation {correlation}: {len(found)} device activities")
            elif not found and device_work:
                reasons.append(f"correlation {correlation}: no device activity for {child['name']}")
            activity.extend(found)
        activity.sort(key=lambda e: e["ts"])
        return calls, activity, reasons, len(contained) - len(own)


def _binding(trace, marker_scopes, marker_stream):
    """Bind the torch stream that recorded the events to one trace (device, stream) through the primed marker."""
    reasons, notes, pairs, kernels = [], [], set(), []
    if len(marker_scopes) != 1:
        reasons.append(f"{len(marker_scopes)} stream-marker annotations")
    if not marker_stream or None in marker_stream:
        reasons.append("stream marker has no captured torch stream")
    if len(marker_scopes) == 1:
        _, activity, notes, _ = trace.scope(marker_scopes[0])
        pairs = {_identity(e) for e in activity}
        kernels = [e for e in activity if e["cat"] == "kernel"]
        if not kernels:
            reasons.append("stream marker has no kernel")
        if len(pairs) != 1 or any(None in pair for pair in pairs):
            reasons.append(f"stream marker device/stream pairs {sorted(pairs, key=str)}")
        elif marker_stream and next(iter(pairs))[0] != marker_stream[0]:
            reasons.append(f"trace device {next(iter(pairs))[0]} differs from torch device {marker_stream[0]}")
    bound = next(iter(pairs)) if not reasons else None
    return dict(bound=bound, reasons=reasons, marker_notes=notes, marker_kernels=len(kernels),
                marker_stream=marker_stream)


def associate(events, samples_ms, native_kernel_counts, find_children, sample_streams, marker_stream,
              parse=parse_annotation):
    """Bind every event sample of every operator to one annotation and its correlated device work."""
    trace = _Trace(events, find_children)
    annotations = defaultdict(lambda: defaultdict(list))
    for event in sorted((e for e in events if e.get("cat") == "user_annotation"), key=lambda e: e["ts"]):
        parsed = parse(event.get("name"))
        if parsed is not None:
            annotations[parsed[0]][parsed[1]].append(event)
    binding = _binding(trace, annotations.pop(STREAM_MARKER, {}).get(0, []), marker_stream)
    bound = binding["bound"]
    owner = defaultdict(set)
    records = {}
    for operator in sorted(set(samples_ms) | set(annotations)):
        samples = samples_ms.get(operator, [])
        reasons, rows = [], []
        ordinals = sorted(annotations[operator])
        if ordinals != list(range(len(samples))):
            reasons.append(f"annotation ordinals {ordinals[:3]}..{ordinals[-3:]} do not match {len(samples)} samples")
        for ordinal, event_ms in enumerate(samples):
            matched = annotations[operator].get(ordinal, [])
            if len(matched) != 1:
                rows.append(dict(ordinal=ordinal, event_us=event_ms * 1e3, reasons=[f"{len(matched)} annotations"]))
                continue
            scope = matched[0]
            calls, activity, row_reasons, foreign_thread = trace.scope(scope)
            owned = {id(e) for e in activity}
            for correlation in {c[3] for c in calls if c[3] is not None}:
                owner[correlation].add((operator, ordinal))
            kernels = [e for e in activity if e["cat"] == "kernel"]
            identities = {_identity(e) for e in activity}
            captures = sample_streams.get(operator) or []
            captured = captures[ordinal] if ordinal < len(captures) else None
            if not kernels:
                row_reasons.append("no kernel")
            if any(None in pair for pair in identities):
                row_reasons.append("device activity without device/stream identity")
            if bound is not None and identities - {bound}:
                row_reasons.append(f"device activity off the bound timing stream: {sorted(identities - {bound}, key=str)}")
            if captured != dict(enter=marker_stream, exit=marker_stream):
                row_reasons.append(f"event stream {captured} differs from marker stream {marker_stream}")
            if operator in native_kernel_counts and len(kernels) != native_kernel_counts[operator]:
                row_reasons.append(f"kernel count {len(kernels)} != native paired {native_kernel_counts[operator]}")
            overlap, span_end = False, None
            for event in activity:
                if span_end is not None and span_end - event["ts"] > TIMESTAMP_RESOLUTION_US:
                    overlap = True
                span_end = event["ts"] + event["dur"] if span_end is None else max(span_end, event["ts"] + event["dur"])
            if overlap:
                row_reasons.append("overlapping device activity")
            span = None if not activity else span_end - activity[0]["ts"]
            if activity and bound is not None:
                # The end event precedes, in stream order, the first activity launched after the annotation ends.
                end = scope["ts"] + scope["dur"]
                window_end = min((e["ts"] for e in trace.streams[bound] if trace.enqueued_after(e, end)), default=math.inf)
                foreign = [e for e in trace.streams[bound] if id(e) not in owned and e["ts"] < window_end
                           and e["ts"] + e["dur"] > scope["ts"] and not trace.enqueued_before(e, scope["ts"])]
                if foreign:
                    row_reasons.append(f"{len(foreign)} unowned device activities in the timed window")
            activity_sum = sum(e["dur"] for e in activity)
            kernel_sum = sum(e["dur"] for e in kernels)
            event_us = event_ms * 1e3
            work = [c for c in calls if c[4]]
            rows.append(dict(
                ordinal=ordinal, reasons=row_reasons, event_us=event_us,
                kernel_count=len(kernels), other_device_activities=len(activity) - len(kernels),
                kernel_sum_us=kernel_sum, device_activity_sum_us=activity_sum, span_us=span,
                internal_gap_us=None if span is None else span - activity_sum,
                boundary_residual_us=None if span is None else event_us - span,
                event_minus_kernel_us=event_us - kernel_sum, overlapping_activity=overlap,
                device_stream=sorted(identities, key=str), stream_capture=captured,
                cpu_scope_us=scope["dur"], foreign_thread_launches=foreign_thread,
                cpu_launch_end_to_start_gaps_us=[b[1] - (a[1] + a[2]) for a, b in zip(work, work[1:])],
                runtime_calls=calls, activity=[[e["cat"], e["name"][:96], e["ts"], e["dur"]] for e in activity]))
        records[operator] = dict(rows=rows, reasons=reasons, native_kernel_count=native_kernel_counts.get(operator))
    for correlation, users in owner.items():
        if len(users) > 1:
            for operator, ordinal in users:
                records[operator]["rows"][ordinal]["reasons"].append(f"correlation {correlation} shared by {sorted(users)}")
    binding_reasons = [f"binding: {r}" for r in binding["reasons"]]
    for operator, record in records.items():
        rows = record["rows"]
        record["reasons"] = binding_reasons + record["reasons"] + [
            f"sample {row['ordinal']}: {r}" for row in rows for r in row["reasons"]]
        for row in rows:
            row["reasons"] = binding_reasons + row["reasons"]
            row["associated"] = not row["reasons"]
        get = lambda key: [r.get(key) for r in rows]
        record["verdict"] = "ASSOCIATED" if rows and not record["reasons"] else "UNVERIFIED"
        record["summary"] = {key: _summary(get(key)) for key in (
            "event_us", "kernel_sum_us", "device_activity_sum_us", "span_us", "internal_gap_us",
            "boundary_residual_us", "event_minus_kernel_us", "cpu_scope_us")}
        record["summary"]["corr_event_activity_sum"] = _correlation(get("event_us"), get("device_activity_sum_us"))
        record["summary"]["corr_event_span"] = _correlation(get("event_us"), get("span_us"))
        record["summary"]["corr_event_boundary_residual"] = _correlation(get("event_us"), get("boundary_residual_us"))
    return dict(binding=binding, operators=records)


def associate_trace(trace_path, samples_ms, native_kernel_counts, find_children, sample_streams, marker_stream):
    with open(trace_path, encoding="utf-8") as handle:
        events = json.load(handle)["traceEvents"]
    return associate(events, samples_ms, native_kernel_counts, find_children, sample_streams, marker_stream)

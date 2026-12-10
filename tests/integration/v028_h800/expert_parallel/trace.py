#!/usr/bin/env python3
"""Analyze vLLM 0.28.0 torch.profiler traces without filling missing evidence."""

from __future__ import annotations

import argparse
import ast
from bisect import bisect_left
import gzip
import hashlib
import heapq
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
import re
import sys
from typing import Any, Iterable
import zlib

from frontier.profiling.common.trace.device_activity import _cpu_scope
from frontier.profiling.common.trace.kernel_trace import load_trace_events


_LOG_SPEC = importlib.util.spec_from_file_location(
    "v028_engine_log", Path(__file__).resolve().parents[1] / "parse_engine_log.py"
)
assert _LOG_SPEC is not None and _LOG_SPEC.loader is not None
_ENGINE_LOG = importlib.util.module_from_spec(_LOG_SPEC)
_LOG_SPEC.loader.exec_module(_ENGINE_LOG)


def _normalized_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _argument(args: dict[str, Any], names: Iterable[str]) -> Any:
    if not isinstance(args, dict):
        return None
    lookup = {_normalized_key(key): value for key, value in args.items()}
    for name in names:
        key = _normalized_key(name)
        if key in lookup and lookup[key] is not None:
            return lookup[key]
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    return None


def _load_events(trace_path: Path) -> list[dict[str, Any]]:
    if trace_path.name.endswith(".gz"):
        with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
            document = json.load(stream)
        events = document.get("traceEvents")
        if not isinstance(events, list):
            raise ValueError(f"Trace lacks a traceEvents list: {trace_path}")
        return events
    return load_trace_events(trace_path)


def _operation(name: str, args: dict[str, Any]) -> str | None:
    explicit = _argument(args, ("collective name", "collective operation", "operation", "op", "collective"))
    text = f"{name} {explicit or ''}".lower().replace("-", "_").replace(" ", "_")
    if (
        "allreduce" in text
        or "all_reduce" in text
        or "cross_device_reduce" in text
        or "trtllm_allreduce" in text
        or "multimem_all_reduce" in text
        or "two_shot_all_reduce" in text
    ):
        return "all_reduce"
    if "reduce_scatter" in text or "reducescatter" in text:
        return "reduce_scatter"
    if "allgather" in text or "all_gather" in text:
        return "all_gather"
    if "alltoall" in text or "all_to_all" in text or "all2all" in text:
        return "all_to_all"
    return None


def _dtype_bytes(value: Any) -> int | None:
    if not isinstance(value, str):
        return None
    dtype = value.lower().replace("torch.", "").replace("at::", "")
    if any(token in dtype for token in ("bfloat16", "float16", "half", "fp16")):
        return 2
    if any(token in dtype for token in ("float64", "double", "int64")):
        return 8
    if any(token in dtype for token in ("float32", "float", "fp32", "int32")):
        return 4
    if any(token in dtype for token in ("int8", "uint8", "bool", "fp8")):
        return 1
    return None


def _shape(value: Any) -> list[int] | None:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return None
    if isinstance(value, (tuple, list)) and value and all(_as_int(item) is not None for item in value):
        return [_as_int(item) for item in value]
    return None


def _payload_bytes(args: dict[str, Any]) -> dict[str, Any]:
    explicit = _as_int(_argument(args, ("payload_bytes", "nbytes", "num_bytes", "bytes")))
    if explicit is not None:
        return {"bytes": explicit, "source": "trace byte field"}
    dims = _argument(args, ("input dims", "input shape", "input_shapes", "tensor shape"))
    dtype = _argument(args, ("input type", "input dtype", "dtype", "tensor dtype"))
    # Kineto records one shape/type per argument. Multiple tensors are ambiguous.
    if isinstance(dims, list) and len(dims) == 1 and isinstance(dims[0], list):
        dims = dims[0]
    if isinstance(dtype, list) and len(dtype) == 1:
        dtype = dtype[0]
    elements = _as_int(_argument(args, ("In msg nelems",)))
    if elements is not None and (width := _dtype_bytes(dtype)) is not None:
        return {"bytes": elements * width, "source": "trace input element count and dtype"}
    parsed_shape = _shape(dims)
    element_bytes = _dtype_bytes(dtype)
    if parsed_shape is not None and element_bytes is not None:
        elements = 1
        for dimension in parsed_shape:
            elements *= dimension
        return {"bytes": elements * element_bytes, "source": "trace input shape and dtype"}
    return {"bytes": None, "source": "unknown"}


def _process_group(args: dict[str, Any]) -> Any:
    return _argument(args, ("process_group", "process group", "group_name", "pg_name", "process_group_id", "Process Group Name"))


def _participants(args: dict[str, Any]) -> int | None:
    value = _argument(args, ("nranks", "world_size", "group_size", "participants", "num_ranks"))
    return _as_int(value)


def _provider(name: str, operation: str) -> str:
    lowered = name.lower()
    if operation == "all_reduce" and any(token in lowered for token in ("rmsnorm", "rms_norm", "allreduce_norm", "allreduce_fusion")):
        return "fused_all_reduce_rmsnorm"
    if "trtllm_allreduce" in lowered:
        return "flashinfer_trtllm"
    if any(token in lowered for token in (
        "cross_device_reduce",
        "custom_all_reduce",
        "customallreduce",
        "vllm_all_reduce",
    )):
        return "vllm_custom_all_reduce"
    if "multimem_all_reduce_kernel" in lowered or "two_shot_all_reduce_kernel" in lowered:
        return "symmetric_memory"
    if "nccl" in lowered:
        return "nccl"
    return "unknown"


def _layer_evidence(event: dict[str, Any]) -> tuple[int | None, str | None]:
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    direct = _argument(args, ("layer_name", "layer", "module", "scope"))
    stack = _argument(args, ("call stack", "stack", "python stack", "stack trace"))
    texts = [str(value) for value in (direct, stack, event.get("name")) if value is not None]
    patterns = (r"(?:^|[.\s])layers\.(\d+)(?:[.\s\[]|$)", r"layers\[(\d+)\]")
    for text in texts:
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return int(match.group(1)), str(direct) if direct is not None else text
    return None, str(direct) if direct is not None else None


def _graph_identity(args: dict[str, Any]) -> tuple[int, int] | None:
    graph_id = _as_int(_argument(args, ("graph id", "graphId")))
    node_id = _as_int(_argument(args, ("graph node id", "graphNodeId")))
    if graph_id is None or node_id is None or graph_id <= 0 or node_id < 0:
        return None
    return graph_id, node_id


def _is_graph_launch(event: dict[str, Any] | None) -> bool:
    if not isinstance(event, dict):
        return False
    category = str(event.get("cat", "")).lower()
    name = str(event.get("name", "")).lower()
    return event.get("ph", "X") == "X" and category in {"cuda_runtime", "cuda_driver"} and "graphlaunch" in name


def _graph_launch_alias(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left is right:
        return True
    left_args = left.get("args") if isinstance(left.get("args"), dict) else {}
    right_args = right.get("args") if isinstance(right.get("args"), dict) else {}
    left_correlation = left_args.get("correlation")
    right_correlation = right_args.get("correlation")
    if left_correlation is None or right_correlation is None:
        return False
    if left_correlation != right_correlation:
        return False
    try:
        left_scope = _cpu_scope(left)
        right_scope = _cpu_scope(right)
    except (KeyError, TypeError, ValueError):
        return False
    if left_scope.thread != right_scope.thread:
        return False
    return left_scope.contains(right_scope) or right_scope.contains(left_scope)


def _deduplicated_graph_launches(
    events: list[dict[str, Any]], kernels: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return logical graph launches once across runtime and driver aliases."""
    direct_launches = [event for event in events if _is_graph_launch(event)]
    linked_launches = [
        kernel.get("_launch") for kernel in kernels
        if _is_graph_launch(kernel.get("_launch"))
    ]
    unique: list[dict[str, Any]] = []
    for event in direct_launches:
        canonical = next(
            (launch for launch in linked_launches if _graph_launch_alias(event, launch)),
            event,
        )
        if not any(_graph_launch_alias(canonical, previous) for previous in unique):
            unique.append(canonical)
    return unique


_MODEL_FORWARD_FRAME = re.compile(
    r"\bgpu_model_runner\.py(?:\(\d+\))?.*:\s*_model_forward\b"
)
_MODULE_FORWARD_FRAME = re.compile(
    r"nn\.Module: Qwen3(?:Moe)?ForCausalLM_\d+"
)
_NATIVE_STEP_MARKER = re.compile(
    r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)$"
)
_TRACE_FRONTEND_PATTERN = re.compile(r"(?:^|[._-])async_llm(?:$|[._-])")
_TRACE_FILE_SUFFIX = r"\.pt\.trace\.json(?:\.gz)?$"
_TRACE_WORKER_PATTERNS = (
    re.compile(
        rf"^dp\d+_pp\d+_tp\d+_dcp\d+_ep\d+_rank(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
    re.compile(
        rf"^worker[_-]?rank[_-]?(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
    re.compile(
        rf"^worker[_-]?(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
    re.compile(
        rf"^rank[_-]?(?P<rank>\d+)(?:\.[^.]+)*{_TRACE_FILE_SUFFIX}"
    ),
)
_RAW_COMMUNICATION_CANDIDATE = re.compile(
    r"(?:nccl|sendrecv|mnnvl|lamport|cross[_-]?device[_-]?reduce|"
    r"trtllm[_-]?allreduce|multimem|one[_-]?shot|two[_-]?shot|"
    r"all[_-]?reduce|all[_-]?gather|reduce[_-]?scatter|all[_-]?to[_-]?all)",
    re.IGNORECASE,
)
_EXPECTED_PROFILE_PHASES = frozenset(("prefill", "mixed", "decode"))


def _is_model_forward_frame(event: dict[str, Any]) -> bool:
    return event.get("ph", "X") == "X" and event.get("cat") == "python_function" and bool(
        _MODEL_FORWARD_FRAME.search(str(event.get("name", "")))
    )


def _is_module_forward_frame(event: dict[str, Any]) -> bool:
    return event.get("ph", "X") == "X" and event.get("cat") == "python_function" and bool(
        _MODULE_FORWARD_FRAME.fullmatch(str(event.get("name", "")))
    )


def _native_step_record(event: dict[str, Any]) -> dict[str, Any] | None:
    if event.get("ph") != "X" or event.get("cat") != "user_annotation":
        return None
    raw_name = str(event.get("name", ""))
    normalized_name = re.sub(r"\s+", "", raw_name)
    match = _NATIVE_STEP_MARKER.fullmatch(normalized_name)
    if match is None:
        return None
    context_tokens = int(match.group(2))
    generation_tokens = int(match.group(4))
    if context_tokens > 0 and generation_tokens > 0:
        kind = "mixed"
    elif context_tokens > 0:
        kind = "prefill"
    elif generation_tokens > 0:
        kind = "decode"
    else:
        kind = "unknown"
    return {
        "name": raw_name,
        "normalized_name": normalized_name,
        "context_batch": int(match.group(1)),
        "context_tokens": context_tokens,
        "generation_batch": int(match.group(3)),
        "generation_tokens": generation_tokens,
        "kind": kind,
        "timestamp_us": event.get("ts"),
        "duration_us": event.get("dur"),
    }


def _native_step_count(events: list[dict[str, Any]]) -> int:
    return sum(_native_step_record(event) is not None for event in events)


def _trace_basename(trace_identity: str | Path | None) -> str:
    if trace_identity is None:
        return ""
    # vLLM puts the worker identity in the final trace basename. Inspecting
    # parent directories can misclassify an arbitrary path such as
    # ``rank-0_extra/trace.pt.trace.json.gz``.
    return Path(str(trace_identity).replace("\\", "/")).name.lower()


def classify_trace_path(trace_identity: str | Path | None) -> tuple[str, int | None]:
    """Return the trace role and worker rank using the worker naming contract.

    ``worker.py`` currently carries a local copy of this contract. It can
    import this function when the two paths are integrated so collection and
    offline analysis cannot drift apart.
    """
    identity = _trace_basename(trace_identity)
    if _TRACE_FRONTEND_PATTERN.search(identity):
        return "frontend", None
    for pattern in _TRACE_WORKER_PATTERNS:
        match = pattern.fullmatch(identity)
        if match is not None:
            return "worker", int(match.group("rank"))
    return "unknown", None


def _trace_role(trace_identity: str | Path | None) -> str:
    return classify_trace_path(trace_identity)[0]


def _trace_rank(trace_identity: str | Path | None) -> int | None:
    return classify_trace_path(trace_identity)[1]


def _trace_integrity(path: Path) -> tuple[bool, str | None]:
    """Require a non-empty, EOF-readable trace that does not change while read."""
    try:
        before = path.stat()
    except OSError as error:
        return False, f"trace could not be stat'ed: {type(error).__name__}: {error}"
    if before.st_size <= 0:
        return False, "trace is empty"
    try:
        payload_size = 0
        if path.name.lower().endswith(".gz"):
            with gzip.open(path, "rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    payload_size += len(chunk)
            if payload_size <= 0:
                return False, "gzip trace decompresses to an empty stream"
        else:
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    payload_size += len(chunk)
            if payload_size <= 0:
                return False, "trace is empty"
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error) as error:
        return False, f"trace is not readable through EOF: {type(error).__name__}: {error}"
    try:
        after = path.stat()
    except OSError as error:
        return False, f"trace could not be stat'ed after read: {type(error).__name__}: {error}"
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        return False, "trace changed while it was being read"
    return True, None


def _run_state_errors(run_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not run_path.is_file():
        return None, [f"run state is missing: {run_path.name}"]
    try:
        state = json.loads(run_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, [f"run state could not be read: {type(error).__name__}: {error}"]
    if not isinstance(state, dict):
        return None, ["run state must be a JSON object"]
    errors: list[str] = []
    if state.get("status") != "succeeded":
        errors.append(f"run status is {state.get('status')!r}")
    for field in ("error", "trace_archive_error", "observer_archive_error"):
        if state.get(field):
            errors.append(f"run {field}: {state[field]}")
    for field in ("errors", "cleanup_errors", "observer_errors", "observer_alignment_errors"):
        value = state.get(field)
        if isinstance(value, list):
            errors.extend(f"run {field}: {item}" for item in value)
        elif value:
            errors.append(f"run {field} must be a list: {value!r}")
    shutdown = state.get("shutdown")
    if isinstance(shutdown, dict) and shutdown.get("shutdown_clean") is not True:
        errors.append(f"run shutdown was not clean: {shutdown}")
    if state.get("observer_status") not in (None, "complete"):
        errors.append(f"observer status is {state.get('observer_status')!r}")
    return state, errors


def _phase_manifest_errors(manifest: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    phases = manifest.get("phases")
    if not isinstance(phases, dict):
        return {}, ["phase manifest phases must be an object"]
    errors: list[str] = []
    declared_required = manifest.get("required_phases")
    if not isinstance(declared_required, list) or set(declared_required) != set(_EXPECTED_PROFILE_PHASES):
        errors.append("phase manifest required_phases must list prefill, mixed and decode")
    top_level_errors = manifest.get("errors", [])
    if isinstance(top_level_errors, list):
        errors.extend(f"phase manifest error: {error}" for error in top_level_errors)
    elif top_level_errors:
        errors.append(f"phase manifest errors must be a list: {top_level_errors!r}")
    if manifest.get("run_status") != "succeeded":
        errors.append(f"phase manifest run status is {manifest.get('run_status')!r}")
    missing = sorted(_EXPECTED_PROFILE_PHASES - set(phases))
    if missing:
        errors.append(f"missing profiler phases: {missing}")
    unexpected = sorted(set(phases) - _EXPECTED_PROFILE_PHASES)
    if unexpected:
        errors.append(f"unexpected profiler phases: {unexpected}")
    for phase, entry in phases.items():
        if not isinstance(entry, dict):
            errors.append(f"{phase} phase manifest entry must be an object")
            continue
        phase_errors = entry.get("errors")
        if not isinstance(phase_errors, list):
            errors.append(f"{phase} phase manifest errors must be a list")
        else:
            errors.extend(f"{phase} phase manifest error: {error}" for error in phase_errors)
        if not isinstance(entry.get("traces"), list):
            errors.append(f"{phase} phase manifest traces must be a list")
        if entry.get("trace_stable") is not True:
            errors.append(f"{phase} phase traces were not confirmed stable")
        reused = entry.get("reused_trace_paths")
        if not isinstance(reused, list) or reused:
            errors.append(f"{phase} phase has reused trace paths: {reused!r}")
        required_ranks = entry.get("required_worker_ranks")
        if (
            not isinstance(required_ranks, list)
            or any(type(rank) is not int for rank in required_ranks)
            or len(required_ranks) != len(set(required_ranks))
        ):
            errors.append(f"{phase} phase required_worker_ranks is missing or invalid")
        archive_paths = entry.get("archive_traces")
        if archive_paths is not None and (
            not isinstance(archive_paths, list) or len(archive_paths) != len(set(archive_paths))
        ):
            errors.append(f"{phase} phase archive trace paths are duplicated or invalid")
    return phases, errors


def _is_moe_kernel(event: dict[str, Any]) -> bool:
    name = str(event.get("name", "")).lower()
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    stack = _argument(args, ("call stack", "stack", "python stack", "stack trace"))
    evidence = f"{name} {stack or ''}".lower()
    return any(token in evidence for token in ("fused_moe", "routed_expert", "moe_runner", "expert_gemm", "moe_kernel"))


def _build_scope_index(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Index valid Kineto CPU ranges once, preserving event object identity."""
    by_thread: dict[tuple[Any, Any], list[tuple[Any, dict[str, Any]]]] = defaultdict(list)
    launches_by_thread: dict[tuple[Any, Any], list[tuple[Any, dict[str, Any]]]] = defaultdict(list)
    by_event_id: dict[int, Any] = {}
    for event in events:
        if event.get("ph") != "X":
            continue
        try:
            scope = _cpu_scope(event)
        except (KeyError, TypeError, ValueError):
            continue
        category = event.get("cat")
        if category in {"cpu_op", "python_function", "user_annotation"}:
            by_thread[scope.thread].append((scope, event))
            by_event_id[id(event)] = scope
        elif category in {"cuda_runtime", "cuda_driver"}:
            launches_by_thread[scope.thread].append((scope, event))
    indexed: dict[str, Any] = {}
    for name, source in (("by_thread", by_thread), ("launches_by_thread", launches_by_thread)):
        indexed[name] = {}
        for thread, entries in source.items():
            entries.sort(key=lambda item: item[0].start)
            indexed[name][thread] = (entries, [scope.start for scope, _ in entries])
    return {
        "by_thread": indexed["by_thread"],
        "launches_by_thread": indexed["launches_by_thread"],
        "by_event_id": by_event_id,
    }


def _build_kernel_owner_index(kernels: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Index correlated kernels by the identity of each owning CPU event."""
    by_owner: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for kernel in kernels:
        seen_owners: set[int] = set()
        for owner in kernel.get("_cpu_scopes", []):
            owner_id = id(owner)
            if owner_id in seen_owners:
                continue
            seen_owners.add(owner_id)
            by_owner[owner_id].append(kernel)
    return by_owner


def _correlated_kernels(
    events: list[dict[str, Any]],
    scope_index: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Use Kineto CPU containment and launch correlations, never GPU timestamps."""
    if scope_index is None:
        scope_index = _build_scope_index(events)
    scopes = scope_index["by_thread"]
    launches = defaultdict(list)
    by_correlation = defaultdict(list)
    for event in events:
        category = event.get("cat")
        if category not in {"cuda_runtime", "cuda_driver"} or event.get("ph") != "X":
            continue
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        correlation = args.get("correlation")
        if correlation is None:
            continue
        try:
            scope = _cpu_scope(event)
        except (KeyError, TypeError, ValueError):
            continue
        launches[scope.thread].append((scope, event))
    for thread, thread_launches in launches.items():
        ordered = scopes.get(thread, ([], []))[0]
        active = {}
        endings = []
        position = 0
        for launch, event in sorted(thread_launches, key=lambda item: item[0].start):
            while position < len(ordered) and ordered[position][0].start <= launch.start:
                scope, owner = ordered[position]
                active[position] = (scope, owner)
                heapq.heappush(endings, (scope.end, position))
                position += 1
            while endings and endings[0][0] < launch.start:
                _, index = heapq.heappop(endings)
                active.pop(index)
            owners = [owner for scope, owner in sorted(
                active.values(), key=lambda item: item[0].end - item[0].start
            ) if scope.contains(launch)]
            by_correlation[event["args"]["correlation"]].append((launch, event, owners))
    kernels = []
    for event in events:
        if event.get("ph", "X") != "X" or event.get("cat") != "kernel":
            continue
        kernel = dict(event)
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        matches = by_correlation.get(args.get("correlation"), [])
        # Runtime/driver aliases may nest. Reused IDs on different threads or
        # disjoint launches are ambiguous and must not supply metadata.
        if matches and all(left[0].contains(right[0]) or right[0].contains(left[0])
                           for left in matches for right in matches):
            _, launch, owners = max(matches, key=lambda item: item[0].end - item[0].start)
            kernel["_launch"] = launch
            kernel["_cpu_scopes"] = owners
            if not _is_graph_launch(launch) and _graph_identity(event.get("args", {})) is None:
                kernel["_cpu_events"] = owners
        kernels.append(kernel)
    return kernels


def _collective_row(event: dict[str, Any]) -> dict[str, Any] | None:
    name = str(event.get("name", ""))
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    owners = event.get("_cpu_events", [])
    communication = [owner for owner in owners
                     if _operation(owner.get("name", ""), owner.get("args", {})) is not None]
    operation = _operation(name, args)
    # A named MNNVL communication kernel can inherit a known fused op identity.
    # Do not label arbitrary compute kernels inside a fused CPU op as collectives.
    fused = next((owner for owner in communication
                  if _provider(owner.get("name", ""), "all_reduce") == "fused_all_reduce_rmsnorm"), None)
    if operation is None and fused is not None and "mnnvl" in name.lower():
        operation = "all_reduce"
    if operation is None and _RAW_COMMUNICATION_CANDIDATE.search(name):
        operations = {_operation(owner.get("name", ""), owner.get("args", {})) for owner in communication}
        operations.discard(None)
        if len(operations) == 1:
            operation = operations.pop()
    if operation is None:
        return None
    communication = [owner for owner in communication
                     if _operation(owner.get("name", ""), owner.get("args", {})) == operation]
    sources = [args] + [owner.get("args", {}) for owner in communication]
    layer_id, layer_name = _layer_evidence(event)
    if layer_id is None:
        for owner in owners:
            layer_id, layer_name = _layer_evidence(owner)
            if layer_id is not None:
                break
    provider = _provider(name, operation)
    if fused is not None and operation == "all_reduce":
        provider = "fused_all_reduce_rmsnorm"
    return {
        "kernel": name,
        "operation": operation,
        "process_group": next((value for source in sources if (value := _process_group(source)) is not None), None),
        "process_group_description": next((value for source in sources if (value := _argument(source, ("Process Group Description",))) is not None), None),
        "participants": next((value for source in sources if (value := _participants(source)) is not None), None),
        "payload": next((value for source in sources if (value := _payload_bytes(source))["bytes"] is not None), {"bytes": None, "source": "unknown"}),
        "provider": provider,
        "layer_id": layer_id,
        "layer_name": layer_name,
        "trace_timestamp_us": event.get("ts"),
        "cpu_metadata_events": [{"name": owner.get("name"), "pid": owner.get("pid"),
                                 "tid": owner.get("tid"), "ts": owner.get("ts")}
                                for owner in owners],
    }


def _graph_report(events: list[dict[str, Any]], kernels: list[dict[str, Any]]) -> dict[str, Any]:
    graph_kernels = [event for event in kernels if _graph_identity(event.get("args", {})) is not None]
    model_kernels = [event for event in kernels if _layer_evidence(event)[0] is not None]
    eager_model_kernels = [event for event in model_kernels if _graph_identity(event.get("args", {})) is None]
    launches = _deduplicated_graph_launches(events, kernels)
    moe_kernels = [event for event in kernels if _is_moe_kernel(event)]
    moe_graph_kernels = [event for event in moe_kernels if _graph_identity(event.get("args", {})) is not None]
    moe_eager_kernels = [event for event in moe_kernels
                         if _graph_identity(event.get("args", {})) is None
                         and event.get("_launch") is not None and not _is_graph_launch(event["_launch"])]

    # A phase may contain several forwards and preparation kernels. Prefer the
    # exported GPUModelRunner frame when it is present; module frames remain a
    # fallback for traces that do not export that frame. Only a complete range
    # supports a whole-forward graph claim.
    model_forward_frames = [event for event in events if _is_model_forward_frame(event)]
    forwards = model_forward_frames or [event for event in events if _is_module_forward_frame(event)]
    forms = []
    for forward in forwards:
        members = [kernel for kernel in kernels if any(owner is forward for owner in kernel.get("_cpu_scopes", []))]
        graph_members = [kernel for kernel in members if _graph_identity(kernel.get("args", {})) is not None
                         and _is_graph_launch(kernel.get("_launch"))]
        graph_launches = {id(kernel["_launch"]) for kernel in graph_members}
        eager_members = [kernel for kernel in members if _graph_identity(kernel.get("args", {})) is None
                         and not _is_graph_launch(kernel.get("_launch"))]
        if members and len(graph_members) == len(members) and len(graph_launches) == 1:
            forms.append("FULL")
        elif len(graph_launches) > 1 and eager_members and len(graph_members) + len(eager_members) == len(members):
            forms.append("PIECEWISE")
        else:
            forms.append("unknown")
    form = forms[0] if forms and len(set(forms)) == 1 else "unknown"

    if moe_kernels and len(moe_graph_kernels) == len(moe_kernels):
        moe_in_graph: bool | None = True
    elif moe_kernels and len(moe_eager_kernels) == len(moe_kernels):
        moe_in_graph = False
    else:
        moe_in_graph = None
    return {
        "form": form,
        "evidence": {
            "cuda_graph_launch_count": len(launches),
            "complete_forward_range_count": len(forwards),
            "graph_kernel_count": len(graph_kernels),
            "model_layer_kernel_count": len(model_kernels),
            "eager_model_layer_kernel_count": len(eager_model_kernels),
            "moe_kernel_count": len(moe_kernels),
            "moe_graph_kernel_count": len(moe_graph_kernels),
        },
        "moe_layer_inside_captured_graph": moe_in_graph,
    }


def _native_step_evidence(
    events: list[dict[str, Any]],
    kernels: list[dict[str, Any]],
    phase: str,
    scope_index: dict[str, Any] | None = None,
    kernel_owner_index: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if scope_index is None:
        scope_index = _build_scope_index(events)
    if kernel_owner_index is None:
        kernel_owner_index = _build_kernel_owner_index(kernels)
    scopes_by_thread = scope_index["by_thread"]
    scopes_by_event_id = scope_index["by_event_id"]
    records: list[dict[str, Any]] = []
    evidence_errors: list[str] = []
    for event in events:
        record = _native_step_record(event)
        if record is None:
            continue
        step_scope = scopes_by_event_id.get(id(event))
        if step_scope is None:
            error = "event is not a valid complete CPU range"
            record.update(
                graph_form="unknown",
                graph_evidence={},
                graph_count=0,
                kernel_count=0,
                moe_layer_inside_captured_graph=None,
                evidence_error=f"native step lacks a valid CPU scope: {error}",
            )
            records.append(record)
            continue

        thread_scopes, starts = scopes_by_thread.get(step_scope.thread, ([], []))
        first = bisect_left(starts, step_scope.start)
        step_events: list[dict[str, Any]] = []
        step_event_ids: set[int] = set()
        for index in range(first, len(thread_scopes)):
            candidate_scope, candidate = thread_scopes[index]
            if candidate_scope.start > step_scope.end:
                break
            if step_scope.contains(candidate_scope):
                step_events.append(candidate)
                step_event_ids.add(id(candidate))

        launch_scopes, launch_starts = scope_index["launches_by_thread"].get(
            step_scope.thread, ([], []),
        )
        launch_first = bisect_left(launch_starts, step_scope.start)
        for index in range(launch_first, len(launch_scopes)):
            launch_scope, launch = launch_scopes[index]
            if launch_scope.start > step_scope.end:
                break
            if step_scope.contains(launch_scope) and _is_graph_launch(launch):
                step_events.append(launch)

        step_kernels: list[dict[str, Any]] = []
        step_kernel_ids: set[int] = set()
        for owner_id in step_event_ids:
            for kernel in kernel_owner_index.get(owner_id, ()):
                kernel_id = id(kernel)
                if kernel_id in step_kernel_ids:
                    continue
                step_kernel_ids.add(kernel_id)
                step_kernels.append(kernel)
        graph = _graph_report(step_events, step_kernels)
        correlated_kernel_count = len(step_kernels)
        record.update(
            graph_form=graph["form"],
            graph_evidence=graph["evidence"],
            graph_count=graph["evidence"]["cuda_graph_launch_count"],
            kernel_count=correlated_kernel_count,
            moe_layer_inside_captured_graph=graph["moe_layer_inside_captured_graph"],
        )
        if correlated_kernel_count == 0:
            record["evidence_error"] = "native step has no correlated kernel evidence"
        records.append(record)

    by_kind: dict[str, list[dict[str, Any]]] = {
        "prefill": [],
        "mixed": [],
        "decode": [],
        "unknown": [],
    }
    for record in records:
        by_kind[record["kind"]].append(record)
        if record["kind"] == "unknown":
            evidence_errors.append(
                "native step marker has zero context_tokens and generation_tokens"
            )
        if record.get("evidence_error"):
            evidence_errors.append(record["evidence_error"])

    def summarize(kind: str) -> dict[str, Any]:
        kind_records = by_kind[kind]
        graph_forms = sorted({record["graph_form"] for record in kind_records})
        return {
            "count": len(kind_records),
            "context_tokens": [record["context_tokens"] for record in kind_records],
            "generation_tokens": [record["generation_tokens"] for record in kind_records],
            "graph_form": graph_forms[0] if len(graph_forms) == 1 else "unknown",
            "graph_forms": graph_forms,
            "graph_count": sum(record["graph_count"] for record in kind_records),
            "graph_step_count": sum(
                record["graph_form"] in {"FULL", "PIECEWISE"}
                for record in kind_records
            ),
            "graph_evidence": [record["graph_evidence"] for record in kind_records],
            "records": kind_records,
        }

    summaries = {kind: summarize(kind) for kind in by_kind}
    expected_kind = {"prefill": "prefill", "mixed": "mixed", "decode": "decode"}.get(phase)
    if not records:
        evidence_errors.append("trace has no native step marker with context/generation evidence")
    if expected_kind is not None and not summaries[expected_kind]["count"]:
        evidence_errors.append(
            f"{phase} phase has no native step classified as {expected_kind}"
        )
    return {
        "count": len(records),
        "records": records,
        "by_kind": summaries,
        "evidence_errors": sorted(set(evidence_errors)),
    }


def analyze_events(
    events: list[dict[str, Any]],
    phase: str,
    trace_identity: str | Path | None = None,
) -> dict[str, Any]:
    scope_index = _build_scope_index(events)
    kernels = _correlated_kernels(events, scope_index)
    kernel_owner_index = _build_kernel_owner_index(kernels)
    collective_rows_by_kernel: dict[int, dict[str, Any]] = {}
    collectives = []
    for event in kernels:
        row = _collective_row(event)
        if row is not None:
            collective_rows_by_kernel[id(event)] = row
            collectives.append(row)
    by_layer: dict[int | str, list[dict[str, Any]]] = {}
    for row in collectives:
        key: int | str = row["layer_id"] if row["layer_id"] is not None else "unknown"
        by_layer.setdefault(key, []).append(row)
    known_layers = [(key, rows) for key, rows in by_layer.items() if isinstance(key, int)]
    representative = max(known_layers, key=lambda item: len(item[1])) if known_layers else ("unknown", by_layer.get("unknown", []))
    kernel_names = [str(event.get("name", "")) for event in kernels]
    dispatch_candidates = [name for name in kernel_names if "dispatch" in name.lower()]
    combine_candidates = [name for name in kernel_names if "combine" in name.lower()]
    dispatch = [name for name in dispatch_candidates if _expert_communication(name, "dispatch")]
    combine = [name for name in combine_candidates if _expert_communication(name, "combine")]
    communication_kernel_candidates = [
        str(event.get("name", ""))
        for event in kernels
        if _graph_identity(event.get("args", {})) is not None
        and _RAW_COMMUNICATION_CANDIDATE.search(str(event.get("name", "")))
        and id(event) not in collective_rows_by_kernel
    ]
    all_to_all = [row for row in collectives if row["operation"] == "all_to_all"]
    tp_rows = [
        {"kernel": row["kernel"], "provider": row["provider"], "process_group": row["process_group"]}
        for row in collectives
        if row["operation"] == "all_reduce"
        and any(isinstance(value, str) and re.search(r"\b(tp|tensor)[_-]?parallel\b|\btp\b", value, re.IGNORECASE)
                for value in (row["process_group"], row["process_group_description"]))
    ]
    role = _trace_role(trace_identity)
    native_steps = _native_step_evidence(
        events, kernels, phase, scope_index, kernel_owner_index,
    )
    native_step_count = native_steps["count"]
    status = "unknown"
    if role == "worker":
        status = (
            "complete"
            if native_step_count > 0
            and any(record.get("kernel_count", 0) > 0 for record in native_steps["records"])
            and not native_steps["evidence_errors"]
            else "incomplete"
        )
    return {
        "phase": phase,
        "trace_role": role,
        "status": status,
        "native_step_count": native_step_count,
        "native_steps": native_steps,
        "kernel_event_count": len(kernels),
        "representative_decoder_layer": representative[0],
        "representative_layer_collectives": representative[1],
        "all_collective_kernels": collectives,
        "tp_all_reduce_kernels": tp_rows,
        "tp_all_reduce_status": "known" if tp_rows else "unknown: no all-reduce kernel carried a TP process-group identity",
        "all_to_all_present": bool(all_to_all),
        "all_to_all_kernels": all_to_all,
        "dispatch_kernel_present": bool(dispatch),
        "dispatch_kernels": dispatch,
        "dispatch_kernel_candidates": dispatch_candidates,
        "combine_kernel_present": bool(combine),
        "combine_kernels": combine,
        "combine_kernel_candidates": combine_candidates,
        "communication_kernel_candidates": communication_kernel_candidates,
        "cuda_graph": _graph_report(events, kernels),
    }


def _expert_communication(name: str, operation: str) -> bool:
    lowered = name.lower()
    if re.search(rf"(?:^|[^a-z0-9])moe_{operation}(?:_|[^a-z0-9]|$)", lowered):
        return True
    return bool(re.search(r"(?:^|[^a-z0-9])(?:deep_ep|deepep|mori|nixl|all2all|all_to_all)(?:_|[^a-z0-9]|$)", lowered)
                and re.search(rf"(?:^|[^a-z0-9]){operation}(?:_|[^a-z0-9]|$)", lowered))


def _parallel_config(log_text: str) -> dict[str, Any]:
    values = _ENGINE_LOG.parse_engine_log(log_text)["values"]
    config_line = values["engine_config_line"]
    parallel_match = re.search(r"parallel_config\s*=\s*ParallelConfig\((.*?)\)", config_line or "")
    parallel_text = parallel_match.group(1) if parallel_match else config_line
    fields = {field: _ENGINE_LOG.first_match((rf"\b{field}\s*=\s*(\d+)",), parallel_text or "", int)
              for field in ("tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size")}
    fields["enable_expert_parallel"] = _ENGINE_LOG.first_match(
        (r"\benable_expert_parallel\s*=\s*(True|False)",), parallel_text or "", _ENGINE_LOG.parse_bool
    )
    if fields["enable_expert_parallel"] is None:
        fields["enable_expert_parallel"] = _ENGINE_LOG.first_match(
            (r"\[EP Rank \d+/\d+\] Expert parallelism is (enabled|disabled)",), log_text, _ENGINE_LOG.parse_bool
        )
    return {
        "engine_config_line": config_line,
        "parallel_config": parallel_text,
        "parallel_fields": fields,
        "configured_cuda_graph_mode": values["cuda_graph_mode"],
        "compilation_mode": values["compilation_mode"],
    }


def analyze_trace_directory(
    trace_root: Path,
    engine_log: Path,
    phase_manifest: Path,
    expected_worker_ranks: int | None = None,
) -> dict[str, Any]:
    manifest = json.loads(phase_manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("phase manifest must be a JSON object")
    phase_traces, phase_errors = _phase_manifest_errors(manifest)
    run_state, run_errors = _run_state_errors(phase_manifest.parent / "run.json")
    phase_errors.extend(run_errors)

    expected_rank_sets: dict[str, set[int]] = {}
    for phase, entry in phase_traces.items():
        if not isinstance(entry, dict):
            continue
        declared = entry.get("required_worker_ranks")
        if isinstance(declared, list) and all(type(rank) is int for rank in declared):
            expected_rank_sets[phase] = set(declared)
        if expected_worker_ranks is not None:
            expected = set(range(expected_worker_ranks))
            if expected_rank_sets.get(phase) != expected:
                phase_errors.append(
                    f"{phase} phase required worker ranks do not match expected {sorted(expected)}"
                )
                expected_rank_sets[phase] = expected

    trace_hash = hashlib.sha256()
    trace_files: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    manifest_paths: set[str] = set()
    for phase, entry in phase_traces.items():
        if not isinstance(entry, dict):
            continue
        paths = entry.get("traces", [])
        if not isinstance(paths, list):
            continue
        if len(paths) != len(set(paths)):
            phase_errors.append(f"{phase} phase has duplicate trace paths")
        archive_paths = entry.get("archive_traces", [])
        if isinstance(archive_paths, list) and len(archive_paths) != len(set(archive_paths)):
            phase_errors.append(f"{phase} phase has duplicate archive trace paths")
        if isinstance(archive_paths, list) and not set(paths).issubset(set(archive_paths)):
            phase_errors.append(f"{phase} phase worker traces are missing from archive_traces")
        for relative in paths:
            relative_key = str(relative)
            if relative_key in manifest_paths:
                phase_errors.append(f"trace path is reused across phases: {relative_key}")
            manifest_paths.add(relative_key)
            path = Path(relative)
            if not path.is_absolute():
                path = trace_root / path
            relative_path = str(path.relative_to(trace_root)) if path.is_relative_to(trace_root) else str(path)
            role, rank = classify_trace_path(relative_path)
            if role != "worker":
                phase_errors.append(f"{phase} phase trace is not a worker trace: {relative_path}")
            if not path.is_file():
                phase_errors.append(f"Trace manifest names a missing trace: {path}")
                continue
            valid, integrity_error = _trace_integrity(path)
            if not valid:
                phase_errors.append(f"{relative_path}: {integrity_error}")
                continue
            digest = _sha256_file(path)
            trace_hash.update(relative_path.encode("utf-8"))
            trace_hash.update(bytes.fromhex(digest))
            trace_files.append({
                "path": relative_path,
                "phase": phase,
                "sha256": digest,
                "worker_rank": rank,
            })
            try:
                event_report = analyze_events(
                    _load_events(path), phase, trace_identity=relative_path,
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                phase_errors.append(
                    f"{relative_path}: trace event analysis failed: {type(error).__name__}: {error}"
                )
                event_report = {
                    "phase": phase,
                    "trace_role": role,
                    "trace_rank": rank,
                    "status": "incomplete",
                    "native_steps": {"evidence_errors": [str(error)]},
                }
            event_report["trace_rank"] = rank
            records.append({"path": relative_path, **event_report})

    for phase in sorted(_EXPECTED_PROFILE_PHASES & set(phase_traces)):
        entry = phase_traces[phase]
        if not isinstance(entry, dict):
            continue
        phase_records = [record for record in records if record.get("phase") == phase]
        worker_records = [record for record in phase_records if record.get("trace_role") == "worker"]
        observed_ranks = [record.get("trace_rank") for record in worker_records]
        if len(observed_ranks) != len(set(observed_ranks)):
            phase_errors.append(f"{phase} phase has duplicate worker ranks: {observed_ranks}")
        expected = expected_rank_sets.get(phase)
        if expected is None:
            phase_errors.append(f"{phase} phase required worker rank coverage is unavailable")
        elif set(observed_ranks) != expected:
            phase_errors.append(
                f"{phase} phase worker rank coverage is {sorted(set(observed_ranks))}, expected {sorted(expected)}"
            )
        if not worker_records:
            phase_errors.append(f"{phase} phase has no worker trace")
        phase_errors.extend(
            f"{record['path']}: {error}"
            for record in worker_records
            for error in record.get("native_steps", {}).get("evidence_errors", [])
        )
        phase_errors.extend(
            f"{record['path']}: worker trace analysis is incomplete"
            for record in worker_records
            if record.get("status") != "complete"
        )

    unknown_records = [record for record in records if record.get("trace_role") == "unknown"]
    phase_errors.extend(
        f"{record['path']}: unknown trace role cannot complete a worker phase"
        for record in unknown_records
    )
    unexpected_archive = []
    for phase, entry in phase_traces.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("archive_traces"), list):
            continue
        unexpected_archive.extend(
            f"{phase}: {path}"
            for path in entry["archive_traces"]
            if path in manifest_paths and path not in {
                record["path"] for record in trace_files if record["phase"] == phase
            }
        )
    if unexpected_archive:
        phase_errors.append(f"archive trace paths are not worker analysis paths: {unexpected_archive}")

    log_text = engine_log.read_text(encoding="utf-8", errors="replace")
    worker_reports = [record for record in records if record.get("trace_role") == "worker"]
    result = {
        "schema_version": 1,
        "status": "complete" if (
            worker_reports
            and not phase_errors
            and all(record.get("status") == "complete" for record in worker_reports)
        ) else "incomplete",
        "errors": sorted(set(phase_errors)),
        "run_state": run_state,
        "trace_set_sha256": trace_hash.hexdigest() if trace_files else None,
        "trace_files": trace_files,
        "engine_parallel_configuration": _parallel_config(log_text),
        "phase_reports": records,
    }
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze_run(run_root: Path, experiment_config: Path, model_config: Path) -> dict[str, Any]:
    from routing import analyze_routing

    experiment = json.loads(experiment_config.read_text(encoding="utf-8"))
    layouts: dict[str, Any] = {}
    for layout in experiment["layouts"]:
        layout_root = run_root / layout["name"]
        clean_root = layout_root / "clean"
        diagnostic_root = layout_root / "diagnostic"
        expected_worker_ranks = layout.get("tensor_parallel_size")
        layouts[layout["name"]] = {
            "layout": layout,
            "trace": analyze_trace_directory(
                clean_root / "traces",
                clean_root / "engine.log",
                clean_root / "phase_manifest.json",
                expected_worker_ranks=expected_worker_ranks,
            ),
            "routing": analyze_routing(
                diagnostic_root / "routing",
                diagnostic_root / "phase_manifest.json",
                model_config,
                experiment_config,
                expected_worker_ranks=expected_worker_ranks,
            ),
        }
    errors = {
        f"{name} {kind}: {error}"
        for name, value in layouts.items()
        for kind in ("trace", "routing")
        for error in value[kind].get("errors", [])
    }
    return {
        "schema_version": 1,
        "status": "complete" if not errors else "incomplete",
        "errors": sorted(errors),
        "run_root": str(run_root),
        "model_config": str(model_config),
        "layouts": layouts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="analyze the traces from one clean server run")
    analyze.add_argument("--trace-root", required=True, type=Path)
    analyze.add_argument("--engine-log", required=True, type=Path)
    analyze.add_argument("--phase-manifest", required=True, type=Path)
    analyze.add_argument("--output", type=Path)
    analyze_run_parser = subparsers.add_parser("analyze-run", help="analyze trace and routing evidence for all planned layouts")
    analyze_run_parser.add_argument("--run-root", required=True, type=Path)
    analyze_run_parser.add_argument("--experiment-config", required=True, type=Path)
    analyze_run_parser.add_argument("--model-config", required=True, type=Path)
    analyze_run_parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "analyze":
            result = analyze_trace_directory(args.trace_root, args.engine_log, args.phase_manifest)
        else:
            result = analyze_run(args.run_root, args.experiment_config, args.model_config)
        rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"trace analysis failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

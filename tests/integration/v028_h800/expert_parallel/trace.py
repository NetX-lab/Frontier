#!/usr/bin/env python3
"""Analyze vLLM 0.28.0 torch.profiler traces without filling missing evidence."""

from __future__ import annotations

import argparse
import ast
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
    if "allreduce" in text or "all_reduce" in text:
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
    if "nccl" in lowered:
        return "nccl"
    if "custom_all_reduce" in lowered or "customallreduce" in lowered or "vllm_all_reduce" in lowered:
        return "vllm_custom_all_reduce"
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


def _is_graph_launch(event: dict[str, Any]) -> bool:
    category = str(event.get("cat", "")).lower()
    name = str(event.get("name", "")).lower()
    return category in {"cuda_runtime", "cuda_driver"} and "graphlaunch" in name


def _is_moe_kernel(event: dict[str, Any]) -> bool:
    name = str(event.get("name", "")).lower()
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    stack = _argument(args, ("call stack", "stack", "python stack", "stack trace"))
    evidence = f"{name} {stack or ''}".lower()
    return any(token in evidence for token in ("fused_moe", "routed_expert", "moe_runner", "expert_gemm", "moe_kernel"))


def _correlated_kernels(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use Kineto CPU containment and launch correlations, never GPU timestamps."""
    scopes = defaultdict(list)
    launches = defaultdict(list)
    by_correlation = defaultdict(list)
    for event in events:
        category = event.get("cat")
        if category in {"cpu_op", "python_function", "user_annotation"}:
            scope = _cpu_scope(event)
            scopes[scope.thread].append((scope, event))
        elif category in {"cuda_runtime", "cuda_driver"}:
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                scope = _cpu_scope(event)
                launches[scope.thread].append((scope, event))
    for thread, thread_launches in launches.items():
        ordered = sorted(scopes[thread], key=lambda item: item[0].start)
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
        if event.get("cat") != "kernel":
            continue
        kernel = dict(event)
        matches = by_correlation.get(event.get("args", {}).get("correlation"), [])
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
    args = event.get("args", {})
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
    if operation is None and "nccl" in name.lower():
        operations = {_operation(owner.get("name", ""), owner.get("args", {})) for owner in communication}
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
    launches = [event for event in events if _is_graph_launch(event)]
    moe_kernels = [event for event in kernels if _is_moe_kernel(event)]
    moe_graph_kernels = [event for event in moe_kernels if _graph_identity(event.get("args", {})) is not None]
    moe_eager_kernels = [event for event in moe_kernels
                         if _graph_identity(event.get("args", {})) is None
                         and event.get("_launch") is not None and not _is_graph_launch(event["_launch"])]

    # A phase may contain several forwards and preparation kernels. Only a
    # complete native module range supports a whole-forward graph claim.
    forwards = [event for event in events if event.get("cat") == "python_function"
                and re.fullmatch(r"nn.Module: Qwen3(?:Moe)?ForCausalLM_\d+", str(event.get("name", "")))]
    forms = []
    for forward in forwards:
        members = [kernel for kernel in kernels if any(owner is forward for owner in kernel.get("_cpu_scopes", []))]
        graph_members = [kernel for kernel in members if _graph_identity(kernel.get("args", {})) is not None
                         and _is_graph_launch(kernel["_launch"])]
        graph_launches = {id(kernel["_launch"]) for kernel in graph_members}
        eager_members = [kernel for kernel in members if _graph_identity(kernel.get("args", {})) is None
                         and not _is_graph_launch(kernel["_launch"])]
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


def analyze_events(events: list[dict[str, Any]], phase: str) -> dict[str, Any]:
    kernels = _correlated_kernels(events)
    collectives = [row for event in kernels if (row := _collective_row(event)) is not None]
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
    all_to_all = [row for row in collectives if row["operation"] == "all_to_all"]
    tp_rows = [
        {"kernel": row["kernel"], "provider": row["provider"], "process_group": row["process_group"]}
        for row in collectives
        if row["operation"] == "all_reduce"
        and any(isinstance(value, str) and re.search(r"\b(tp|tensor)[_-]?parallel\b|\btp\b", value, re.IGNORECASE)
                for value in (row["process_group"], row["process_group_description"]))
    ]
    return {
        "phase": phase,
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


def analyze_trace_directory(trace_root: Path, engine_log: Path, phase_manifest: Path) -> dict[str, Any]:
    manifest = json.loads(phase_manifest.read_text(encoding="utf-8"))
    phase_traces = manifest.get("phases", {})
    records: list[dict[str, Any]] = []
    trace_hash = hashlib.sha256()
    trace_files: list[dict[str, Any]] = []
    for phase, entry in phase_traces.items():
        paths = entry.get("traces", []) if isinstance(entry, dict) else entry
        for relative in paths:
            path = Path(relative)
            if not path.is_absolute():
                path = trace_root / path
            if not path.is_file():
                raise FileNotFoundError(f"Trace manifest names a missing trace: {path}")
            digest = _sha256_file(path)
            relative_path = str(path.relative_to(trace_root)) if path.is_relative_to(trace_root) else str(path)
            trace_hash.update(relative_path.encode("utf-8"))
            trace_hash.update(bytes.fromhex(digest))
            trace_files.append({"path": relative_path, "phase": phase, "sha256": digest})
            records.append({"path": relative_path, **analyze_events(_load_events(path), phase)})
    log_text = engine_log.read_text(encoding="utf-8", errors="replace")
    result = {
        "schema_version": 1,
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
        layouts[layout["name"]] = {
            "layout": layout,
            "trace": analyze_trace_directory(
                clean_root / "traces",
                clean_root / "engine.log",
                clean_root / "phase_manifest.json",
            ),
            "routing": analyze_routing(
                diagnostic_root / "routing",
                diagnostic_root / "phase_manifest.json",
                model_config,
                experiment_config,
            ),
        }
    return {
        "schema_version": 1,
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

#!/usr/bin/env python3
"""Analyze vLLM 0.28.0 torch.profiler traces without filling missing evidence."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable

from frontier.profiling.common.trace.kernel_trace import load_trace_events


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
    explicit = _argument(args, ("collective operation", "operation", "op", "collective"))
    text = f"{name} {explicit or ''}".lower().replace("-", "_").replace(" ", "_")
    if "allreduce" in text or "all_reduce" in text:
        return "all_reduce"
    if "reduce_scatter" in text or "reducescatter" in text:
        return "reduce_scatter"
    if "allgather" in text or "all_gather" in text:
        return "all_gather"
    if "alltoall" in text or "all_to_all" in text or "all2all" in text:
        return "all_to_all"
    if "sendrecv" in text or "send_recv" in text or "alltoallv" in text or "all_to_allv" in text:
        return "all_to_all"
    return None


def _dtype_bytes(value: Any) -> int | None:
    if not isinstance(value, str):
        return None
    dtype = value.lower().replace("torch.", "").replace("at::", "")
    if any(token in dtype for token in ("bfloat16", "float16", "half", "fp16")):
        return 2
    if any(token in dtype for token in ("float32", "float", "fp32", "int32")):
        return 4
    if any(token in dtype for token in ("float64", "double", "int64")):
        return 8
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
    parsed_shape = _shape(dims)
    element_bytes = _dtype_bytes(dtype)
    if parsed_shape is not None and element_bytes is not None:
        elements = 1
        for dimension in parsed_shape:
            elements *= dimension
        return {"bytes": elements * element_bytes, "source": "trace input shape and dtype"}
    return {"bytes": None, "source": "unknown"}


def _process_group(args: dict[str, Any]) -> Any:
    return _argument(args, ("process_group", "process group", "group_name", "pg_name", "process_group_id"))


def _participants(args: dict[str, Any]) -> int | None:
    value = _argument(args, ("nranks", "world_size", "group_size", "participants", "num_ranks"))
    return _as_int(value)


def _provider(name: str, operation: str) -> str:
    lowered = name.lower()
    if operation == "all_reduce" and any(token in lowered for token in ("rmsnorm", "rms_norm")):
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
    if graph_id is None or node_id is None or graph_id < 0 or node_id < 0:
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


def _collective_row(event: dict[str, Any]) -> dict[str, Any] | None:
    name = str(event.get("name", ""))
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    operation = _operation(name, args)
    if operation is None or str(event.get("cat", "")).lower() != "kernel":
        return None
    layer_id, layer_name = _layer_evidence(event)
    return {
        "kernel": name,
        "operation": operation,
        "process_group": _process_group(args),
        "participants": _participants(args),
        "payload": _payload_bytes(args),
        "provider": _provider(name, operation),
        "layer_id": layer_id,
        "layer_name": layer_name,
        "trace_timestamp_us": event.get("ts"),
    }


def _graph_report(events: list[dict[str, Any]], phase: str) -> dict[str, Any]:
    kernels = [event for event in events if event.get("cat") == "kernel"]
    graph_kernels = [event for event in kernels if _graph_identity(event.get("args", {})) is not None]
    model_kernels = [event for event in kernels if _layer_evidence(event)[0] is not None]
    eager_model_kernels = [event for event in model_kernels if _graph_identity(event.get("args", {})) is None]
    launches = [event for event in events if _is_graph_launch(event)]
    moe_kernels = [event for event in kernels if _is_moe_kernel(event)]
    moe_graph_kernels = [event for event in moe_kernels if _graph_identity(event.get("args", {})) is not None]
    moe_eager_kernels = [event for event in moe_kernels if _graph_identity(event.get("args", {})) is None]

    if model_kernels and len(graph_kernels) >= len(model_kernels) and not eager_model_kernels:
        form = "FULL"
    elif launches and graph_kernels and eager_model_kernels and phase == "mixed":
        form = "PIECEWISE"
    else:
        form = "unknown"

    if moe_graph_kernels:
        moe_in_graph: bool | None = True
    elif moe_kernels:
        moe_in_graph = False if moe_eager_kernels else None
    else:
        moe_in_graph = None
    return {
        "form": form,
        "evidence": {
            "cuda_graph_launch_count": len(launches),
            "graph_kernel_count": len(graph_kernels),
            "model_layer_kernel_count": len(model_kernels),
            "eager_model_layer_kernel_count": len(eager_model_kernels),
            "moe_kernel_count": len(moe_kernels),
            "moe_graph_kernel_count": len(moe_graph_kernels),
        },
        "moe_layer_inside_captured_graph": moe_in_graph,
    }


def analyze_events(events: list[dict[str, Any]], phase: str) -> dict[str, Any]:
    collectives = [row for event in events if (row := _collective_row(event)) is not None]
    by_layer: dict[int | str, list[dict[str, Any]]] = {}
    for row in collectives:
        key: int | str = row["layer_id"] if row["layer_id"] is not None else "unknown"
        by_layer.setdefault(key, []).append(row)
    known_layers = [(key, rows) for key, rows in by_layer.items() if isinstance(key, int)]
    representative = max(known_layers, key=lambda item: len(item[1])) if known_layers else ("unknown", by_layer.get("unknown", []))
    kernel_names = [str(event.get("name", "")).lower() for event in events if event.get("cat") == "kernel"]
    dispatch = [name for name in kernel_names if "dispatch" in name]
    combine = [name for name in kernel_names if "combine" in name]
    all_to_all = [row for row in collectives if row["operation"] == "all_to_all"]
    tp_rows = [
        {"kernel": row["kernel"], "provider": row["provider"], "process_group": row["process_group"]}
        for row in collectives
        if row["operation"] == "all_reduce"
        and isinstance(row["process_group"], str)
        and re.search(r"\b(tp|tensor)[_-]?parallel\b|\btp\b", row["process_group"], re.IGNORECASE)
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
        "combine_kernel_present": bool(combine),
        "combine_kernels": combine,
        "cuda_graph": _graph_report(events, phase),
    }


def _parallel_config(log_text: str) -> dict[str, Any]:
    config_line = next(
        (line for line in log_text.splitlines() if "Initializing a V1 LLM engine" in line and "with config" in line),
        None,
    )
    parallel_match = re.search(r"parallel_config\s*=\s*ParallelConfig\((.*?)\)", config_line or "")
    parallel_text = parallel_match.group(1) if parallel_match else None
    fields: dict[str, Any] = {}
    if parallel_text is not None:
        for field in ("tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size", "enable_expert_parallel"):
            match = re.search(rf"\b{field}\s*=\s*(True|False|\d+)", parallel_text)
            if match:
                raw = match.group(1)
                fields[field] = raw == "True" if raw in {"True", "False"} else int(raw)
            else:
                fields[field] = None
    else:
        fields = {field: None for field in ("tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size", "enable_expert_parallel")}
    graph_match = re.search(r"cudagraph_mode\s*=\s*(?:<[^>]*?\.)?([A-Z_]+)", config_line or "")
    compilation_match = re.search(r"\bcompilation_mode\s*=\s*(?:<[^>]*?\.)?([A-Z_]+)", config_line or "")
    return {
        "engine_config_line": config_line,
        "parallel_config": parallel_text,
        "parallel_fields": fields,
        "configured_cuda_graph_mode": graph_match.group(1) if graph_match else None,
        "compilation_mode": compilation_match.group(1) if compilation_match else None,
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

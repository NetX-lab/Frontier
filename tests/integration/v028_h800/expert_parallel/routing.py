#!/usr/bin/env python3
"""Observe dummy-router choices in a diagnostic vLLM process and compare them."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextvars import ContextVar
import json
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable


_RUNNER_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar("frontier_expert_runner", default=None)
_INSTALLED = False
_LAYER_METADATA: set[tuple[str, int | None]] = set()
_RUNNER_METADATA: dict[int, dict[str, Any]] = {}
_ROUTE_ORDINALS: Counter[tuple[int | None, int | None]] = Counter()


def _layer_index(name: Any) -> int | None:
    if not isinstance(name, str):
        return None
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return int(match.group(1)) if match else None


def _global_rank() -> int | None:
    import torch.distributed as distributed
    if distributed.is_available() and distributed.is_initialized():
        return int(distributed.get_rank())
    for name in ("RANK", "VLLM_RANK", "GLOBAL_RANK"):
        value = os.environ.get(name)
        if value is not None and value.isdigit():
            return int(value)
    return None


def _append_record(output_dir: Path, rank: int | None, record: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rank_name = str(rank) if rank is not None else "unknown"
    path = output_dir / f"routing_rank-{rank_name}_pid-{os.getpid()}.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")


def _runner_metadata(runner: Any) -> dict[str, Any]:
    routed = getattr(runner, "routed_experts", None)
    layer_name = getattr(routed, "layer_name", None)
    manager = getattr(routed, "expert_map_manager", None)
    ep_size = getattr(manager, "ep_size", None)
    ep_rank = getattr(manager, "ep_rank", None)
    local_experts = manager.get_local_expert_ids() if manager is not None else None
    return {
        "layer_name": layer_name if isinstance(layer_name, str) else None,
        "layer_id": _layer_index(layer_name),
        "ep_size": ep_size if type(ep_size) is int else None,
        "ep_rank": ep_rank if type(ep_rank) is int else None,
        "local_expert_ids": local_experts if isinstance(local_experts, list) else None,
    }


def install_vllm_observer(output_dir: str | Path) -> None:
    """Wrap the v0.28.0 MoE runner/router to copy selected IDs after routing."""
    global _INSTALLED
    if _INSTALLED:
        return
    target_dir = Path(output_dir)
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    original_forward = MoERunner.forward
    original_select = FusedMoERouter.select_experts

    def observed_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        rank = _global_rank()
        metadata = _RUNNER_METADATA.get(id(self))
        try:
            if metadata is None:
                metadata = _runner_metadata(self)
                _RUNNER_METADATA[id(self)] = metadata
            layer_key = (str(metadata.get("layer_name")), rank)
            if layer_key not in _LAYER_METADATA:
                _append_record(target_dir, rank, {"kind": "layer", "time_ns": time.monotonic_ns(), "global_rank": rank, **metadata})
                _LAYER_METADATA.add(layer_key)
        except Exception as error:
            _append_record(target_dir, rank, {
                "kind": "observer_error", "time_ns": time.monotonic_ns(),
                "error": f"{type(error).__name__}: {error}",
            })
            raise
        token = _RUNNER_CONTEXT.set(metadata)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            _RUNNER_CONTEXT.reset(token)

    def observed_select(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        metadata = _RUNNER_CONTEXT.get() or {}
        rank = _global_rank()
        key = (rank, metadata.get("layer_id"))
        ordinal = _ROUTE_ORDINALS[key]
        _ROUTE_ORDINALS[key] += 1
        observed_at = time.monotonic_ns()
        result = original_select(self, hidden_states, *args, **kwargs)
        try:
            ids = result[1].detach().cpu().tolist()
            record = {
                "kind": "route", "time_ns": observed_at,
                "observed_call_ordinal": ordinal,
                "global_rank": rank,
                "layer_name": metadata.get("layer_name"),
                "layer_id": metadata.get("layer_id"),
                "ep_size": metadata.get("ep_size"),
                "ep_rank": metadata.get("ep_rank"),
                "local_expert_ids": metadata.get("local_expert_ids"),
                "input_tokens": int(hidden_states.shape[0]), "topk_ids": ids,
            }
            _append_record(target_dir, rank, record)
        except Exception as error:
            _append_record(target_dir, rank, {
                "kind": "observer_error", "time_ns": time.monotonic_ns(),
                "error": f"{type(error).__name__}: {error}",
            })
            raise
        return result

    observed_forward.__name__ = original_forward.__name__
    observed_forward.__doc__ = original_forward.__doc__
    observed_forward._frontier_route_observer = True
    observed_select.__name__ = original_select.__name__
    observed_select.__doc__ = original_select.__doc__
    observed_select._frontier_route_observer = True
    MoERunner.forward = observed_forward
    FusedMoERouter.select_experts = observed_select
    _INSTALLED = True
    _append_record(target_dir, _global_rank(), {
        "kind": "observer_installed",
        "time_ns": time.monotonic_ns(),
        "runner_method": "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner.forward",
        "router_method": "vllm.model_executor.layers.fused_moe.router.fused_moe_router.FusedMoERouter.select_experts",
    })


_RUNNER_MODULE = "vllm.model_executor.layers.fused_moe.runner.moe_runner"


class _ObserverLoader(importlib.abc.Loader):
    def __init__(self, loader, output_dir):
        self.loader = loader
        self.output_dir = output_dir

    def create_module(self, spec):
        create = getattr(self.loader, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        try:
            install_vllm_observer(self.output_dir)
        except Exception as error:
            _append_record(Path(self.output_dir), None, {
                "kind": "observer_error", "time_ns": time.monotonic_ns(),
                "error": f"observer installation: {type(error).__name__}: {error}",
            })
            raise


class _ObserverFinder(importlib.abc.MetaPathFinder):
    def __init__(self, output_dir):
        self.output_dir = output_dir

    def find_spec(self, fullname, path, target=None):
        if fullname != _RUNNER_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _ObserverLoader(spec.loader, self.output_dir)
        return spec


def install_lazy_observer(output_dir: str | Path) -> None:
    """Use the worker-probe import mechanism without importing Torch or vLLM."""
    if not any(isinstance(finder, _ObserverFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _ObserverFinder(output_dir))


def route_alignment_errors(records, expected_ranks, expected_layers):
    """Require observed rank/layer/ordinal identity and every model participant."""
    routes = [row for row in records if row.get("kind") == "route"]
    errors = []
    observed = set()
    calls = set()
    for row in routes:
        rank, layer, ordinal = (row.get(name) for name in ("global_rank", "layer_id", "observed_call_ordinal"))
        if (type(rank) is not int or not 0 <= rank < expected_ranks
                or type(layer) is not int or not 0 <= layer < expected_layers
                or type(ordinal) is not int or ordinal < 0):
            errors.append(f"Unaligned route identity: rank={rank}, layer={layer}, ordinal={ordinal}")
            continue
        observed.add((rank, layer))
        key = (rank, layer, ordinal)
        if key in calls:
            errors.append(f"Duplicate observed route call: {key}")
        calls.add(key)
    missing = sorted({(r, layer) for r in range(expected_ranks) for layer in range(expected_layers)} - observed)
    if missing:
        errors.append(f"Missing rank/layer route evidence: {missing}")
    return errors


def load_records(records_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for path in sorted(records_dir.glob("routing_rank-*_pid-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid observer JSON at {path}:{line_number}: {error}") from error
                if row.get("kind") == "observer_error":
                    errors.append(row)
                else:
                    records.append(row)
    for path in sorted(records_dir.glob("observer_error*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                errors.append(json.loads(line))
    return records, errors


def per_rank_imbalance(loads: dict[int, int]) -> float | None:
    if not loads or any(type(value) is not int or value < 0 for value in loads.values()):
        return None
    average = sum(loads.values()) / len(loads)
    if average == 0:
        return None
    return max(loads.values()) / average


def total_variation_distance(observed: dict[int, int], expected: dict[int, float]) -> float | None:
    total = sum(observed.values())
    if total <= 0 or not expected:
        return None
    ids = set(observed) | set(expected)
    return 0.5 * sum(abs(observed.get(expert_id, 0) / total - expected.get(expert_id, 0.0)) for expert_id in ids)


def compare_distribution(
    observed: dict[int, int], *, expert_count: int, seed: int, layer_id: int,
    maximum_distance: float,
) -> dict[str, Any]:
    from frontier.moe_ep_workload import generate_moe_routing_ratios

    distances: dict[str, float | None] = {}
    for distribution in ("balanced", "random"):
        expected = generate_moe_routing_ratios(
            total_expert_num=expert_count,
            distribution_type=distribution,
            seed=seed,
            layer_id=layer_id,
        )
        distances[distribution] = total_variation_distance(observed, expected)
    known = {name: distance for name, distance in distances.items() if distance is not None}
    if not known:
        closer = None
        status = "unknown"
    else:
        minimum = min(known.values())
        closest = [name for name, distance in known.items() if abs(distance - minimum) < 1e-12]
        closer = closest[0] if len(closest) == 1 else "tie"
        status = "match" if minimum <= maximum_distance else "mismatch"
    return {
        "closer_distribution": closer,
        "status": status,
        "maximum_total_variation_distance": maximum_distance,
        "total_variation_distance": distances,
    }


def _phase_for(time_ns: int, phase_manifest: dict[str, Any]) -> str | None:
    matches = []
    for name, window in phase_manifest.get("phases", {}).items():
        start = window.get("start_ns")
        end = window.get("end_ns")
        if type(start) is int and type(end) is int and start <= time_ns <= end:
            matches.append(name)
    return matches[0] if len(matches) == 1 else None


def _valid_ids(row: dict[str, Any], expert_count: int) -> list[int]:
    values = row.get("topk_ids")
    if not isinstance(values, list):
        return []
    flattened: list[int] = []
    for token_row in values:
        if not isinstance(token_row, list):
            return []
        for expert_id in token_row:
            if type(expert_id) is not int or not 0 <= expert_id < expert_count:
                raise ValueError(f"Router returned expert ID outside [0, {expert_count}): {expert_id!r}")
            flattened.append(expert_id)
    return flattened


def _step_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    grouped = defaultdict(lambda: defaultdict(list))
    unaligned_count = 0
    for row in rows:
        rank, layer_id, ordinal = (row.get(name) for name in ("global_rank", "layer_id", "observed_call_ordinal"))
        if any(type(value) is not int or value < 0 for value in (rank, layer_id, ordinal)):
            unaligned_count += 1
            continue
        grouped[ordinal][layer_id].append(row)
    return [
        {"step_index": ordinal, "observed_call_ordinal": ordinal,
         "layers": {layer: sorted(values, key=lambda row: row["global_rank"])
                    for layer, values in layers.items()}}
        for ordinal, layers in sorted(grouped.items())
    ], unaligned_count


def _expert_placement(records: list[dict[str, Any]], expert_count: int) -> dict[str, Any]:
    by_layer: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        if row.get("kind") != "layer" or type(row.get("layer_id")) is not int:
            continue
        rank = row.get("ep_rank")
        size = row.get("ep_size")
        experts = row.get("local_expert_ids")
        if type(rank) is int and type(size) is int and isinstance(experts, list):
            by_layer[row["layer_id"]][rank] = {
                "ep_size": size,
                "local_expert_ids": sorted(item for item in experts if type(item) is int),
            }

    layouts = []
    for layer_id, ranks in sorted(by_layer.items()):
        sizes = {row["ep_size"] for row in ranks.values()}
        ep_size = next(iter(sizes)) if len(sizes) == 1 else None
        complete = type(ep_size) is int and set(ranks) == set(range(ep_size))
        ownership = [expert for row in ranks.values() for expert in row["local_expert_ids"]]
        unique_ownership = len(ownership) == len(set(ownership))
        covers_model = set(ownership) == set(range(expert_count))
        layouts.append({
            "layer_id": layer_id,
            "ep_size": ep_size,
            "local_expert_ids_by_ep_rank": {
                str(rank): row["local_expert_ids"] for rank, row in sorted(ranks.items())
            },
            "status": "complete" if complete and unique_ownership and covers_model else "unknown",
            "ownership_checks": {
                "every_ep_rank_observed": complete,
                "expert_ownership_is_unique": unique_ownership if complete else None,
                "all_model_experts_assigned": covers_model if complete else None,
            },
        })
    return {"observed_layer_count": len(layouts), "layers": layouts}


_REQUIRED_PHASES = frozenset(("prefill", "mixed", "decode"))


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
        value = state.get(field)
        if value:
            errors.append(f"run {field}: {value}")
    if "errors" in state:
        value = state["errors"]
        if isinstance(value, list):
            errors.extend(f"run errors: {item}" for item in value)
        else:
            errors.append(f"run errors must be a list: {value!r}")
    for field in ("cleanup_errors", "observer_errors", "observer_alignment_errors"):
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


def _manifest_errors(phase_manifest: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    phases = phase_manifest.get("phases", {})
    if not isinstance(phases, dict):
        return {}, ["phase manifest phases must be an object"]
    errors: list[str] = []
    if "run_status" in phase_manifest and phase_manifest.get("run_status") != "succeeded":
        errors.append(f"phase manifest run status is {phase_manifest.get('run_status')!r}")
    if "errors" in phase_manifest:
        top_level_errors = phase_manifest["errors"]
        if isinstance(top_level_errors, list):
            errors.extend(f"phase manifest error: {error}" for error in top_level_errors)
        else:
            errors.append(f"phase manifest errors must be a list: {top_level_errors!r}")
    missing = sorted(_REQUIRED_PHASES - set(phases))
    if missing:
        errors.append(f"missing routing phases: {missing}")
    unexpected = sorted(set(phases) - _REQUIRED_PHASES)
    if unexpected:
        errors.append(f"unexpected routing phases: {unexpected}")
    for phase, entry in phases.items():
        if not isinstance(entry, dict):
            errors.append(f"{phase} phase manifest entry must be an object")
            continue
        if "errors" not in entry:
            continue
        value = entry["errors"]
        if isinstance(value, list):
            errors.extend(f"{phase} phase manifest error: {item}" for item in value)
        else:
            errors.append(f"{phase} phase manifest errors must be a list: {value!r}")
    return phases, errors


def analyze_routing(
    records_dir: Path,
    phase_manifest_path: Path,
    model_config_path: Path,
    experiment_config_path: Path,
    expected_worker_ranks: int | None = None,
) -> dict[str, Any]:
    if expected_worker_ranks is not None and (
        type(expected_worker_ranks) is not int or expected_worker_ranks <= 0
    ):
        raise ValueError("expected_worker_ranks must be a positive integer")
    records, observer_errors = load_records(records_dir)
    phase_manifest = json.loads(phase_manifest_path.read_text(encoding="utf-8"))
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    experiment = json.loads(experiment_config_path.read_text(encoding="utf-8"))
    if not isinstance(phase_manifest, dict):
        raise ValueError("phase manifest must be a JSON object")
    expert_count = model_config.get("num_experts")
    top_k = model_config.get("num_experts_per_tok")
    if type(expert_count) is not int or type(top_k) is not int:
        raise ValueError("model config must contain integer num_experts and num_experts_per_tok")
    expected_layers = set(range(model_config["num_hidden_layers"]))
    compare_config = experiment["routing_comparison"]
    seed = compare_config["seed"]
    threshold = compare_config["max_total_variation_distance"]

    phase_manifest_phases, report_errors = _manifest_errors(phase_manifest)
    run_state, run_errors = _run_state_errors(phase_manifest_path.parent / "run.json")
    report_errors.extend(run_errors)
    report_errors.extend(
        f"observer error: {error.get('error', error) if isinstance(error, dict) else error}"
        for error in observer_errors
    )

    phases: dict[str, Any] = {}
    placement = _expert_placement(records, expert_count)
    for phase in phase_manifest_phases:
        phase_rows = [
            row for row in records
            if row.get("kind") == "route"
            and _phase_for(row.get("time_ns", -1), phase_manifest) == phase
        ]
        observed_global_ranks = sorted({
            row["global_rank"] for row in phase_rows
            if type(row.get("global_rank")) is int
        })
        required_global_ranks = (
            list(range(expected_worker_ranks))
            if expected_worker_ranks is not None else None
        )
        if required_global_ranks is not None and observed_global_ranks != required_global_ranks:
            report_errors.append(
                f"{phase} phase global rank coverage is {observed_global_ranks}, "
                f"expected {required_global_ranks}"
            )
        steps = []
        step_rows, unaligned_count = _step_rows(phase_rows)
        for step in step_rows:
            expert_counts: Counter[int] = Counter()
            per_layer_comparisons = []
            rank_loads: dict[int, Counter[int]] = defaultdict(Counter)
            expert_counts_by_rank: dict[int, Counter[int]] = defaultdict(Counter)
            ep_sizes: set[int] = set()
            layer_rank_sets: list[set[int]] = []
            layer_maps_complete: list[bool] = []
            route_matrices_equal: list[bool | None] = []
            for layer_id, layer_rows in sorted(step["layers"].items()):
                ranked_ids: dict[int, list[int]] = {}
                ranked_counts: dict[int, Counter[int]] = {}
                expert_maps: dict[int, set[int]] = {}
                input_tokens_by_ep_rank: dict[int, int] = {}
                for row in layer_rows:
                    rank = row["global_rank"]
                    ids = _valid_ids(row, expert_count)
                    ranked_ids[rank] = row.get("topk_ids")
                    ranked_counts[rank] = Counter(ids)
                    ep_rank = row.get("ep_rank")
                    ep_size = row.get("ep_size")
                    local_ids = row.get("local_expert_ids")
                    if type(ep_rank) is int and type(ep_size) is int and isinstance(local_ids, list):
                        ep_sizes.add(ep_size)
                        expert_counts_by_rank[ep_rank].update(ids)
                        expert_maps[ep_rank] = {item for item in local_ids if type(item) is int}
                        input_tokens = row.get("input_tokens")
                        if type(input_tokens) is int:
                            input_tokens_by_ep_rank[ep_rank] = input_tokens
                        rank_loads[ep_rank].update(
                            expert_id for expert_id in ids if expert_id in expert_maps[ep_rank]
                        )
                observed_ep_ranks = {
                    row.get("ep_rank") for row in layer_rows if type(row.get("ep_rank")) is int
                }
                layer_sizes = {
                    row.get("ep_size") for row in layer_rows if type(row.get("ep_size")) is int
                }
                if len(layer_sizes) == 1:
                    ep_size = next(iter(layer_sizes))
                    expected_ranks = set(range(ep_size))
                    layer_rank_sets.append(observed_ep_ranks & expected_ranks)
                    map_values = [expert for rank_map in expert_maps.values() for expert in rank_map]
                    layer_maps_complete.append(
                        set(expert_maps) == expected_ranks
                        and len(map_values) == len(set(map_values))
                        and set(map_values) == set(range(expert_count))
                    )
                    layer_is_complete = (
                        observed_ep_ranks == expected_ranks
                        and set(ranked_ids) == expected_ranks
                        and len(layer_rows) == len(expected_ranks)
                    )
                else:
                    layer_rank_sets.append(set())
                    layer_maps_complete.append(False)
                    layer_is_complete = False
                layer_maps_complete[-1] = layer_maps_complete[-1] and layer_is_complete
                route_matrices_equal.append(
                    len({json.dumps(value, separators=(",", ":")) for value in ranked_ids.values()}) == 1
                    if layer_is_complete and ranked_ids else None
                )
                if ranked_counts:
                    representative_rank = min(ranked_counts)
                    expert_counts.update(ranked_counts[representative_rank])
                    distances = [
                        compare_distribution(
                            dict(counts), expert_count=expert_count, seed=seed,
                            layer_id=layer_id, maximum_distance=threshold,
                        )["total_variation_distance"]
                        for counts in ranked_counts.values()
                    ]
                    per_layer_comparisons.append({
                        "layer_id": layer_id,
                        "route_matrices_equal_across_observed_ranks": route_matrices_equal[-1],
                        "router_input_tokens_by_ep_rank": {
                            str(rank): count for rank, count in sorted(input_tokens_by_ep_rank.items())
                        },
                        "router_input_token_count_equal_across_ep_ranks": (
                            layer_is_complete
                            and len(input_tokens_by_ep_rank) == next(iter(layer_sizes))
                            and len(set(input_tokens_by_ep_rank.values())) == 1
                            if len(layer_sizes) == 1 else None
                        ),
                        "rank_comparison_count": len(distances),
                        "mean_total_variation_distance": {
                            name: sum(row[name] for row in distances if row[name] is not None)
                            / sum(row[name] is not None for row in distances)
                            if any(row[name] is not None for row in distances) else None
                            for name in ("balanced", "random")
                        },
                    })
            rank_totals = {rank: sum(counts.values()) for rank, counts in rank_loads.items()}
            rank_imbalance = per_rank_imbalance(rank_totals) if rank_totals else None
            complete_ep_set = (
                set(step["layers"]) == expected_layers
                and bool(ep_sizes)
                and len(ep_sizes) == 1
                and bool(layer_rank_sets)
                and all(ranks == set(range(next(iter(ep_sizes)))) for ranks in layer_rank_sets)
                and all(layer_maps_complete)
            )
            route_matrices_complete = bool(route_matrices_equal) and all(
                value is not None for value in route_matrices_equal
            )
            route_matrices_match = route_matrices_complete and all(route_matrices_equal)
            if per_layer_comparisons:
                mean_distances = {
                    name: (
                        sum(values) / len(values)
                        if (values := [
                            row["mean_total_variation_distance"][name]
                            for row in per_layer_comparisons
                            if row["mean_total_variation_distance"][name] is not None
                        ])
                        else None
                    )
                    for name in ("balanced", "random")
                }
                known_means = {
                    name: value for name, value in mean_distances.items()
                    if value is not None
                }
                if known_means:
                    minimum = min(known_means.values())
                    closer_values = [
                        name for name, value in known_means.items()
                        if abs(value - minimum) < 1e-12
                    ]
                    closer = closer_values[0] if len(closer_values) == 1 else "tie"
                    distribution_status = (
                        "match" if minimum <= threshold else "mismatch"
                    ) if complete_ep_set else "unknown: incomplete EP rank or expert-map coverage"
                else:
                    closer = None
                    distribution_status = "unknown"
            else:
                mean_distances = {"balanced": None, "random": None}
                closer = None
                distribution_status = "unknown"
            logical_counts_known = complete_ep_set and route_matrices_match
            steps.append({
                "step_index": step["step_index"],
                "observed_call_ordinal": step["observed_call_ordinal"],
                "missing_layer_ids": sorted(expected_layers - set(step["layers"])),
                "routed_assignments": sum(expert_counts.values()) if logical_counts_known else None,
                "expert_counts": (
                    {str(key): expert_counts[key] for key in sorted(expert_counts)}
                    if logical_counts_known else None
                ),
                "expert_counts_status": "known: identical route matrices observed across every EP rank" if logical_counts_known else "unknown: route matrices or rank coverage are incomplete",
                "expert_counts_by_ep_rank": {
                    str(rank): {str(expert): counts[expert] for expert in sorted(counts)}
                    for rank, counts in sorted(expert_counts_by_rank.items())
                },
                "ep_sizes_observed": sorted(ep_sizes),
                "per_ep_rank_loads": {str(rank): rank_totals[rank] for rank in sorted(rank_totals)},
                "per_rank_imbalance_max_over_mean": rank_imbalance,
                "per_rank_imbalance_status": "known" if complete_ep_set and rank_imbalance is not None else "unknown: complete rank coverage and expert maps were not observed",
                "route_matrices_equal_across_ep_ranks": route_matrices_match if route_matrices_complete else None,
                "frontier_distribution_comparison": {
                    "closer_distribution": closer if complete_ep_set else None,
                    "status": distribution_status,
                    "maximum_total_variation_distance": threshold,
                    "mean_total_variation_distance": mean_distances,
                    "layer_comparisons": per_layer_comparisons,
                    "implementation": "frontier.moe_ep_workload.generate_moe_routing_ratios",
                },
            })
        phase_manifest_entry = phase_manifest_phases.get(phase, {})
        phase_errors = phase_manifest_entry.get("errors", []) if isinstance(phase_manifest_entry, dict) else []
        if not isinstance(phase_errors, list):
            phase_errors = [f"invalid phase errors value: {phase_errors!r}"]
        global_rank_coverage_complete = (
            required_global_ranks is None
            or observed_global_ranks == required_global_ranks
        )
        phase_status = "complete" if (
            steps
            and not unaligned_count
            and not phase_errors
            and global_rank_coverage_complete
            and all(step["expert_counts"] is not None for step in steps)
        ) else "incomplete"
        if unaligned_count:
            report_errors.append(f"{phase} phase has {unaligned_count} unaligned route records")
        if phase_status != "complete":
            report_errors.append(f"{phase} routing phase is incomplete")
        phases[phase] = {
            "route_call_count": len(phase_rows),
            "unaligned_route_call_count": unaligned_count,
            "observed_global_ranks": observed_global_ranks,
            "required_global_ranks": required_global_ranks,
            "global_rank_coverage_status": (
                "known" if global_rank_coverage_complete
                else "incomplete"
            ),
            "step_alignment_basis": "absolute observed per-rank, per-layer call ordinal recorded before phase filtering; not an engine step ID",
            "status": phase_status,
            "errors": list(phase_errors),
            "step_count": len(steps),
            "steps": steps,
        }
    complete_required_phases = all(
        phases.get(phase, {}).get("status") == "complete" for phase in _REQUIRED_PHASES
    )
    status = "complete" if complete_required_phases and not report_errors else "incomplete"
    return {
        "schema_version": 1,
        "status": status,
        "errors": sorted(set(report_errors)),
        "required_phases": sorted(_REQUIRED_PHASES),
        "expected_worker_ranks": expected_worker_ranks,
        "run_state": run_state,
        "observer": "vllm.model_executor.layers.fused_moe.router.fused_moe_router.FusedMoERouter.select_experts",
        "observation_mode": "diagnostic run with --enforce-eager; selected IDs copied after routing without mutation",
        "model": {"expert_count": expert_count, "top_k": top_k},
        "expert_placement": placement,
        "router_input_scope": "The observer records each rank's router input token count and selected expert IDs. Equal route matrices across every EP rank are direct route evidence; the observer does not copy hidden-state tensors to prove token identity.",
        "observer_errors": observer_errors,
        "phases": phases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="compare observed route loads with Frontier distributions")
    analyze.add_argument("--records", required=True, type=Path)
    analyze.add_argument("--phase-manifest", required=True, type=Path)
    analyze.add_argument("--model-config", required=True, type=Path)
    analyze.add_argument("--experiment-config", required=True, type=Path)
    analyze.add_argument("--expected-worker-ranks", type=int)
    analyze.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = analyze_routing(
            args.records,
            args.phase_manifest,
            args.model_config,
            args.experiment_config,
            expected_worker_ranks=args.expected_worker_ranks,
        )
        rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"routing analysis failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

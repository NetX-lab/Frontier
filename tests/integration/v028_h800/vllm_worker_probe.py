"""Capture live vLLM worker model and compilation configuration after load."""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any


TARGET_MODULE = "vllm.v1.worker.gpu_worker"
RECEIPT_ENV = "T01_LM_HEAD_RECEIPT_DIR"


def _read_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _model_from_worker(worker: Any) -> Any:
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        raise RuntimeError("vLLM worker has no model_runner after load_model")
    get_model = getattr(runner, "get_model", None)
    model = get_model() if callable(get_model) else getattr(runner, "model", None)
    if model is None:
        raise RuntimeError("vLLM model_runner returned no loaded model")
    return model


def _find_lm_head(model: Any) -> Any:
    pending = [model]
    visited: set[int] = set()
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        lm_head = getattr(current, "lm_head", None)
        if lm_head is not None:
            return lm_head
        for name in ("module", "model", "language_model"):
            child = getattr(current, name, None)
            if child is not None and child is not current:
                pending.append(child)
    raise RuntimeError(f"Loaded model {type(model).__name__} has no lm_head module")


def _optional_int_attribute(value: Any, name: str) -> int | None:
    return _read_int(getattr(value, name, None))


def collect_worker_evidence(worker: Any, parallel_state: Any) -> dict[str, Any]:
    """Read the loaded LM-head tensor and resolved vLLM settings from live objects."""
    model = _model_from_worker(worker)
    lm_head = _find_lm_head(model)
    weight = getattr(lm_head, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape is None:
        raise RuntimeError("Loaded vLLM lm_head has no weight tensor shape")
    weight_shape = [_read_int(dimension) for dimension in shape]
    if len(weight_shape) != 2 or any(dimension is None or dimension <= 0 for dimension in weight_shape):
        raise RuntimeError(f"Loaded vLLM lm_head weight has an invalid shape: {weight_shape}")

    vllm_config = getattr(worker, "vllm_config", None)
    if vllm_config is None:
        raise RuntimeError("vLLM worker has no vllm_config")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    configured_tp_size = _read_int(getattr(parallel_config, "tensor_parallel_size", None))
    if configured_tp_size is None:
        raise RuntimeError("vLLM parallel_config has no tensor_parallel_size")

    observed_tp_size = _read_int(parallel_state.get_tensor_model_parallel_world_size())
    observed_tp_rank = _read_int(parallel_state.get_tensor_model_parallel_rank())
    if observed_tp_size is None or observed_tp_rank is None:
        raise RuntimeError("vLLM tensor-parallel state did not expose a valid rank and world size")

    compilation_config = getattr(vllm_config, "compilation_config", None)
    pass_config = getattr(compilation_config, "pass_config", None)
    fusion_value = getattr(pass_config, "fuse_allreduce_rms", None)
    if not isinstance(fusion_value, bool):
        fusion_value = None

    return {
        "schema_version": 1,
        "evidence_source": "live vLLM worker objects after Worker.load_model",
        "observed": {
            "lm_head_weight_shape_per_shard": weight_shape,
            "tensor_parallel_rank": observed_tp_rank,
            "tensor_parallel_world_size": observed_tp_size,
            "fuse_allreduce_rms": fusion_value,
        },
        "raw_evidence": {
            "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "lm_head_class": f"{type(lm_head).__module__}.{type(lm_head).__qualname__}",
            "lm_head_module_attributes": {
                "num_embeddings": _optional_int_attribute(lm_head, "num_embeddings"),
                "num_embeddings_padded": _optional_int_attribute(lm_head, "num_embeddings_padded"),
                "num_embeddings_per_partition": _optional_int_attribute(
                    lm_head, "num_embeddings_per_partition"
                ),
                "org_vocab_size": _optional_int_attribute(lm_head, "org_vocab_size"),
                "org_vocab_size_padded": _optional_int_attribute(lm_head, "org_vocab_size_padded"),
                "module_tp_size": _optional_int_attribute(lm_head, "tp_size"),
                "module_tp_rank": _optional_int_attribute(lm_head, "tp_rank"),
            },
            "worker_rank": _read_int(getattr(worker, "rank", None)),
            "worker_local_rank": _read_int(getattr(worker, "local_rank", None)),
            "configured_tensor_parallel_size": configured_tp_size,
            "resolved_pass_config_fuse_allreduce_rms": fusion_value,
        },
    }


def validate_lm_head_receipts(
    receipts: list[dict[str, Any]], expected_vocab_size: int, expected_tp_size: int
) -> dict[str, Any]:
    """Check observed shard shapes against the separately bound Frontier config."""
    errors: list[str] = []
    shards: dict[int, dict[str, Any]] = {}
    fusion_values: set[bool] = set()

    for index, receipt in enumerate(receipts):
        observed = receipt.get("observed") or {}
        raw = receipt.get("raw_evidence") or {}
        tp_size = observed.get("tensor_parallel_world_size")
        tp_rank = observed.get("tensor_parallel_rank")
        shape = observed.get("lm_head_weight_shape_per_shard")
        if receipt.get("evidence_source") != "live vLLM worker objects after Worker.load_model":
            errors.append(f"receipt {index} is not labeled as live worker-object evidence")
        if tp_size != expected_tp_size:
            errors.append(f"receipt {index} observed TP size {tp_size}, expected {expected_tp_size}")
        if not isinstance(tp_rank, int) or not 0 <= tp_rank < expected_tp_size:
            errors.append(f"receipt {index} has invalid tensor-parallel rank {tp_rank}")
            continue
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(not isinstance(dimension, int) or dimension <= 0 for dimension in shape)
        ):
            errors.append(f"receipt {index} has no valid observed per-shard weight shape")
            continue

        attributes = raw.get("lm_head_module_attributes") or {}
        partition_rows = attributes.get("num_embeddings_per_partition")
        if partition_rows is not None and partition_rows != shape[0]:
            errors.append(
                f"receipt {index} module partition rows {partition_rows} disagree with observed weight shape {shape}"
            )
        original_vocab = attributes.get("org_vocab_size")
        if original_vocab is not None and original_vocab != expected_vocab_size:
            errors.append(
                f"receipt {index} live lm_head org_vocab_size {original_vocab} disagrees with "
                f"bound config vocabulary {expected_vocab_size}"
            )
        padded_vocab_size = shape[0] * expected_tp_size
        if padded_vocab_size < expected_vocab_size:
            errors.append(
                f"receipt {index} observed padded vocabulary {padded_vocab_size} is smaller than "
                f"bound config vocabulary {expected_vocab_size}"
            )
        shard = {
            "tensor_parallel_rank": tp_rank,
            "weight_shape_per_shard": shape,
            "padded_vocabulary_size": padded_vocab_size,
            "bound_unpadded_vocabulary_size": expected_vocab_size,
        }
        previous = shards.get(tp_rank)
        if previous is not None and previous != shard:
            errors.append(f"duplicate receipts for TP rank {tp_rank} disagree")
        shards[tp_rank] = shard

        fusion = observed.get("fuse_allreduce_rms")
        if isinstance(fusion, bool):
            fusion_values.add(fusion)
        else:
            errors.append(f"receipt {index} has no resolved boolean fuse_allreduce_rms value")
        if raw.get("configured_tensor_parallel_size") != expected_tp_size:
            errors.append(
                f"receipt {index} vLLM config TP size {raw.get('configured_tensor_parallel_size')} "
                f"does not equal expected {expected_tp_size}"
            )

    missing_ranks = sorted(set(range(expected_tp_size)) - set(shards))
    if missing_ranks:
        errors.append(f"LM-head evidence is missing TP ranks: {missing_ranks}")
    observed_padded_sizes = {shard["padded_vocabulary_size"] for shard in shards.values()}
    if len(observed_padded_sizes) > 1:
        errors.append(f"TP shards disagree on padded vocabulary sizes: {sorted(observed_padded_sizes)}")
    if len(fusion_values) > 1:
        errors.append(f"TP ranks disagree on fuse_allreduce_rms: {sorted(fusion_values)}")

    padded_vocab_size = next(iter(observed_padded_sizes), None)
    return {
        "status": "verified" if not errors else "failed",
        "errors": errors,
        "tensor_parallel_size": expected_tp_size,
        "bound_unpadded_vocabulary_size": expected_vocab_size,
        "observed_padded_vocabulary_size": padded_vocab_size,
        "observed_vocabulary_padding": (
            padded_vocab_size - expected_vocab_size if padded_vocab_size is not None else None
        ),
        "padding_interpretation": (
            "The unpadded vocabulary is bound from the checked-in config; the padded vocabulary "
            "is derived from each observed vocab-parallel shard row count multiplied by observed TP size."
        ),
        "observed_fuse_allreduce_rms": next(iter(fusion_values)) if len(fusion_values) == 1 else None,
        "shards": [shards[rank] for rank in sorted(shards)],
    }


def write_receipt(worker: Any) -> Path | None:
    receipt_directory = os.environ.get(RECEIPT_ENV)
    if not receipt_directory:
        return None
    from vllm.distributed import parallel_state

    receipt = collect_worker_evidence(worker, parallel_state)
    directory = Path(receipt_directory)
    directory.mkdir(parents=True, exist_ok=True)
    rank = receipt["observed"]["tensor_parallel_rank"]
    destination = directory / f"tp-{rank}-pid-{os.getpid()}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, destination)
    return destination


def collect_initialization_evidence(worker: Any, kv_cache_config: Any, parallel_state: Any) -> dict[str, Any]:
    """Read resolved scheduling and allocated KV geometry after initialization."""
    return {
        "schema_version": 1,
        "evidence_source": "live vLLM worker objects after Worker.initialize_from_config",
        "tensor_parallel_rank": parallel_state.get_tensor_model_parallel_rank(),
        "tensor_parallel_world_size": parallel_state.get_tensor_model_parallel_world_size(),
        "async_scheduling": worker.vllm_config.scheduler_config.async_scheduling,
        "num_gpu_blocks": kv_cache_config.num_blocks,
        "cache_groups": [
            {"block_size": group.kv_cache_spec.block_size,
             "layer_names": list(group.layer_names)}
            for group in kv_cache_config.kv_cache_groups
        ],
    }


def write_initialization_receipt(worker: Any, kv_cache_config: Any) -> None:
    from vllm.distributed import parallel_state

    receipt = collect_initialization_evidence(worker, kv_cache_config, parallel_state)
    directory = Path(os.environ[RECEIPT_ENV])
    directory.mkdir(parents=True, exist_ok=True)
    rank = receipt["tensor_parallel_rank"]
    destination = directory / f"initialized-tp-{rank}-pid-{os.getpid()}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temporary, destination)


def validate_initialization_receipts(receipts: list[dict[str, Any]], expected_tp_size: int) -> dict[str, Any]:
    errors = []
    ranks = {}
    for receipt in receipts:
        rank = receipt.get("tensor_parallel_rank")
        if (receipt.get("evidence_source") != "live vLLM worker objects after Worker.initialize_from_config"
                or receipt.get("tensor_parallel_world_size") != expected_tp_size
                or type(rank) is not int or not 0 <= rank < expected_tp_size):
            errors.append("Invalid native initialization source or TP identity")
            continue
        if (type(receipt.get("async_scheduling")) is not bool
                or type(receipt.get("num_gpu_blocks")) is not int
                or receipt["num_gpu_blocks"] <= 0):
            errors.append(f"Rank {rank} lacks observed scheduling or positive KV block count")
        groups = receipt.get("cache_groups")
        if (not groups or any(type(group.get("block_size")) is not int
                              or group["block_size"] <= 0 or not group.get("layer_names")
                              for group in groups)):
            errors.append(f"Rank {rank} lacks observed KV group geometry")
        if rank in ranks:
            errors.append(f"Duplicate initialization receipt for TP rank {rank}")
        ranks[rank] = receipt
    missing = sorted(set(range(expected_tp_size)) - set(ranks))
    if missing:
        errors.append(f"Initialization evidence is missing TP ranks: {missing}")
    if len({receipt.get("async_scheduling") for receipt in ranks.values()}) > 1:
        errors.append("TP ranks disagree on resolved async scheduling")
    geometries = {json.dumps({"num_gpu_blocks": receipt.get("num_gpu_blocks"),
                              "cache_groups": receipt.get("cache_groups")}, sort_keys=True)
                  for receipt in ranks.values()}
    if len(geometries) > 1:
        errors.append("TP ranks disagree on allocated KV geometry")
    return {"status": "failed" if errors else "verified", "errors": errors,
            "ranks": [ranks[rank] for rank in sorted(ranks)]}


class _WorkerProbeLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader: Any):
        self.wrapped_loader = wrapped_loader

    def create_module(self, spec: Any) -> Any:
        create_module = getattr(self.wrapped_loader, "create_module", None)
        return create_module(spec) if create_module else None

    def exec_module(self, module: Any) -> None:
        self.wrapped_loader.exec_module(module)
        worker_class = getattr(module, "Worker", None)
        if worker_class is None or getattr(worker_class, "_t01_probe_installed", False):
            return
        original_load_model = worker_class.load_model

        @functools.wraps(original_load_model)
        def load_model_with_probe(worker: Any, *args: Any, **kwargs: Any) -> Any:
            result = original_load_model(worker, *args, **kwargs)
            if os.environ.get(RECEIPT_ENV):
                try:
                    write_receipt(worker)
                except Exception:
                    print(
                        "T01_VLLM_WORKER_PROBE_ERROR "
                        + traceback.format_exc().replace("\n", " | "),
                        flush=True,
                    )
            return result

        original_initialize = worker_class.initialize_from_config

        @functools.wraps(original_initialize)
        def initialize_with_probe(worker: Any, kv_cache_config: Any) -> Any:
            result = original_initialize(worker, kv_cache_config)
            if os.environ.get(RECEIPT_ENV):
                try:
                    write_initialization_receipt(worker, kv_cache_config)
                except Exception:
                    print("T01_VLLM_INITIALIZATION_PROBE_ERROR "
                          + traceback.format_exc().replace("\n", " | "), flush=True)
            return result

        worker_class.initialize_from_config = initialize_with_probe
        worker_class.load_model = load_model_with_probe
        worker_class._t01_probe_installed = True
        print("T01_VLLM_WORKER_PROBE_INSTALLED", flush=True)


class _WorkerProbeFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != TARGET_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _WorkerProbeLoader(spec.loader)
        return spec


def install_worker_probe() -> bool:
    if not os.environ.get(RECEIPT_ENV):
        return False
    if any(isinstance(finder, _WorkerProbeFinder) for finder in sys.meta_path):
        return True
    sys.meta_path.insert(0, _WorkerProbeFinder())
    return True

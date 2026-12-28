"""Runtime reflection of frontier.config.flat_dataclass merged with ui_hints.yaml."""

from __future__ import annotations

from dataclasses import MISSING, fields
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import yaml

_HINTS_PATH = Path(__file__).resolve().parent / "ui_hints.yaml"


def _json_safe_default(val: Any) -> Any:
    if val is MISSING or val is None:
        return None
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, tuple)):
        return [_json_safe_default(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_safe_default(v) for k, v in val.items()}
    return str(val)


def _describe_type(annotation: Any) -> tuple[str, list[Any] | None, str | None, str | None]:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _describe_type(non_none[0])
        return "string", None, None, None

    if origin is Literal:
        return "string", list(args), None, None

    if origin in (list, tuple, set):
        item_type = None
        if args:
            inner_type, _, _, _ = _describe_type(args[0])
            item_type = inner_type
        return "array", None, item_type, None

    if origin is dict:
        value_type = None
        if len(args) >= 2:
            inner_type, _, _, _ = _describe_type(args[1])
            value_type = inner_type
        return "object", None, None, value_type

    if annotation is bool or annotation == "bool":
        return "boolean", None, None, None
    if annotation is int or annotation == "int":
        return "integer", None, None, None
    if annotation is float or annotation == "float":
        return "number", None, None, None
    if annotation is str or annotation == "str":
        return "string", None, None, None

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return "string", [e.value for e in annotation], None, None

    return "string", None, None, None


def _humanize(name: str) -> str:
    return name.replace("_", " ").title()


@lru_cache(maxsize=1)
def get_studio_schema() -> dict[str, Any]:
    """Reflect all flat_dataclass fields from SimulationConfig and attach ui_hints groups."""
    from frontier.config import SimulationConfig
    from frontier.config.execution_time_predictor_config import BaseExecutionTimePredictorConfig
    from frontier.config.flat_dataclass import create_flat_dataclass
    from frontier.config.kv_cache_transfer_config import BaseKVCacheTransferConfig
    from frontier.config.vllm_versions import setting_values
    from frontier.types import CCBackendType, ClusterSchedulerType, DeviceSKUType

    cc_backend_choices = [
        backend.name.lower()
        for backend in CCBackendType
        if backend is not CCBackendType.AICONFIGURATOR
    ]
    device_sku_choices = [sku.name.lower() for sku in DeviceSKUType]
    decode_cuda_graph_choices = list(setting_values("decode_cuda_graph_mode"))
    kv_connector_choices = list(setting_values("kv_connector"))
    predictor_choices = [
        cls.get_type().name.lower()
        for cls in BaseExecutionTimePredictorConfig.__subclasses__()
    ]
    kv_transfer_choices = [
        cls.get_type().name.lower()
        for cls in BaseKVCacheTransferConfig.__subclasses__()
    ]

    hints = yaml.safe_load(_HINTS_PATH.read_text(encoding="utf-8")) or {}
    groups = hints.get("groups") or []
    overrides = hints.get("field_overrides") or {}

    core_field_to_group: dict[str, str] = {}
    for g in groups:
        for fname in g.get("fields") or []:
            core_field_to_group[fname] = g["id"]

    flat_cls = create_flat_dataclass(SimulationConfig)
    field_map: dict[str, dict[str, Any]] = {}

    for f in fields(flat_cls):
        if f.default is not MISSING:
            raw_default = f.default
            if callable(raw_default):
                try:
                    raw_default = raw_default()
                except Exception:
                    raw_default = None
            default_val = _json_safe_default(raw_default)
        elif f.default_factory is not MISSING:
            try:
                default_val = _json_safe_default(f.default_factory())
            except Exception:
                default_val = None
        else:
            default_val = None

        json_type, choices, item_type, value_type = _describe_type(f.type)
        # Infer boolean/number from default value when PEP 563 left string annotations
        if json_type == "string" and isinstance(default_val, bool):
            json_type = "boolean"
        elif json_type == "string" and isinstance(default_val, int):
            json_type = "integer"
        elif json_type == "string" and isinstance(default_val, float):
            json_type = "number"

        ov = overrides.get(f.name) or {}
        if core_field_to_group.get(f.name) == "topology" and "_replica_config_" in f.name:
            role, suffix = f.name.removeprefix("cluster_config_").split("_replica_config_", 1)
            base = overrides[f"replica_config_{suffix}"]
            label = base["label"]
            if role == "decode_ffn" and suffix == "moe_tensor_parallel_size":
                label = "TP"
            role_label = overrides[f"cluster_config_{role}_cluster_num_replicas"]["label"].removesuffix(" Replicas")
            ov = {**base, "label": f"{role_label} {label}"}
        if f.name == "cluster_scheduler_config_type":
            choices = [scheduler.name.lower() for scheduler in ClusterSchedulerType]
        elif f.name == "cc_backend_config_type" or f.name.endswith("_cc_backend_config_type"):
            choices = list(cc_backend_choices)
        elif f.name == "replica_config_device" or f.name.endswith("_replica_config_device"):
            choices = list(device_sku_choices)
        elif f.name == "decode_cuda_graph_mode":
            choices = list(decode_cuda_graph_choices)
        elif f.name == "execution_time_predictor_config_type":
            choices = list(predictor_choices)
        elif f.name == "kv_cache_transfer_config_type":
            choices = list(kv_transfer_choices)
        elif f.name == "measured_kv_cache_transfer_config_kv_connector":
            choices = ["nixl"]
        elif f.name.endswith("_kv_cache_transfer_config_kv_connector"):
            choices = list(kv_connector_choices)
        if ov.get("choices"):
            choices = list(ov["choices"])

        entry: dict[str, Any] = {
            "name": f.name,
            "label": ov.get("label") or _humanize(f.name),
            "cli_flag": f"--{f.name}",
            "type": json_type,
            "default": default_val,
            "choices": choices,
            "group": core_field_to_group.get(f.name, "advanced"),
            "is_core": f.name in core_field_to_group,
        }
        if item_type is not None:
            entry["item_type"] = item_type
        if value_type is not None:
            entry["value_type"] = value_type
        field_map[f.name] = entry

    return {
        "total_fields": len(field_map),
        "groups": groups,
        "fields": field_map,
    }

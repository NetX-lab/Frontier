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


def _describe_type(annotation: Any) -> tuple[str, list[Any] | None]:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _describe_type(non_none[0])
        return "string", None

    if origin is Literal:
        return "string", list(args)

    if origin in (list, tuple, set):
        return "array", None

    if origin is dict:
        return "object", None

    if annotation is bool or annotation == "bool":
        return "boolean", None
    if annotation is int or annotation == "int":
        return "integer", None
    if annotation is float or annotation == "float":
        return "number", None
    if annotation is str or annotation == "str":
        return "string", None

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return "string", [e.value for e in annotation]

    return "string", None


def _humanize(name: str) -> str:
    return name.replace("_", " ").title()


@lru_cache(maxsize=1)
def get_studio_schema() -> dict[str, Any]:
    """Reflect all flat_dataclass fields from SimulationConfig and attach ui_hints groups."""
    from frontier.config import SimulationConfig
    from frontier.types import ClusterSchedulerType
    from frontier.config.flat_dataclass import create_flat_dataclass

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
            default_val = _json_safe_default(f.default)
        elif f.default_factory is not MISSING:
            try:
                default_val = _json_safe_default(f.default_factory())
            except Exception:
                default_val = None
        else:
            default_val = None

        json_type, choices = _describe_type(f.type)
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
        if ov.get("choices"):
            choices = list(ov["choices"])

        field_map[f.name] = {
            "name": f.name,
            "label": ov.get("label") or _humanize(f.name),
            "cli_flag": f"--{f.name}",
            "type": json_type,
            "default": default_val,
            "choices": choices,
            "group": core_field_to_group.get(f.name, "advanced"),
            "is_core": f.name in core_field_to_group,
        }

    return {
        "total_fields": len(field_map),
        "groups": groups,
        "fields": field_map,
    }

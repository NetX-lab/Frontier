import json
import typing
from argparse import (
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    ArgumentTypeError,
    BooleanOptionalAction,
)
from collections import defaultdict, deque
from dataclasses import MISSING, fields, make_dataclass
from typing import Any, get_args

from frontier.config.base_poly_config import BasePolyConfig
from frontier.config.utils import (
    get_all_subclasses,
    get_inner_type,
    is_bool,
    is_composed_of_primitives,
    is_dict,
    is_list,
    is_optional,
    is_primitive_type,
    is_subclass,
    to_snake_case,
)


def _resolve_string_annotation(annotation: str, dataclass_cls: Any) -> Any:
    """
    Resolve a string type annotation to the actual type.
    
    This is needed when using `from __future__ import annotations` which
    causes all annotations to be stored as strings (PEP 563).
    
    Args:
        annotation: The string annotation to resolve
        dataclass_cls: The dataclass class containing the annotation
        
    Returns:
        The resolved type, or the original string if resolution fails
    """
    if not isinstance(annotation, str):
        return annotation
    
    # Special handling for CC Backend config classes to avoid circular imports
    # These classes are defined in frontier.cc_backend.cc_backend_config but
    # referenced in frontier.config.config, which creates a circular import.
    cc_backend_config_classes = {
        'BaseCCBackendConfig',
        'VidurCCBackendConfig', 
        'AnalyticalCCBackendConfig',
        'CollectiveSimCCBackendConfig',
        'AstraSimAnalyticalCCBackendConfig',
    }
    if annotation in cc_backend_config_classes:
        try:
            from frontier.cc_backend.cc_backend_config import (
                BaseCCBackendConfig,
                VidurCCBackendConfig,
                AnalyticalCCBackendConfig,
                CollectiveSimCCBackendConfig,
                AstraSimAnalyticalCCBackendConfig,
            )
            return {
                'BaseCCBackendConfig': BaseCCBackendConfig,
                'VidurCCBackendConfig': VidurCCBackendConfig,
                'AnalyticalCCBackendConfig': AnalyticalCCBackendConfig,
                'CollectiveSimCCBackendConfig': CollectiveSimCCBackendConfig,
                'AstraSimAnalyticalCCBackendConfig': AstraSimAnalyticalCCBackendConfig,
            }[annotation]
        except ImportError:
            pass
    
    # Try to get type hints which will resolve forward references
    try:
        # Get the module where the dataclass is defined
        module = dataclass_cls.__module__
        import sys
        module_obj = sys.modules.get(module)
        if module_obj:
            globalns = getattr(module_obj, '__dict__', {})
            # Try to evaluate the annotation in the module's namespace
            try:
                return eval(annotation, globalns)
            except (NameError, SyntaxError):
                pass
    except Exception:
        pass
    
    # If we can't resolve it, return the original string
    return annotation


def topological_sort(dataclass_dependencies: dict) -> list:
    in_degree = defaultdict(int)
    for cls, dependencies in dataclass_dependencies.items():
        for dep in dependencies:
            in_degree[dep] += 1

    zero_in_degree_classes = deque(
        [cls for cls in dataclass_dependencies if in_degree[cls] == 0]
    )
    sorted_classes = []

    while zero_in_degree_classes:
        cls = zero_in_degree_classes.popleft()
        sorted_classes.append(cls)
        for dep in dataclass_dependencies[cls]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                zero_in_degree_classes.append(dep)

    return sorted_classes


def reconstruct_original_dataclass(self) -> Any:
    """
    This function is dynamically mapped to FlatClass as an instance method.
    """
    sorted_classes = topological_sort(self.dataclass_dependencies)
    instances = {}

    for _cls in reversed(sorted_classes):
        args = {}

        for prefixed_field_name, original_field_name, field_type in self.dataclass_args[
            _cls
        ]:
            if is_subclass(field_type, BasePolyConfig):
                config_type = getattr(self, f"{original_field_name}_type")
                # find all subclasses of field_type and check which one matches the config_type
                config_type_matched = False
                for subclass in get_all_subclasses(field_type):
                    if str(subclass.get_type()) == config_type:
                        config_type_matched = True
                        args[original_field_name] = instances[subclass]
                        break
                assert (
                    config_type_matched
                ), f"Invalid type {config_type} for {prefixed_field_name}_type. Valid types: {[str(subclass.get_type()) for subclass in get_all_subclasses(field_type)]}"
            elif hasattr(field_type, "__dataclass_fields__"):
                args[original_field_name] = instances[field_type]
            else:
                value = getattr(self, prefixed_field_name)
                if callable(value):
                    # to handle default factory values
                    value = value()
                args[original_field_name] = value

        instances[_cls] = _cls(**args)

    return instances[sorted_classes[0]]


def _parse_cli_bool(raw: str) -> bool:
    normalized = str(raw).strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ArgumentTypeError(f"Expected boolean value (true/false), got {raw!r}")


@classmethod
def create_from_cli_args(cls) -> Any:
    """
    This function is dynamically mapped to FlatClass as a class method.
    """
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)

    for field in fields(cls):
        nargs = None
        action = None
        field_type = field.type
        help_text = cls.metadata_mapping[field.name].get("help", None)

        if is_list(field.type):
            assert is_composed_of_primitives(field.type)
            field_type = get_args(field.type)[0]
            if is_primitive_type(field_type):
                nargs = "+"
                if is_bool(field_type):
                    field_type = _parse_cli_bool
            else:
                field_type = json.loads
        elif is_dict(field.type):
            assert is_composed_of_primitives(field.type)
            field_type = json.loads
        elif is_bool(field.type):
            action = BooleanOptionalAction

        arg_params = {
            "action": action,
            "help": help_text,
        }
        if action is None:
            arg_params["type"] = field_type

        # handle cases with default and default factory args
        if field.default is not MISSING:
            value = field.default
            if callable(value):
                value = value()
            arg_params["default"] = value
        elif field.default_factory is not MISSING:
            arg_params["default"] = field.default_factory()
        else:
            arg_params["required"] = True

        if nargs:
            arg_params["nargs"] = nargs
        parser.add_argument(f"--{field.name}", **arg_params)

    args = parser.parse_args()

    return cls(**vars(args))


def create_flat_dataclass(input_dataclass: Any) -> Any:
    """
    Creates a new FlatClass type by recursively flattening the input dataclass.
    This allows for easy parsing of command line arguments along with storing/loading the configuration to/from a file.
    """
    meta_fields_with_defaults = []
    meta_fields_without_defaults = []
    processed_classes = set()
    dataclass_args = defaultdict(list)
    dataclass_dependencies = defaultdict(set)
    metadata_mapping = {}

    def process_dataclass(_input_dataclass, prefix=""):
        if _input_dataclass in processed_classes:
            return

        processed_classes.add(_input_dataclass)

        for field in fields(_input_dataclass):
            if field.metadata.get("include_in_cli", True) is False:
                continue

            prefixed_name = f"{prefix}{field.name}"

            # Resolve string annotations to actual types (needed for PEP 563)
            raw_field_type = field.type
            if isinstance(raw_field_type, str):
                raw_field_type = _resolve_string_annotation(raw_field_type, _input_dataclass)

            if is_optional(raw_field_type):
                field_type = get_inner_type(raw_field_type)
            else:
                field_type = raw_field_type

            # Resolve string annotations again after unwrapping Optional
            if isinstance(field_type, str):
                field_type = _resolve_string_annotation(field_type, _input_dataclass)

            # # if field is a BasePolyConfig, add a type argument and process it as a dataclass
            if is_subclass(field_type, BasePolyConfig):
                dataclass_args[_input_dataclass].append(
                    (field.name, field.name, field_type)
                )

                type_field_name = f"{field.name}_type"
                default_value = str(field.default_factory().get_type())
                meta_fields_with_defaults.append(
                    (type_field_name, type(default_value), default_value)
                )
                metadata_mapping[type_field_name] = field.metadata

                assert hasattr(field_type, "__dataclass_fields__")
                for subclass in get_all_subclasses(field_type):
                    if getattr(subclass, "__include_in_cli__", True) is False:
                        continue
                    dataclass_dependencies[_input_dataclass].add(subclass)
                    process_dataclass(subclass, f"{to_snake_case(subclass.__name__)}_")
                continue

            # if field is a dataclass, recursively process it
            if hasattr(field_type, "__dataclass_fields__"):
                dataclass_dependencies[_input_dataclass].add(field_type)
                dataclass_args[_input_dataclass].append(
                    (field.name, field.name, field_type)
                )
                process_dataclass(field_type, f"{to_snake_case(field_type.__name__)}_")
                continue

            field_default = field.default if field.default is not MISSING else MISSING
            field_default_factory = (
                field.default_factory
                if field.default_factory is not MISSING
                else MISSING
            )

            if field_default is not MISSING:
                meta_fields_with_defaults.append(
                    (prefixed_name, field_type, field_default)
                )
            elif field_default_factory is not MISSING:
                meta_fields_with_defaults.append(
                    (prefixed_name, field_type, field_default_factory)
                )
            else:
                meta_fields_without_defaults.append((prefixed_name, field_type))

            dataclass_args[_input_dataclass].append(
                (prefixed_name, field.name, field_type)
            )
            metadata_mapping[prefixed_name] = field.metadata

    process_dataclass(input_dataclass)

    meta_fields = meta_fields_without_defaults + meta_fields_with_defaults
    FlatClass = make_dataclass("FlatClass", meta_fields)

    # Metadata fields
    FlatClass.dataclass_args = dataclass_args
    FlatClass.dataclass_dependencies = dataclass_dependencies
    FlatClass.metadata_mapping = metadata_mapping

    # Helper methods
    FlatClass.reconstruct_original_dataclass = reconstruct_original_dataclass
    FlatClass.create_from_cli_args = create_from_cli_args

    return FlatClass

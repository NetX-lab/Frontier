"""Config schema maps for comparisons across config schemas.

``config.json`` is the serialized ``SimulationConfig``, so its keys follow the
config schema of the commit that wrote it.  A reference written by an older
schema is migrated in memory through the map of its source commit and then
compared leaf by leaf as before.  A key, value or path that the map does not
declare stays a difference.

Each map is keyed by its source commit.  Its flat-field fixture is the list of
``create_flat_dataclass(SimulationConfig)`` field names at that commit; the
map check compares that list plus the added, removed and unwritten fields with
the current schema before any case is compared.  Entries come from the design
tables, never from the differences of a merged output.

A map of a branch head also declares the keys the new schema removes or
replaces by another key, the polymorphic configs whose type it changes, and
the artifact columns and record keys the new schema adds.

A map also declares the reference cases whose command the schema change
rewrote, so a comparison still joins the two captures of such a case.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from frontier.config.vllm_versions import variant


FLAT_FIELD_FIXTURES = Path(__file__).resolve().parent / "flat_fields"


class SchemaMapMismatch(Exception):
    """The reference config does not have the schema its map describes."""


@dataclass(frozen=True)
class AddedKey:
    """A key that the new schema adds, with its exact expected value.

    ``condition`` holds the path and value pairs that select the configs
    writing the key, and is empty for a key every config writes.
    """

    path: str
    flat_field: str
    value: Any
    source: str
    condition: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class ChangedDefault:
    """A changed default: a reference value equal to the old default becomes the
    new one, unless the command sets the flag that keeps the old value."""

    path: str
    old: Any
    new: Any
    flat_fields: tuple[str, ...]
    source: str

    def migrate(self, config: dict, command_args: Iterable[str]) -> None:
        parent, key = _parent_of(config, self.path)
        if key not in parent:
            raise SchemaMapMismatch(f"{self.path}: the reference config has no such key")
        flat_field = f"{parent.get('name')}_execution_time_predictor_config_{key}"
        explicitly_set = flat_field in self.flat_fields and f"--{flat_field}" in command_args
        if parent[key] == self.old and not explicitly_set:
            parent[key] = self.new


@dataclass(frozen=True)
class UnwrittenField:
    """A new flat field that writes no key into the reference configs.

    Its default is None and its metadata sets ``omit_if_none``, or it belongs
    to a config type that no reference selects.  A key that appears anyway is
    a difference of the strict comparison.
    """

    flat_field: str
    source: str


@dataclass(frozen=True)
class RemovedKey:
    """A key the new schema removes, with its exact permitted reference value.

    Where the key takes effect, the reference has to carry the behavior the
    version table now gives the candidate; a different value is a different
    scenario, not a schema difference.  ``active_when`` names the sibling key
    and value that make it take effect, and is None for a key that the config
    writes only where it applies.  ``inactive_value`` is the value the
    reference carries where the key does not take effect. A removed input
    with no version variant must equal ``inactive_value`` everywhere.
    ``condition`` selects the configs that write the key, as for ``AddedKey``.

    ``variant_by_reference_value`` maps each value the removed field could
    hold to the variant name it stood for.  It is None where the field held
    variant names already.  A value outside the mapping stands for no variant.
    """

    path: str
    flat_field: str
    variant: str | None
    active_when: tuple[str, str] | None
    inactive_value: Any
    source: str
    variant_by_reference_value: Mapping[Any, str] | None = None
    condition: tuple[tuple[str, Any], ...] = ()

    def reference_values(self, variant_name: str) -> tuple:
        """Return the reference values that stand for one variant name."""
        if self.variant_by_reference_value is None:
            return (variant_name,)
        return tuple(
            value for value, name in self.variant_by_reference_value.items()
            if name == variant_name
        )


@dataclass(frozen=True)
class ReplacedKey:
    """A key the new schema replaces by a key that states the same setting in another form.

    ``values`` pairs each permitted reference value with the value the new key
    takes.  None on the reference side stands for a key the reference does not
    write, and None on the new side writes no key.  A reference value outside
    ``values`` is a different scenario, not a schema difference.  ``condition``
    selects the configs that write the pair, as for ``AddedKey``.
    """

    path: str
    new_path: str
    values: tuple[tuple[Any, Any], ...]
    flat_field: str
    new_flat_field: str
    source: str
    condition: tuple[tuple[str, Any], ...] = ()

    def migrate(self, config: dict) -> None:
        if not condition_holds(config, self.condition):
            return
        parent, key = _parent_of(config, self.path)
        new_parent, new_key = _parent_of(config, self.new_path)
        if new_key in new_parent:
            raise SchemaMapMismatch(f"{self.new_path}: the replacing key is already in the reference")
        reference_value = parent.pop(key, None)
        for permitted, new_value in self.values:
            if reference_value == permitted:
                if new_value is not None:
                    new_parent[new_key] = new_value
                return
        raise SchemaMapMismatch(
            f"{self.path}: the reference holds {reference_value!r}, and the merged schema "
            f"replaces only {', '.join(repr(permitted) for permitted, _ in self.values)}"
        )


@dataclass(frozen=True)
class AddedColumn:
    """A column the new schema adds to one CSV artifact.

    ``sys_arch`` names the architecture whose runs write it; a run of another
    architecture writes the column on neither side.  The column is dropped
    from the candidate rows, and every remaining column is compared as before.
    """

    artifact: str
    column: str
    sys_arch: str
    source: str


@dataclass(frozen=True)
class AddedRecordKey:
    """A key the new schema adds inside the records of one JSONL artifact.

    ``path`` names the key from the root of a record.  It is dropped from the
    candidate's records, and every remaining key is compared as before.  A
    column belongs to the whole file, but a record key belongs to what its own
    record describes, so the entry neither requires nor forbids any particular
    record to carry it.  A reference record that carries the key where the two
    sides differ is a mismatch: there the entry would hide a difference.
    """

    artifact: str
    path: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class ValueRename:
    """The exact old and new value of one path-valued field."""

    field: str
    old: str
    new: str
    source: str


@dataclass(frozen=True)
class Retype:
    """A polymorphic config whose type the new schema changes.

    The retype applies where every ``condition`` path holds its value and every
    ``moved`` source holds a value other than None: there the old config took
    the behavior that the new type now owns.  The config at ``path`` must have
    the type ``old_name``.  It gets the type ``new_name``, each ``dropped`` key
    must hold its exact old value and is removed, and each ``moved`` value
    leaves its old path for the named key of the config.  Every other key is
    kept, and the strict comparison checks its value.  ``flat_fields`` are the
    flat fields of the new type, which the retyped references cover.
    """

    path: str
    old_name: str
    new_name: str
    condition: tuple[tuple[str, Any], ...]
    dropped: tuple[tuple[str, Any], ...]
    moved: tuple[tuple[str, str], ...]
    flat_fields: tuple[str, ...]
    source: str

    def migrate(self, config: dict) -> None:
        if any(_value_at(config, path) != value for path, value in self.condition):
            return
        if any(_value_at(config, old_path) is None for old_path, _ in self.moved):
            return
        parent, name = _parent_of(config, self.path)
        retyped = parent[name]
        if retyped["name"] != self.old_name:
            raise SchemaMapMismatch(
                f"{self.path}: the reference has the type {retyped['name']!r}, and the "
                f"retype to {self.new_name!r} requires {self.old_name!r}"
            )
        for key, value in self.dropped:
            if key not in retyped or retyped[key] != value:
                raise SchemaMapMismatch(
                    f"{self.path}/{key}: the reference holds {retyped.get(key, '<missing>')!r}, "
                    f"and the retype to {self.new_name!r} drops only {value!r}"
                )
            del retyped[key]
        for old_path, key in self.moved:
            if key in retyped:
                raise SchemaMapMismatch(f"{self.path}/{key}: the moved key is already in the reference")
            source, old_key = _parent_of(config, old_path)
            retyped[key] = source.pop(old_key)
        retyped["name"] = self.new_name


@dataclass(frozen=True)
class CaseDefinitionChange:
    """A reference case whose command the schema change rewrote.

    A comparison joins two captures by case id only when both ran one case
    definition.  An entry states that the definition with ``source_digest`` at
    the source revision and the one with ``digest`` in the current fixture are
    the same case under the entries of its map.
    """

    case_id: str
    source_digest: str
    digest: str
    source: str


@dataclass(frozen=True)
class ConfigSchemaMap:
    source_revision: str
    flat_fields_fixture: str
    added: tuple[AddedKey, ...] = ()
    removed: tuple[RemovedKey, ...] = ()
    replaced: tuple[ReplacedKey, ...] = ()
    changed_defaults: tuple[ChangedDefault, ...] = ()
    unwritten: tuple[UnwrittenField, ...] = ()
    retypes: tuple[Retype, ...] = ()
    #: Columns the candidate writes and the reference does not.
    added_columns: tuple[AddedColumn, ...] = ()
    #: Record keys the candidate writes and the reference does not.
    added_record_keys: tuple[AddedRecordKey, ...] = ()
    #: Templates and directory roots.  No file is required: ``config.json``
    #: keeps a template unexpanded, and a component that does not run opens
    #: no file.
    templates: tuple[ValueRename, ...] = ()
    #: Explicit files that a reference command passes.  The data-move
    #: inventory has to pair each old file with its new file.
    files: tuple[ValueRename, ...] = ()

    # Category changes applied after the source revision's version-directory move.
    category_moves: tuple[ValueRename, ...] = ()
    case_definition_changes: tuple[CaseDefinitionChange, ...] = ()

    def current_case_digest(self, case_id: str, source_digest: str | None) -> str | None:
        """Return the definition digest that a case of the source revision has in the current fixture."""

        for entry in self.case_definition_changes:
            if (entry.case_id, entry.source_digest) == (case_id, source_digest):
                return entry.digest
        return source_digest

    def source_flat_fields(self) -> set[str]:
        fixture = FLAT_FIELD_FIXTURES / self.flat_fields_fixture
        return set(fixture.read_text(encoding="utf-8").split())

    def flat_field_findings(self, current_fields: Iterable[str]) -> list[str]:
        current = set(current_fields)
        expected = (
            self.source_flat_fields() - {entry.flat_field for entry in (*self.removed, *self.replaced)}
        ) | {entry.flat_field for entry in (*self.added, *self.unwritten)} | {
            name for entry in self.retypes for name in entry.flat_fields
        } | {entry.new_flat_field for entry in self.replaced}
        return [
            *(f"{name}: flat field without a map entry" for name in sorted(current - expected)),
            *(f"{name}: mapped flat field is not in the current schema" for name in sorted(expected - current)),
        ]

    def added_columns_for(self, candidate_config: dict) -> dict[str, tuple[str, ...]]:
        """Return the columns the candidate adds, per artifact, for one config."""

        columns: dict[str, list[str]] = {}
        for entry in self.added_columns:
            if candidate_config.get("sys_arch") == entry.sys_arch:
                columns.setdefault(entry.artifact, []).append(entry.column)
        return {artifact: tuple(names) for artifact, names in columns.items()}

    def added_record_keys_by_artifact(self) -> dict[str, tuple[tuple[str, ...], ...]]:
        """Return the record keys the candidate adds, per JSONL artifact."""

        keys: dict[str, list[tuple[str, ...]]] = {}
        for entry in self.added_record_keys:
            keys.setdefault(entry.artifact, []).append(entry.path)
        return {artifact: tuple(paths) for artifact, paths in keys.items()}

    def migrate(self, config: dict, *, command_args: Iterable[str] = ()) -> dict:
        """Return the reference config rewritten into the current schema."""

        migrated = copy.deepcopy(config)
        command_args = tuple(command_args)
        for entry in self.changed_defaults:
            entry.migrate(migrated, command_args)
        _rename_values(
            migrated,
            {(entry.field, entry.old): entry.new for entry in (*self.templates, *self.files)},
        )
        _rename_values(migrated, {(e.field, e.old): e.new for e in self.category_moves})
        for entry in self.retypes:
            entry.migrate(migrated)
        for entry in self.added:
            if not condition_holds(migrated, entry.condition):
                continue
            parent, key = _parent_of(migrated, entry.path)
            if key in parent:
                raise SchemaMapMismatch(f"{entry.path}: the added key is already in the reference")
            parent[key] = entry.value
        for entry in self.replaced:
            entry.migrate(migrated)
        for entry in self.removed:
            if not condition_holds(migrated, entry.condition):
                continue
            parent, key = _parent_of(migrated, entry.path)
            if key not in parent:
                # The config writes the key only where its component runs.
                continue
            takes_effect = (
                entry.active_when is None
                or parent.get(entry.active_when[0]) == entry.active_when[1]
            )
            permitted = (
                entry.reference_values(variant(migrated["vllm_version"], entry.variant))
                if takes_effect and entry.variant is not None
                else (entry.inactive_value,)
            )
            if parent[key] not in permitted:
                raise SchemaMapMismatch(
                    f"{entry.path}: the reference holds {parent[key]!r}, and the "
                    f"merged schema permits only {', '.join(map(repr, permitted)) or 'no value'}"
                )
            del parent[key]
        return migrated


def _parent_of(config: dict, path: str) -> tuple[dict, str]:
    *parents, key = path.strip("/").split("/")
    parent = config
    for name in parents:
        parent = parent[name]
    return parent, key


def _value_at(config: dict, path: str) -> Any:
    parent, key = _parent_of(config, path)
    return parent.get(key)


def condition_holds(config: dict, condition: tuple[tuple[str, Any], ...]) -> bool:
    return all(_value_at(config, path) == value for path, value in condition)


def _rename_values(value: Any, renames: dict[tuple[str, str], str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, str) and (key, child) in renames:
                value[key] = renames[(key, child)]
            else:
                _rename_values(child, renames)
    elif isinstance(value, list):
        for child in value:
            _rename_values(child, renames)


STEP2_DATA_MOVE = "D36: step-2 data move, data/profiling/ -> data/profiling/vllm/v0.10.2/"


def _template(field: str, old: str, new: str) -> ValueRename:
    return ValueRename(field, old, new, STEP2_DATA_MOVE)


def _file(field: str, old: str, new: str) -> ValueRename:
    return ValueRename(field, old, new, f"{STEP2_DATA_MOVE}; trained smoke case input (review F017)")


CPU_OVERHEAD_DEFAULT = ChangedDefault(
    path="/cluster_config/execution_time_predictor_config/skip_cpu_overhead_modeling",
    old=True,
    new=False,
    flat_fields=(
        "random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling",
        "linear_regression_execution_time_predictor_config_skip_cpu_overhead_modeling",
    ),
    source="D56: CPU overhead is measured when present unless the command explicitly skips it",
)


ENGINE_STEP_SOURCE = "D107: configured other_overhead inputs for engine-step operators"
ENGINE_STEP_STEMS = ("kv_cache_blocks_kernel_only", "input_preparation_kernel_only", "sampling_kernel_only")
OVERHEAD_TEMPLATE = "./data/profiling/vllm/{VLLM_VERSION}/other_overhead/{DEVICE}/{MODEL}/"
ENGINE_STEP_KEYS = tuple(
    AddedKey(f"/cluster_config/execution_time_predictor_config/{stem}_input_file",
             f"random_forrest_execution_time_predictor_config_{stem}_input_file",
             OVERHEAD_TEMPLATE + stem + ".csv", ENGINE_STEP_SOURCE)
    for stem in ENGINE_STEP_STEMS
)
# Both predictor types inherit these fields; each reference serializes only one predictor.
ENGINE_STEP_UNWRITTEN = tuple(
    UnwrittenField(f"linear_regression_execution_time_predictor_config_{stem}_input_file", ENGINE_STEP_SOURCE)
    for stem in ENGINE_STEP_STEMS
)
# D36 versioned these eight compute inputs without changing their table names.
# D107 subsequently moves the kernel gap from that intermediate value.
STEP2_COMPUTE_TEMPLATES = tuple(
    _template(field + "_input_file", "./data/profiling/compute/{DEVICE}/{MODEL}/" + table,
              "./data/profiling/vllm/{VLLM_VERSION}/compute/{DEVICE}/{MODEL}/" + table)
    for field, table in (
        ("linear_op", "linear_op.csv"), ("atten", "attention.csv"), ("moe", "moe.csv"), ("gdn", "gdn.csv"),
        ("linear_op_kernel_only", "linear_op_kernel_only.csv"), ("atten_kernel_only", "attention_kernel_only.csv"),
        ("moe_kernel_only", "moe_kernel_only.csv"), ("kernel_gap", "kernel_gap.csv"),
    )
)
KERNEL_GAP_MOVE = ValueRename(
    "kernel_gap_input_file", next(t.new for t in STEP2_COMPUTE_TEMPLATES if t.field == "kernel_gap_input_file"),
    OVERHEAD_TEMPLATE + "kernel_gap.csv", ENGINE_STEP_SOURCE,
)


STEP_PORT = "ticket 18: port of feat/step5-preview up to 148f771b"
ASYNC_SCHEDULING = f"{STEP_PORT}; async_scheduling replaces max_concurrent_batches (Step commit 1b313b53)"
#: The scheduler types that share the vLLM V1 scheduler config.  A config
#: serializes one of them under ``/cluster_config/replica_scheduler_config``.
VLLM_V1_SCHEDULER_TYPES = (
    "sglang", "sj2q_bounded_carryover", "sj2q_fastserve_lite", "sj2q_penalty_only", "vllm_v1",
)
SCHEDULER_CONFIG = "/cluster_config/replica_scheduler_config"
ROLES_WITH_SCHEDULER_OVERRIDES = ("prefill", "decode")


def _scheduler_type(name: str) -> tuple[tuple[str, Any], ...]:
    return ((f"{SCHEDULER_CONFIG}/name", name),)


#: A source schema without the batch-queue capacity: the port adds the
#: setting with its default.
ASYNC_SCHEDULING_ADDED = tuple(
    AddedKey(
        f"{SCHEDULER_CONFIG}/async_scheduling", f"{name}_scheduler_config_async_scheduling",
        False, ASYNC_SCHEDULING, condition=_scheduler_type(name),
    )
    for name in VLLM_V1_SCHEDULER_TYPES
)
#: A source schema with the batch-queue capacity, which held None or 2: the
#: capacity of 2 is what async scheduling gives a single-stage pipeline.
ASYNC_SCHEDULING_REPLACED = tuple(
    ReplacedKey(
        path=f"{SCHEDULER_CONFIG}/max_concurrent_batches",
        new_path=f"{SCHEDULER_CONFIG}/async_scheduling",
        values=((None, False), (2, True)),
        flat_field=f"{name}_scheduler_config_max_concurrent_batches",
        new_flat_field=f"{name}_scheduler_config_async_scheduling",
        source=ASYNC_SCHEDULING,
        condition=_scheduler_type(name),
    )
    for name in VLLM_V1_SCHEDULER_TYPES
)


def _role_async_scheduling_replaced(role: str) -> ReplacedKey:
    return ReplacedKey(
        path=f"/cluster_config/{role}_replica_scheduler_config_max_concurrent_batches",
        new_path=f"/cluster_config/{role}_replica_scheduler_config_async_scheduling",
        values=((None, None), (2, True)),
        flat_field=f"cluster_config_{role}_replica_scheduler_config_max_concurrent_batches",
        new_flat_field=f"cluster_config_{role}_replica_scheduler_config_async_scheduling",
        source=ASYNC_SCHEDULING,
    )


def _role_async_scheduling_unwritten(role: str) -> UnwrittenField:
    return UnwrittenField(
        f"cluster_config_{role}_replica_scheduler_config_async_scheduling",
        f"{ASYNC_SCHEDULING}; default None with omit_if_none",
    )


#: D58 removes GLM's limit of forwards in flight.  A reference that set it
#: ran another DP lane model, so only the unset value is permitted.
FORWARDS_IN_FLIGHT_REMOVED = tuple(
    RemovedKey(
        path=f"{SCHEDULER_CONFIG}/max_forwards_in_flight",
        flat_field=f"{name}_scheduler_config_max_forwards_in_flight",
        variant=None,
        active_when=None,
        inactive_value=None,
        source="D58: the Step DP lane model serves every version; max_forwards_in_flight is removed",
        condition=_scheduler_type(name),
    )
    for name in VLLM_V1_SCHEDULER_TYPES
)
CC_BACKEND_TYPES = ("analytical", "astra_sim_analytical", "collective_sim", "measured", "vidur")
COLLECTIVE_SCALING = (
    f"{STEP_PORT}; D69 question 7: the version table holds the default collective scaling factors"
)
#: The fields the port adds that write no key at their defaults.
STEP_PORT_UNWRITTEN = (
    *(
        UnwrittenField(
            f"{name}_cc_backend_config_collective_scaling_factors",
            f"{COLLECTIVE_SCALING}; default None with omit_if_none",
        )
        for name in CC_BACKEND_TYPES
    ),
    UnwrittenField(
        "replica_config_moe_skip_padding",
        f"{STEP_PORT}; Step commit 874882e1; default False with omit_if_false",
    ),
)
SINGLE_SERVER_PRICE = "ticket 25: the price source of collectives whose ranks sit in one server (D119, D121)"
#: The collective_sim fields ticket 25 adds; no reference selects collective_sim.
SINGLE_SERVER_PRICE_UNWRITTEN = tuple(
    UnwrittenField(
        f"collective_sim_cc_backend_config_{name}",
        f"{SINGLE_SERVER_PRICE}; no reference selects collective_sim",
    )
    for name in ("single_server_price_source", "summary_csv_path")
)


ATTENTION_REMOVED_KEYS = tuple(
    RemovedKey(
        path=f"/cluster_config/execution_time_predictor_config/{name}",
        flat_field=f"{predictor}_execution_time_predictor_config_{name}",
        variant=None,
        active_when=None,
        inactive_value=default,
        source="D20: dense attention uses one measured work-count model per kernel",
    )
    for name, default in (
        ("attention_prefill_batching_overhead_fraction", 0.1),
        ("attention_decode_batching_overhead_fraction", 0.1),
        ("attn_decode_in_mixed_calibration_scale", None),
    )
    for predictor in ("random_forrest", "linear_regression")
)


MAIN_7FDAFCFB = ConfigSchemaMap(
    source_revision="7fdafcfb502742ef8a44e24a707f249afe418c2e",
    flat_fields_fixture="main_7fdafcfb.txt",
    removed=ATTENTION_REMOVED_KEYS,
    category_moves=(KERNEL_GAP_MOVE,),
    changed_defaults=(CPU_OVERHEAD_DEFAULT,),
    added=(
        *ENGINE_STEP_KEYS,
        AddedKey("/vllm_version", "vllm_version", "v0.10.2", "D36: --vllm_version with default v0.10.2"),
        *ASYNC_SCHEDULING_ADDED,
    ),
    unwritten=(
        *SINGLE_SERVER_PRICE_UNWRITTEN,
        *ENGINE_STEP_UNWRITTEN,
        *(_role_async_scheduling_unwritten(role) for role in ROLES_WITH_SCHEDULER_OVERRIDES),
        *STEP_PORT_UNWRITTEN,
    ),
    templates=(
        *STEP2_COMPUTE_TEMPLATES,
        _template(
            "all_reduce_input_file",
            "./data/profiling/network/{NETWORK_DEVICE}/all_reduce.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/network/{NETWORK_DEVICE}/all_reduce.csv",
        ),
        _template(
            "send_recv_input_file",
            "./data/profiling/network/{NETWORK_DEVICE}/send_recv.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/network/{NETWORK_DEVICE}/send_recv.csv",
        ),
        _template(
            "cpu_overhead_input_file",
            "./data/profiling/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads.csv",
        ),
        _template(
            "cpu_overhead_kernel_only_input_file",
            "./data/profiling/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads_kernel_only.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads_kernel_only.csv",
        ),
        _template(
            "pp_stage_boundary_input_file",
            "./data/profiling/other_overhead/{DEVICE}/{MODEL}/pp_stage_boundary.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/other_overhead/{DEVICE}/{MODEL}/pp_stage_boundary.csv",
        ),
        _template(
            "pp_receiver_head_input_file",
            "./data/profiling/other_overhead/{DEVICE}/{MODEL}/pp_receiver_head.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/other_overhead/{DEVICE}/{MODEL}/pp_receiver_head.csv",
        ),
        _template(
            "pp_producer_send_path_input_file",
            "./data/profiling/other_overhead/{DEVICE}/{MODEL}/pp_producer_send_path.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/other_overhead/{DEVICE}/{MODEL}/pp_producer_send_path.csv",
        ),
        _template(
            "pp_prefill_consumer_active_input_file",
            "./data/profiling/other_overhead/{DEVICE}/{MODEL}/pp_prefill_consumer_active.csv",
            "./data/profiling/vllm/{VLLM_VERSION}/other_overhead/{DEVICE}/{MODEL}/pp_prefill_consumer_active.csv",
        ),
        _template(
            "profiling_data_dir",
            "data/profiling/network",
            "data/profiling/vllm/{VLLM_VERSION}/network",
        ),
    ),
    files=(
        _file(
            "linear_op_input_file",
            "data/profiling/compute/rtx_pro_6000/qwen2_dense_test/linear_op.csv",
            "data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/linear_op.csv",
        ),
        _file(
            "atten_input_file",
            "data/profiling/compute/rtx_pro_6000/qwen2_dense_test/attention.csv",
            "data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/attention.csv",
        ),
        _file(
            "linear_op_input_file",
            "data/profiling/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/linear_op.csv",
            "data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/linear_op.csv",
        ),
        _file(
            "atten_input_file",
            "data/profiling/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/attention.csv",
            "data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/attention.csv",
        ),
        _file(
            "moe_input_file",
            "data/profiling/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/moe.csv",
            "data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/moe.csv",
        ),
    ),
)


STEP7_DATA_MOVE = (
    "step 7: branch data move, data/profiling/ -> data/profiling/vllm/<branch version>/ "
    "(tests/e2e/refactor_fidelity/branch_data_move.py)"
)

#: The GLM and Step branch heads both precede the step-2 data move, so they
#: carry main's predictor input templates unchanged.  Their branch tables move
#: at step 7 by the same rule, so the template pairs are main's pairs.
BRANCH_DATA_MOVE_TEMPLATES = tuple(replace(entry, source=STEP7_DATA_MOVE) for entry in MAIN_7FDAFCFB.templates)

GLM_MERGE = "step 3: merge of feat/glm53-dsv4-vllm028 at 00d7e15a (D27)"
STEP_MERGE = "step 4: merge of feat/step5-preview at efaa67f0 (D27)"
#: GLM ran sequence-parallel MoE under vLLM's default all-to-all backend
#: without a config field; the merged config states the backend (D39).
GLM_SEQUENCE_PARALLEL_BACKEND = "item 6.8: the all-to-all backend GLM assumed (D39)"

#: The ``client_ttft`` column of a PDD run, which the Step merge brings in.
CLIENT_TTFT_COLUMNS = (
    AddedColumn(
        "request_metrics.csv",
        "client_ttft",
        "pd-disaggregation",
        "D13: Step's pd-disaggregation-only client_ttft column",
    ),
)

#: The two keys that the version table replaces with variants (D4).  Both
#: branch heads still write them.
VARIANT_REMOVED_KEYS = (
    RemovedKey(
        path="/cluster_config/cluster_scheduler_config/policy_version",
        flat_field="vllm_load_balancing_cluster_scheduler_config_policy_version",
        variant="dp_placement",
        active_when=None,
        inactive_value=None,
        source="D4: the version table names the DP placement variant; policy_version is removed",
        variant_by_reference_value={"v0.10.2": "weighted_waiting", "v0.28.0": "inflight_floor"},
    ),
    RemovedKey(
        path="/kv_cache_transfer_config/nixl_read_completion",
        flat_field="analytical_kv_cache_transfer_config_nixl_read_completion",
        variant="nixl_read_completion",
        active_when=("kv_connector", "nixl"),
        inactive_value="transfer_end",
        source="D4: NIXL read completion is version-inherent; the config field is removed",
    ),
)

MEASURED_NIXL = "step 6.6: the measured KV cache transfer type (D32, D39)"

#: The flat fields of the ``measured`` KV cache transfer config.
MEASURED_KV_CACHE_TRANSFER_FIELDS = tuple(
    f"measured_kv_cache_transfer_config_{name}"
    for name in (
        "compression_ratio",
        "enable_compression",
        "enable_latency_hiding",
        "enable_request_transfer",
        "kv_connector",
        "kv_send_slowdown_per_layer_ms",
        "network_bandwidth_gbps",
        "network_latency_ms",
        "nixl_read_profile",
        "request_handoff_delay_ms",
        "transfer_protocol",
    )
)

#: The Step head priced a NIXL READ from the predictor's ``nixl_read_profile``
#: when the connector was NIXL, the predictor was not in dummy mode and the
#: profile was set.  Those references now select the ``measured`` type.  Its
#: table comes from the moved profile, and the analytical-only sizing keys,
#: which the measured path never read, must hold their defaults.
NIXL_READ_RETYPE = Retype(
    path="/kv_cache_transfer_config",
    old_name="analytical",
    new_name="measured",
    condition=(
        ("/kv_cache_transfer_config/kv_connector", "nixl"),
        ("/cluster_config/execution_time_predictor_config/enable_dummy_mode", False),
    ),
    dropped=(
        ("kv_cache_dtype_size_bytes", 2),
        ("override_num_layers", None),
        ("override_num_heads", None),
        ("override_head_dim", None),
    ),
    moved=(("/cluster_config/execution_time_predictor_config/nixl_read_profile", "nixl_read_profile"),),
    flat_fields=MEASURED_KV_CACHE_TRANSFER_FIELDS,
    source=MEASURED_NIXL,
)


#: D32, D46 and D47 remove Step-only inputs of the predictor config.  Accepted
#: references wrote null, or had the NIXL table moved by ``NIXL_READ_RETYPE``;
#: any other value remains a schema mismatch.
STEP_REMOVED_KEYS = tuple(
    RemovedKey(
        path=f"/cluster_config/execution_time_predictor_config/{name}",
        flat_field=f"{predictor}_execution_time_predictor_config_{name}",
        variant=None,
        active_when=None,
        inactive_value=None,
        source=source,
    )
    for name, source in (
        ("dp_dummy_step_host_profile", "D46 (2): the unadmitted dummy-step cadence input is removed"),
        ("kv_block_zeroing_host_profile", "D47: the KV reset host time stays only on the Step branch"),
        ("nixl_read_profile", f"{MEASURED_NIXL}: the NIXL table moves into the KV cache transfer config"),
    )
    for predictor in ("random_forrest", "linear_regression")
)


def _omitted(flat_field: str, source: str = GLM_MERGE) -> UnwrittenField:
    return UnwrittenField(flat_field, f"{source}; default None with omit_if_none")


def _measured_kv_cache_transfer_unwritten() -> tuple[UnwrittenField, ...]:
    return tuple(
        UnwrittenField(name, f"{MEASURED_NIXL}; type measured, selected by no reference")
        for name in MEASURED_KV_CACHE_TRANSFER_FIELDS
    )


ROOFLINE_PREDICTOR_UNWRITTEN = tuple(
    UnwrittenField(
        f"roofline_execution_time_predictor_config_{name}",
        "the roofline execution-time predictor type; type roofline, selected by no reference",
    )
    for name in ("kernel_launch_time_ms", "compute_efficiency", "memory_efficiency")
)

SIMAI_CC_BACKEND_UNWRITTEN = tuple(
    UnwrittenField(
        f"simai_cc_backend_config_{name}",
        "the optional SimAI CC backend type; type simai, selected by no reference",
    )
    for name in ("cache_dir", "collective_scaling_factors", "no_cache", "profiling_data_dir")
)


STEP2_F7CBE66B = ConfigSchemaMap(
    source_revision="f7cbe66b9f503d4647dc81e275eaa6a588615181",
    flat_fields_fixture="step2_f7cbe66b.txt",
    removed=ATTENTION_REMOVED_KEYS,
    category_moves=(KERNEL_GAP_MOVE,),
    changed_defaults=(CPU_OVERHEAD_DEFAULT,),
    added=(
        *ENGINE_STEP_KEYS,
        AddedKey("/request_ingress_delay_ms", "request_ingress_delay_ms", 0.0, GLM_MERGE),
        AddedKey(
            "/kv_cache_transfer_config/request_handoff_delay_ms",
            "analytical_kv_cache_transfer_config_request_handoff_delay_ms",
            0.0,
            GLM_MERGE,
        ),
        *ASYNC_SCHEDULING_ADDED,
    ),
    unwritten=(
        *SINGLE_SERVER_PRICE_UNWRITTEN,
        *ENGINE_STEP_UNWRITTEN,
        *(
            UnwrittenField(
                f"measured_cc_backend_config_{name}", f"{GLM_MERGE}; type measured, selected by no reference",
            )
            for name in ("cache_dir", "no_cache", "profiling_data_dir", "summary_csv_path")
        ),
        *(
            _omitted(f"replica_config_{name}")
            for name in (
                "attention_backend",
                "indexer_kv_cache_dtype",
                "kv_cache_dtype",
                "moe_gating_routing_runtime_path",
            )
        ),
        *(_role_async_scheduling_unwritten(role) for role in ROLES_WITH_SCHEDULER_OVERRIDES),
        _omitted("replica_config_moe_all2all_backend", STEP_MERGE),
        *_measured_kv_cache_transfer_unwritten(),
        *STEP_PORT_UNWRITTEN,
        *ROOFLINE_PREDICTOR_UNWRITTEN,
        *SIMAI_CC_BACKEND_UNWRITTEN,
    ),
    added_columns=CLIENT_TTFT_COLUMNS,
)


GLM_00D7E15A = ConfigSchemaMap(
    source_revision="00d7e15a943939be49f205969a14756c93bf4f28",
    flat_fields_fixture="glm_00d7e15a.txt",
    category_moves=(KERNEL_GAP_MOVE,),
    changed_defaults=(CPU_OVERHEAD_DEFAULT,),
    added=(
        *ENGINE_STEP_KEYS,
        AddedKey("/vllm_version", "vllm_version", "v0.28.0", "D36: the version of the GLM reference"),
        AddedKey(
            "/cluster_config/replica_config/moe_all2all_backend",
            "replica_config_moe_all2all_backend",
            "allgather_reducescatter",
            GLM_SEQUENCE_PARALLEL_BACKEND,
        ),
        *(
            AddedKey(
                f"/cluster_config/{role}/moe_all2all_backend",
                "replica_config_moe_all2all_backend",
                "allgather_reducescatter",
                GLM_SEQUENCE_PARALLEL_BACKEND,
                condition=(("/sys_arch", "pd-disaggregation"),),
            )
            for role in ("prefill_replica_config", "decode_replica_config")
        ),
    ),
    removed=(*ATTENTION_REMOVED_KEYS, *VARIANT_REMOVED_KEYS, *FORWARDS_IN_FLIGHT_REMOVED),
    replaced=(*ASYNC_SCHEDULING_REPLACED, _role_async_scheduling_replaced("decode")),
    unwritten=(
        *SINGLE_SERVER_PRICE_UNWRITTEN,
        *ENGINE_STEP_UNWRITTEN,
        _role_async_scheduling_unwritten("prefill"),
        *_measured_kv_cache_transfer_unwritten(),
        *STEP_PORT_UNWRITTEN,
        *ROOFLINE_PREDICTOR_UNWRITTEN,
        *SIMAI_CC_BACKEND_UNWRITTEN,
    ),
    templates=BRANCH_DATA_MOVE_TEMPLATES,
    added_columns=CLIENT_TTFT_COLUMNS,
    added_record_keys=(
        AddedRecordKey(
            "op_traces.jsonl",
            ("meta", "attention_operator_names"),
            f"{STEP_MERGE}; a structural attention family lists its operators in the layer meta",
        ),
    ),
)


STEP_EFAA67F0 = ConfigSchemaMap(
    source_revision="efaa67f069fd24de82eb9247379202f643a9016c",
    flat_fields_fixture="step_efaa67f0.txt",
    category_moves=(KERNEL_GAP_MOVE,),
    changed_defaults=(CPU_OVERHEAD_DEFAULT,),
    added=(
        *ENGINE_STEP_KEYS,
        AddedKey("/vllm_version", "vllm_version", "step-5-preview", "D36: the version of the Step reference"),
        AddedKey("/request_ingress_delay_ms", "request_ingress_delay_ms", 0.0, GLM_MERGE),
        AddedKey(
            "/kv_cache_transfer_config/request_handoff_delay_ms",
            "analytical_kv_cache_transfer_config_request_handoff_delay_ms",
            0.0,
            GLM_MERGE,
        ),
    ),
    removed=(*ATTENTION_REMOVED_KEYS, *VARIANT_REMOVED_KEYS, *STEP_REMOVED_KEYS),
    replaced=(
        *ASYNC_SCHEDULING_REPLACED,
        *(_role_async_scheduling_replaced(role) for role in ROLES_WITH_SCHEDULER_OVERRIDES),
    ),
    retypes=(NIXL_READ_RETYPE,),
    unwritten=(
        *SINGLE_SERVER_PRICE_UNWRITTEN,
        *ENGINE_STEP_UNWRITTEN,
        _omitted("replica_config_moe_gating_routing_runtime_path"),
        *STEP_PORT_UNWRITTEN,
        *ROOFLINE_PREDICTOR_UNWRITTEN,
        *SIMAI_CC_BACKEND_UNWRITTEN,
    ),
    templates=BRANCH_DATA_MOVE_TEMPLATES,
)


STEP_WORKLOAD_COMMANDS = (
    f"{ASYNC_SCHEDULING}; the two Step workload cases state both roles' batch queue of two as "
    "async_scheduling and take the decode graph mode from the version table"
)
#: The head that ticket 18 starts from.  It holds the merged schema, so the
#: port's own schema changes are its whole map.
START_F0AEDACB = ConfigSchemaMap(
    source_revision="f0aedacb5c1380c90ad85505ad54f683b8bfa0f2",
    flat_fields_fixture="start_f0aedacb.txt",
    removed=(*ATTENTION_REMOVED_KEYS, *FORWARDS_IN_FLIGHT_REMOVED),
    replaced=(
        *ASYNC_SCHEDULING_REPLACED,
        *(_role_async_scheduling_replaced(role) for role in ROLES_WITH_SCHEDULER_OVERRIDES),
    ),
    unwritten=(
        *STEP_PORT_UNWRITTEN,
        *SINGLE_SERVER_PRICE_UNWRITTEN,
        *ROOFLINE_PREDICTOR_UNWRITTEN,
        *SIMAI_CC_BACKEND_UNWRITTEN,
    ),
    case_definition_changes=(
        CaseDefinitionChange(
            "step5_workload_h200_32", "d37caa93c882fd94", "f5276516bc71617d", STEP_WORKLOAD_COMMANDS,
        ),
        CaseDefinitionChange(
            "step5_workload_h200_32_measured_collectives", "dda1d98d4cf6a499", "be3340b6b88026a4",
            STEP_WORKLOAD_COMMANDS,
        ),
    ),
)


DP_FINISH_CHECK = "D60: the version table names the DP finish check; the two config fields are not taken"
#: The anchor's finish-check fields and the variant each value stood for.
DP_FINISH_CHECK_FIELDS = (
    ("dp_sync_interval", {16: "first_step_then_every_16_steps", 32: "every_32_steps"}),
    ("dp_sync_on_first_step", {True: "first_step_then_every_16_steps", False: "every_32_steps"}),
)


def _dp_finish_check_removed(path: str, flat_field: str, values: Mapping[Any, str]) -> RemovedKey:
    return RemovedKey(
        path=path,
        flat_field=flat_field,
        variant="dp_finish_check",
        active_when=None,
        inactive_value=None,
        source=DP_FINISH_CHECK,
        variant_by_reference_value=values,
    )


#: The Step head that ticket 18 ports.  Its schema is the schema of
#: ``efaa67f0`` after the Step commits of the port, so async scheduling, the
#: skip-padding switch and the collective factor fields are on both sides.
#: The anchor wrote the resolved factor table into every config; the port
#: writes the field only when a command sets it and reads the default from
#: the version table.
STEP_148F771B = ConfigSchemaMap(
    source_revision="148f771b6a5c0d0cd77a8482cb64ff7b93b77060",
    flat_fields_fixture="step_148f771b.txt",
    category_moves=(KERNEL_GAP_MOVE,),
    changed_defaults=(CPU_OVERHEAD_DEFAULT,),
    added=STEP_EFAA67F0.added,
    removed=(
        *ATTENTION_REMOVED_KEYS,
        *VARIANT_REMOVED_KEYS,
        *(entry for entry in STEP_REMOVED_KEYS if not entry.path.endswith("/dp_dummy_step_host_profile")),
        *(
            RemovedKey(
                path="/cluster_config/execution_time_predictor_config/kv_block_zeroing_host_time_model",
                flat_field=f"{predictor}_execution_time_predictor_config_kv_block_zeroing_host_time_model",
                variant=None,
                active_when=None,
                inactive_value="measured",
                source="D47: the KV reset host time stays only on the Step branch; its model selector held the default",
            )
            for predictor in ("random_forrest", "linear_regression")
        ),
        *(
            _dp_finish_check_removed(f"{SCHEDULER_CONFIG}/{name}", f"{scheduler}_scheduler_config_{name}", values)
            for name, values in DP_FINISH_CHECK_FIELDS
            for scheduler in VLLM_V1_SCHEDULER_TYPES
        ),
        *(
            _dp_finish_check_removed(
                f"/cluster_config/{role}_replica_scheduler_config_{name}",
                f"cluster_config_{role}_replica_scheduler_config_{name}",
                values,
            )
            for name, values in DP_FINISH_CHECK_FIELDS
            for role in ROLES_WITH_SCHEDULER_OVERRIDES
        ),
        *(
            RemovedKey(
                path="/cluster_config/cc_backend_config/collective_scaling_factors",
                flat_field=f"{name}_cc_backend_config_collective_scaling_factors",
                variant=None,
                active_when=None,
                inactive_value={"decode_dp_allgather": 1.05},
                source=f"{COLLECTIVE_SCALING}; the anchor wrote the step-5-preview default",
            )
            for name in CC_BACKEND_TYPES
        ),
    ),
    retypes=(NIXL_READ_RETYPE,),
    unwritten=(
        *SINGLE_SERVER_PRICE_UNWRITTEN,
        *ENGINE_STEP_UNWRITTEN,
        _omitted("replica_config_moe_gating_routing_runtime_path"),
        *(entry for entry in STEP_PORT_UNWRITTEN if entry.flat_field.endswith("_collective_scaling_factors")),
        *ROOFLINE_PREDICTOR_UNWRITTEN,
        *SIMAI_CC_BACKEND_UNWRITTEN,
    ),
    templates=BRANCH_DATA_MOVE_TEMPLATES,
)


CONFIG_SCHEMA_MAPS = {
    schema_map.source_revision: schema_map
    for schema_map in (
        MAIN_7FDAFCFB, STEP2_F7CBE66B, GLM_00D7E15A, STEP_EFAA67F0, START_F0AEDACB, STEP_148F771B,
    )
}

"""Resolve required compute inputs before fitting or loading prediction models.

Paths come from the same resolver as the trainers. This module only validates
existence; cache identities and the training order of successful runs stay intact.
"""

from dataclasses import dataclass
from pathlib import Path
import shlex

from frontier.attention.families import STEP5_ATTENTION_FAMILY
from frontier.attention.model_binding import resolve_runtime_attention_family
from frontier.config import global_vars
from frontier.config.vllm_versions import profiling_data_dir
from frontier.execution_time_predictor.dsv4_measurement import dsv4_measurement_type
from frontier.execution_time_predictor.measurement_input_paths import (
    ENGINE_STEP_TABLE_STEMS, resolve_common_input_path, resolve_measurement_input_paths,
    substitute_input_path,
)
from frontier.provenance.admission import AdmissionPolicy, has_admitted_or_present_input
from frontier.types import ClusterType, MeasurementType


# Each record is a sequence of shell commands, with the run identity substituted
# below. Raw-plan/source arguments remain explicit prerequisites of native probes.
_BASE = ("python", "-m")
_IDENTITY = ("--vllm_version", "{version}", "--device", "{device}")
_MODEL = ("--models", "{model}", "--output_dir", "{root}",
          "--profile_method", "{method}", "--disable_ray", "--num_gpus", "1")
_RAW_PLAN = ("--model_name", "{model}", "--model_config_path", "<model-config-json>",
             "--target_tensor_parallel_size", "{tp}", "--block_size", "<block-size>",
             "--max_context_len", "<max-context>", "--max_num_seqs", "<max-seqs>",
             "--max_kv_tokens_per_lane", "<max-kv-tokens>",
             "--chunk_budgets", "<chunk-budget>")


@dataclass(frozen=True)
class ComputeProfiler:
    op_name: str
    commands: tuple
    fixed_filename: str | None = None
    category: str = "compute"
    output_in_parent: bool = False

    def output_path(self, entry, root):
        suffix = ("" if entry.measurement_type == MeasurementType.CUDA_EVENT
                  else "_" + entry.measurement_type.value.lower())
        filename = self.fixed_filename or f"{self.op_name}{suffix}.csv"
        return root / self.category / str(entry.replica.device) / entry.replica.model_config.get_name() / filename


# Replay captures logits-processing branch 1; branch 0 comes from a recorded run.
_REPLAY_COMMANDS = (
    _BASE + ("frontier.profiling.attention.dsv4_attn.main", "run", "--vllm_version", "{version}") + _RAW_PLAN +
    ("--raw_dir", "{parent}/replay_raw", "--trace_dir", "{parent}/replay_traces",
     "--engine_policy", "graph_replay", "--engine_index", "0",
     "--kv_cache_dtype", "{kv_dtype}",
     "--expected_attention_backend", "<native-attention-backend>",
     "--model_dir", "<local-model-directory>", "--seed", "<seed>",
     "--gpu_memory_utilization", "<fraction>"),
    _BASE + ("frontier.profiling.other_overhead.engine_step_ops.dsv4_tables", "replay",
             "--vllm_version", "{version}",
             "--raw_dir", "{parent}/replay_raw", "--run_tag", "<run-tag>",
             "--needs_logits_processing", "1",
             "--sampling_raw_dir", "<logits-processing-0-replay-raw-directory>",
             "--sampling_run_tag", "<logits-processing-0-run-tag>",
             "--sampling_needs_logits_processing", "0",
             "--attention_table", "{attention}", "--output_dir", "{parent}"),
)


COMPUTE_PROFILERS = {
    "compute": ComputeProfiler("linear_op", ((_BASE + ("frontier.profiling.linear_op.main",) + _IDENTITY + _MODEL),)),
    "attention": ComputeProfiler("attention", ((_BASE + ("frontier.profiling.attention.main",) + _IDENTITY + _MODEL),)),
    "moe": ComputeProfiler("moe", ((_BASE + ("frontier.profiling.moe.main",) + _IDENTITY + _MODEL),)),
    "step5_attention": ComputeProfiler("step5_attention", ((_BASE + ("frontier.profiling.attention.step5_attn.main",) + _IDENTITY +
                         ("--model", "{model}", "--model-path", "<local-model-directory>",
                          "--output-dir", "{root}", "--max-model-len", "<max-model-len>")),)),
    "dsa_attention": ComputeProfiler("attention", ((_BASE + ("frontier.profiling.attention.dsa.main", "aggregate") +
                       _IDENTITY + _RAW_PLAN + ("--raw_dir", "<measured-raw-directory>",
                       "--output_root", "{root}", "--source_revision", "<git-commit-sha>",
                       "--model_config_revision", "<config-revision>")),)),
    "dsv4_attention": ComputeProfiler("attention_graph_replay", ((_BASE + ("frontier.profiling.attention.dsv4_attn.main", "aggregate") +
                        _IDENTITY + _RAW_PLAN + ("--raw_dir", "<measured-raw-directory>",
                        "--output_root", "{root}", "--engine_policy", "graph_replay",
                        "--kv_cache_dtype", "{kv_dtype}",
                        "--source_revision", "<git-commit-sha>",
                        "--model_config_revision", "<config-revision>")),)),
    "gdn": ComputeProfiler("gdn", ((_BASE + ("frontier.profiling.attention.gdn.main",) + _IDENTITY +
             ("--model", "{model}", "--model-path", "<local-model-directory>",
              "--output-dir", "{root}")),), fixed_filename="gdn.csv"),
    "kv_cache_blocks_kernel_only": ComputeProfiler("kv_cache_blocks_kernel_only", (
        _BASE + ("frontier.profiling.other_overhead.engine_step_ops.dsv4_kv_cache_blocks", "--vllm_version", "{version}") +
        ("--output_dir", "{parent}/block_raw", "--grid", "<grid-json>",
         "--model_config_path", "<model-config-json>", "--plan_args", "<attention-plan-json>",
         "--model_dir", "<local-model-directory>", "--seed", "<seed>",
         "--gpu_memory_utilization", "<fraction>"),
        _BASE + ("frontier.profiling.other_overhead.engine_step_ops.dsv4_tables", "block",
                 "--vllm_version", "{version}",
                 "--block_dir", "{parent}/block_raw", "--grid", "<grid-json>",
                 "--run_tag", "<run-tag>", "--output_dir", "{parent}"),
    ), fixed_filename="kv_cache_blocks_kernel_only.csv", category="other_overhead", output_in_parent=True),
    **{stem: ComputeProfiler(stem, _REPLAY_COMMANDS, fixed_filename=f"{stem}.csv", category="other_overhead",
                             output_in_parent=True)
       for stem in ("input_preparation_kernel_only", "sampling_kernel_only")},
}


@dataclass(frozen=True)
class RequiredComputeInput:
    path: str
    kind: str
    measurement_type: MeasurementType
    replica: object
    attention_table: str | None = None
    vllm_version: str | None = None

    def profiler_command(self) -> str:
        version = (
            self.vllm_version
            if self.vllm_version is not None
            else global_vars.get_vllm_version()
        )
        parent = Path(self.path).parent
        model_parts = Path(self.replica.model_config.get_name()).parts
        recipe = COMPUTE_PROFILERS[self.kind]
        suffix = (recipe.category, str(self.replica.device), *model_parts)
        root = (parent.parents[len(model_parts) + 1]
                if parent.parts[-len(suffix):] == suffix else Path(profiling_data_dir(version)))
        context = {
            "version": version, "device": str(self.replica.device),
            "model": self.replica.model_config.get_name(), "parent": str(parent),
            "root": str(root),
            "kv_dtype": str(self.replica.kv_cache_dtype),
            "tp": str(self.replica.attn_tensor_parallel_size),
            "attention": self.attention_table,
            "method": {MeasurementType.CUDA_EVENT: "cuda_event",
                       MeasurementType.DEVICE_EVENT: "device_event",
                       MeasurementType.KERNEL_ONLY: "record_function"}[self.measurement_type],
        }
        commands = [shlex.join(arg.format(**context) for arg in command)
                    for command in recipe.commands]
        # Producers write canonical names. Explicit per-file inputs may have any
        # name or parent; show the exact final placement instead of a command
        # that leaves the requested file missing.
        generated = (parent / recipe.output_path(self, root).name
                     if recipe.output_in_parent
                     else recipe.output_path(self, root))
        if self.path and generated != Path(self.path):
            commands += [shlex.join(("mkdir", "-p", str(parent))),
                         shlex.join(("cp", str(generated), self.path))]
        return " && ".join(commands)


def required_compute_inputs(role, replica, config, compute_types, attention_types, *, overrides=None,
                            independent=False, vllm_version=None, vllm_spec=None):
    """Enumerate only tables the active trainer families consume."""
    if vllm_version is not None and vllm_spec is not None and str(vllm_version) != vllm_spec.label:
        raise ValueError(
            f"Conflicting vLLM version arguments: vllm_version={vllm_version!r} vs vllm_spec={vllm_spec.label!r}"
        )
    spec = (
        vllm_spec
        if vllm_spec is not None
        else getattr(config, "_vllm_spec", None)
        or getattr(replica, "_vllm_spec", None)
    )
    resolved_version = (
        str(vllm_version)
        if vllm_version is not None
        else (spec.label if spec is not None else None)
    )
    model = replica.model_config
    if config.enable_dummy_mode:
        return []
    family = resolve_runtime_attention_family(model)
    dsv4 = dsv4_measurement_type(model) is not None
    attention_kind = ("dsv4_attention" if dsv4 else "step5_attention"
                      if family.family_id == STEP5_ATTENTION_FAMILY.family_id else "dsa_attention"
                      if family.family_id == "dsa_attention" else "attention")
    inputs = []
    has_attention = independent or role in (None, ClusterType.PREFILL, ClusterType.DECODE,
                            ClusterType.MONOLITHIC, ClusterType.DECODE_ATTN)
    has_ffn = role in (None, ClusterType.PREFILL, ClusterType.DECODE,
                      ClusterType.MONOLITHIC, ClusterType.DECODE_FFN)
    for measurement in dict.fromkeys((*compute_types, *attention_types)):
        paths = resolve_measurement_input_paths(
            config, measurement, device=replica.device, model=model.get_name(),
            network_device=replica.network_device, cluster_type=role, overrides=overrides,
            vllm_version=resolved_version,
        )
        if measurement in compute_types:
            inputs.append(RequiredComputeInput(paths.compute, "compute", measurement, replica,
                                               vllm_version=resolved_version))
            # Attention-only roles can skip an absent independent MoE table;
            # roles executing an MoE FFN require it for their normal runtime.
            if model.is_moe and (has_ffn or dsv4):
                inputs.append(RequiredComputeInput(paths.moe, "moe", measurement, replica,
                                                   vllm_version=resolved_version))
        if measurement in attention_types and (has_attention or dsv4):
            attention_path = paths.attention
            if dsv4:
                from frontier.execution_time_predictor.dsv4_predictor import dsv4_input_path
                attention_path = dsv4_input_path(attention_path)
            inputs.append(RequiredComputeInput(attention_path, attention_kind, measurement, replica,
                                               vllm_version=resolved_version))
            if dsv4:
                for stem in ENGINE_STEP_TABLE_STEMS:
                    path = resolve_common_input_path(
                        config, stem, device=replica.device, model=model.get_name(),
                        network_device=replica.network_device, cluster_type=role, overrides=overrides,
                        vllm_version=resolved_version,
                    )
                    inputs.append(RequiredComputeInput(path, stem, measurement, replica, attention_path,
                                                       vllm_version=resolved_version))
    if model.get_num_gdn_layers() > 0 and not independent:
        path = substitute_input_path(config.gdn_input_file, device=replica.device,
                                     model=model.get_name(), cluster_type=role,
                                     vllm_version=resolved_version)
        inputs.append(RequiredComputeInput(path, "gdn", MeasurementType.DEVICE_EVENT, replica,
                                           vllm_version=resolved_version))
    return inputs


class MissingComputeInputsError(FileNotFoundError):
    """Complete startup diagnostic, preserved through predictor factories."""


_KIND_TO_PRODUCER_FAMILY = {
    "compute": "linear_op",
    "moe": "moe",
    "attention": "attention",
    "dsa_attention": "dsa_attention",
    "dsv4_attention": "dsv4_attention",
    "step5_attention": "step5_attention",
    "gdn": "gdn_attention",
    **{stem: "engine_step_ops" for stem in ENGINE_STEP_TABLE_STEMS},
}


def validate_required_compute_inputs(
    inputs,
    *,
    vllm_version=None,
    admission_policy=None,
    admission_snapshot=None,
):
    base_policy = (
        admission_policy
        if admission_policy is not None
        else (
            admission_snapshot.policy
            if admission_snapshot is not None
            else AdmissionPolicy.strict(expected_vllm_version=vllm_version)
        )
    )
    missing = {}
    for entry in inputs:
        if not entry.path:
            missing.setdefault(entry.path, entry)
            continue
        producer_family = _KIND_TO_PRODUCER_FAMILY.get(entry.kind)
        present, _ = has_admitted_or_present_input(
            entry.path,
            policy=base_policy,
            snapshot=admission_snapshot,
            producer_family=producer_family,
            expected_vllm_version=entry.vllm_version or vllm_version,
        )
        if not present:
            missing.setdefault(entry.path, entry)
    if not missing:
        return
    header_version = vllm_version
    if header_version is None:
        entry_versions = {
            entry.vllm_version for entry in missing.values() if entry.vllm_version is not None
        }
        if len(entry_versions) == 1:
            header_version = next(iter(entry_versions))
        elif len(entry_versions) > 1:
            header_version = "/".join(sorted(entry_versions))
        else:
            header_version = global_vars.get_vllm_version()
    lines = [f"Required compute tables are missing for vLLM {header_version}:"]
    for path, entry in missing.items():
        lines += [f"  - {path or '<empty input path>'}", f"    Profiler: {entry.profiler_command()}"]
    lines += ["Provide the required measured tables or enable dummy mode with",
              "  --random_forrest_execution_time_predictor_config_enable_dummy_mode"]
    raise MissingComputeInputsError("\n".join(lines))


def validate_manager_compute_inputs(manager):
    manager_spec = getattr(manager, "_vllm_spec", None)
    inputs = []
    for role, cluster in manager._cluster_configs.items():
        config, replica = cluster.execution_time_predictor_config, cluster.replica_config
        if config.enable_dummy_mode:
            continue
        spec = (
            getattr(cluster, "_vllm_spec", None)
            or getattr(config, "_vllm_spec", None)
            or getattr(replica, "_vllm_spec", None)
            or manager_spec
        )
        vllm_version = spec.label if spec is not None else None
        compute, attention = manager.get_training_measurement_types_for_cluster(role, replica)
        inputs += required_compute_inputs(
            role, replica, config, compute, attention, vllm_version=vllm_version,
        )
    manager_snapshot = getattr(manager, "_admission_snapshot", None)
    manager_policy = getattr(manager, "_admission_policy", None)
    validate_required_compute_inputs(
        inputs,
        vllm_version=manager_spec.label if manager_spec is not None else None,
        admission_policy=manager_policy,
        admission_snapshot=manager_snapshot,
    )


def validate_predictor_compute_inputs(role, replica, config, event_measurement_type,
                                      should_load_event, should_load_kernel_only, *, overrides=None,
                                      families=None, vllm_version=None, vllm_spec=None,
                                      admission_policy=None, admission_snapshot=None):
    """Validate exactly the families selected by the independent predictor."""
    admitted = tuple(measurement for measurement, enabled in (
        (event_measurement_type, should_load_event),
        (MeasurementType.KERNEL_ONLY, should_load_kernel_only),
    ) if enabled)
    resolved_spec = (
        vllm_spec
        if vllm_spec is not None
        else getattr(config, "_vllm_spec", None)
        or getattr(replica, "_vllm_spec", None)
    )
    resolved_version = (
        str(vllm_version)
        if vllm_version is not None
        else (resolved_spec.label if resolved_spec is not None else None)
    )
    policy = (
        admission_policy
        if admission_policy is not None
        else getattr(config, "_admission_policy", None)
        or getattr(replica, "_admission_policy", None)
    )
    snapshot = (
        admission_snapshot
        if admission_snapshot is not None
        else getattr(config, "_admission_snapshot", None)
        or getattr(replica, "_admission_snapshot", None)
    )
    validate_required_compute_inputs(
        required_compute_inputs(
            role,
            replica,
            config,
            families.compute if families else admitted,
            families.attention if families else admitted,
            overrides=overrides,
            independent=True,
            vllm_version=vllm_version,
            vllm_spec=vllm_spec,
        ),
        vllm_version=resolved_version,
        admission_policy=policy,
        admission_snapshot=snapshot,
    )

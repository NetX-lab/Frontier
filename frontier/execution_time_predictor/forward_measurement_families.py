"""Measured inputs reachable by one generic vLLM lane, including its DP peers."""

from dataclasses import dataclass

from frontier.attention.model_binding import resolve_runtime_attention_family
from frontier.config import global_vars
from frontier.config.graph_policy import engine_capture_sizes, graph_policy, replica_graph_mode, rounded_full_sizes
from frontier.config.replica_scheduler_config import (
    supports_phase_aware_thinking_profile, uses_vllm_v1_engine_scheduler,
)
from frontier.config.vllm_versions import get_vllm_simulator_spec, resolve_model_runner
from frontier.types import ClusterType, MeasurementType


@dataclass(frozen=True)
class ForwardFamilies:
    compute: tuple
    attention: tuple
    cpu: tuple

    @property
    def all(self):
        return tuple(dict.fromkeys((*self.cpu, *self.compute, *self.attention)))


def forward_families(role, replica, scheduler, event, two_stream, *, vllm_spec=None):
    """Return None for pre-0.13, PD-AF and specialized policies with their own tables."""
    resolved_spec = (
        vllm_spec
        if vllm_spec is not None
        else getattr(scheduler, "_vllm_spec", None)
        or getattr(replica, "_vllm_spec", None)
        or get_vllm_simulator_spec(global_vars.get_vllm_version())
    )
    if (not resolved_spec.uses_forward_start_agreement
            or global_vars.get_sys_arch() == "pd-af-disaggregation"
            or role not in (ClusterType.MONOLITHIC, ClusterType.DECODE, ClusterType.PREFILL)
            or not uses_vllm_v1_engine_scheduler(scheduler)):
        return None
    family = resolve_runtime_attention_family(replica.model_config).family_id
    if family in ("step5_attention", "deepseek_v4_attention"):
        return None
    mode = replica_graph_mode(replica)
    policy = graph_policy(mode)
    cached_runner = getattr(replica, "model_runner", None)
    cached_spec_label = getattr(replica, "_model_runner_spec_label", None)
    if cached_runner is not None and cached_spec_label in (None, resolved_spec.label):
        runner = cached_runner
    else:
        runner = resolve_model_runner(resolved_spec, replica)
    spec_cfg = replica.speculative_decoding_config
    width = 1 + (spec_cfg.num_speculative_tokens if spec_cfg.enabled else 0)
    capture_cap = int(scheduler.batch_size_cap)
    base_budget = int(scheduler.max_tokens_in_batch)
    sizes = engine_capture_sizes(replica, scheduler, width - 1, vllm_spec=resolved_spec)

    def dispatch(tokens, uniform):
        return policy.dispatch(tokens, sizes, uniform, capture_cap, runner, decode_width=width)[0]

    # Phases can schedule more (or fewer) tokens against the same startup captures.
    phase_limits = [(capture_cap, base_budget)]
    if (supports_phase_aware_thinking_profile(role)
            and getattr(scheduler, "enable_phase_aware_thinking_profile", False)):
        for prefix in ("hidden_phase_", "final_phase_"):
            cap = getattr(scheduler, prefix + "batch_size_cap", None)
            tokens = getattr(scheduler, prefix + "max_tokens_in_batch", None)
            phase_limits.append((capture_cap if cap is None else int(cap),
                                 base_budget if tokens is None else int(tokens)))
    phase_decode_maxes = [min(b, c * width) for c, b in phase_limits]
    decode_max = max(phase_decode_maxes)
    budget = max(b for _, b in phase_limits)

    # For each row shape a hit at the smallest feasible width establishes
    # capture; a miss at the largest establishes eager. Include intermediate
    # bucket boundaries where V2 can switch FULL to PIECEWISE or vice versa.
    boundaries = {1, width, capture_cap * width, capture_cap * width + 1,
                  *phase_decode_maxes, *(b for _, b in phase_limits)}
    buckets = set(sizes)
    if policy.uniform_decode == "FULL" and width > 1:
        buckets.update(
            rounded_full_sizes(
                sizes, width, v1=runner.name == "V1" and runner.row_rule != "request_phase",
            )
        )
    for size in buckets:
        boundaries.update((size, size + 1, ((size + width - 1) // width) * width))
    uniform_modes = {dispatch(n, width) for n in boundaries if 0 < n <= decode_max and n % width == 0}
    mixed_max = budget if role != ClusterType.DECODE else decode_max
    # At width one upstream V1 tests query length alone, even for a NIXL first tail.
    has_mixed = (role != ClusterType.DECODE or width > 1 or
                 (runner.row_rule != "query_length" and global_vars.get_kv_connector() == "nixl"))
    mixed_modes = ({dispatch(n, None) for n in boundaries if 0 < n <= mixed_max} if has_mixed else set())
    real_modes = uniform_modes | mixed_modes
    kernel = MeasurementType.KERNEL_ONLY
    if role == ClusterType.PREFILL:
        steps = {event}
    elif role == ClusterType.DECODE:
        steps = {event if mode == "none" else kernel}
    else:
        steps = {event}  # a real prefill always uses event measurements
        if uniform_modes - {"NONE"} or (width > 1 and mixed_modes - {"NONE"}):
            steps.add(kernel)
    if replica.attn_dp > 1 and replica.model_config.is_moe:
        dummy_mode = dispatch(width, width)
        if dummy_mode != "NONE":
            steps.add(kernel)  # includes an all-dummy cohort
        if dummy_mode == "NONE" or "NONE" in real_modes:
            steps.add(event)
    operators = {kernel} if two_stream else steps.copy()
    attention = operators.copy()
    if spec_cfg.enabled and role != ClusterType.PREFILL and family == "dense_attention" and "PIECEWISE" in real_modes:
        attention.add(event)

    def ordered(types):
        return tuple(t for t in (event, kernel) if t in types)

    return ForwardFamilies(ordered(operators), ordered(attention), ordered(steps))

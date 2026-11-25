"""Runtime-owned MoE load-imbalance feature construction."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

MOE_SOURCE_LOCAL_FEATURES = {
    "moe_gating_linear": ("num_tokens",),
    "moe_gating_routing_topk": ("num_tokens", "live_routing_token_count"),
    "moe_input_quantize": ("num_tokens", "live_routing_token_count"),
}


def moe_source_local_features(operator_name, *, physical_rows, live_rows):
    """Build Step position source features for the executed operator workload."""
    values = {"num_tokens": physical_rows, "live_routing_token_count": live_rows}
    return {name: values[name] for name in MOE_SOURCE_LOCAL_FEATURES[operator_name]}


# Features of the load-aware grouped-GEMM and shuffling models, in training order.
MOE_LOAD_IMBALANCE_FEATURES = (
    "total_routed_tokens",
    "num_experts_per_device",
    "hidden_dim",
    "expert_hidden_dim",
    "router_topk",
    "model_expansion_ratio",
    "tokens_per_expert_avg",
    "tokens_to_experts_ratio",
    "expert_utilization",
    "min_load_ratio",
    "load_imbalance_cv",
    "max_load_ratio",
    "load_entropy",
    "load_gini_coefficient",
)

@dataclass(frozen=True)
class MoEPredictionCoverage:
    name: str
    expert_features: tuple[str, ...] | None
    uses_count_domain: bool


MOE_PREDICTION_COVERAGES = {coverage.name: coverage for coverage in (
    MoEPredictionCoverage("physical_point", None, False),
    MoEPredictionCoverage("operator_curves", ("num_tokens", *MOE_LOAD_IMBALANCE_FEATURES), True),
)}


def moe_prediction_coverage(declaration=None):
    """Interpret absent legacy declarations without adding them to identities."""
    name = "physical_point" if declaration is None else declaration
    if not isinstance(name, str) or name not in MOE_PREDICTION_COVERAGES:
        raise ValueError(f"Unknown moe_prediction_coverage: {declaration!r}")
    return MOE_PREDICTION_COVERAGES[name]


# Features of the grouped-GEMM model when the MoE table records
# moe_align_block_size's padded token count. total_routed_tokens counts the
# lane's local rows. num_tokens_post_padded pads every expert of the EP domain,
# so at EP>1 it is a domain count: the lane's w13 and w2 GEMMs compute only the
# blocks of its local experts, and the activation and moe_sum kernels run over
# all routed rows of the domain. The two features follow the lane's work only
# under balanced routing.
MOE_GROUPED_GEMM_PADDED_FEATURES = ("total_routed_tokens", "num_tokens_post_padded")


@dataclass(frozen=True)
class MoEGroupedGEMMSchema:
    features: tuple[str, ...]
    experts_class: str | None
    uses_block_size_m_ranges: bool


_GROUPED_GEMM_SCHEMAS = {schema.features: schema for schema in (
    MoEGroupedGEMMSchema(MOE_GROUPED_GEMM_PADDED_FEATURES, None, True),
)}


def moe_grouped_gemm_schema(features, *, native_context=None, prediction_coverage=None):
    """Recognize exact ordered schemas; native physical facts never use legacy ranges."""
    schema = _GROUPED_GEMM_SCHEMAS.get(tuple(features))
    if native_context is not None:
        from frontier.execution_time_predictor.step5_cost import STEP5_NATIVE_EXPERT_SCHEMAS
        schemas = {names: MoEGroupedGEMMSchema(names, experts, False)
                   for experts, names in STEP5_NATIVE_EXPERT_SCHEMAS.items()}
        coverage = moe_prediction_coverage(prediction_coverage)
        if coverage.uses_count_domain:
            schema = (MoEGroupedGEMMSchema(tuple(features), native_context["experts_class"], False)
                      if tuple(features) == coverage.expert_features
                      and native_context["experts_class"] in STEP5_NATIVE_EXPERT_SCHEMAS else None)
        else:
            schema = schemas.get(tuple(features))
    if native_context is not None and (schema is None or schema.experts_class is None
            or schema.experts_class != native_context["experts_class"]
            or native_context["physical_scope"] != "native_experts_inclusive"):
        raise ValueError("MoE feature schema conflicts with the actual selected native expert")
    return schema


def moe_native_binding_context(context):
    """Keep selector/source identity in models; per-point layouts stay in coverage rows."""
    binding = {name: value for name, value in context.items() if name not in {
        "activation_layout", "scale_layout", "source_activation_layout", "source_scale_layout",
        "native_padding", "workspace_shapes", "native_facts", "collective_tensors"}}
    layouts = {}
    for name in ("activation_layout", "scale_layout", "source_activation_layout", "source_scale_layout"):
        if name in context:
            layout = context[name]
            layouts[name] = None if layout is None else dict(columns=layout["shape"][1:],
                dtype=layout["dtype"], element_size=layout["element_size"])
    if layouts:
        binding["tensor_layouts"] = layouts
    return binding


def moe_physical_row_receipts(frame):
    """Retain producer inputs/layouts separately from invariant estimator identity."""
    columns = [name for name in ("routing_input", "native_context", "moe_source_lane_id",
        "moe_ep_rank", "moe_frame_scope", "num_tokens", "total_routed_tokens") if name in frame]
    rows = frame[columns].drop_duplicates().astype(object)
    return tuple(rows.where(rows.notna(), None).to_dict("records"))


def num_tokens_post_padded(expert_token_counts: Sequence[int], block_size_m: int) -> int:
    """Routed tokens after padding each expert's tokens to a multiple of BLOCK_SIZE_M."""
    return sum(-(-int(count) // block_size_m) * block_size_m for count in expert_token_counts)


def block_size_m_for_tokens(block_size_m_ranges: Sequence[tuple[int, int, int]], num_tokens: int) -> int:
    """vLLM's BLOCK_SIZE_M at ``num_tokens`` from the profiled kernel-config ranges.

    ``block_size_m_ranges`` holds sorted, contiguous ``(first_num_tokens,
    last_num_tokens, block_size_m)`` ranges from 1 token to the largest
    profiled ``num_tokens`` of the MoE table the grouped-GEMM model was
    trained on.
    """
    largest_profiled_tokens = block_size_m_ranges[-1][1]
    if num_tokens > largest_profiled_tokens:
        raise ValueError(
            f"grouped GEMM at {num_tokens} tokens is above the largest profiled MoE row "
            f"({largest_profiled_tokens} tokens), so its BLOCK_SIZE_M is unknown"
        )
    index = bisect.bisect_right(block_size_m_ranges, num_tokens, key=lambda token_range: token_range[0]) - 1
    return block_size_m_ranges[index][2]


@dataclass
class MoELoadImbalanceInput:
    """Feature input shared by runtime prediction and offline MoE profiling.

    The class contains deterministic feature derivation only. Profiling
    sampling configuration and benchmark execution remain in
    ``frontier.profiling.moe``.
    """

    num_tokens: int
    num_experts_per_device: int
    hidden_dim: int
    expert_hidden_dim: int
    router_topk: int
    load_distribution: str = "uniform"
    expert_token_counts: Optional[List[int]] = None
    seed: Optional[int] = None
    tensor_parallel_size: int = 1

    def __post_init__(self) -> None:
        """Generate a uniform routing distribution when counts are omitted."""
        if self.expert_token_counts is None:
            total_routed_tokens = self.num_tokens * self.router_topk
            tokens_per_expert = total_routed_tokens // self.num_experts_per_device
            remainder = total_routed_tokens % self.num_experts_per_device
            self.expert_token_counts = [
                tokens_per_expert
            ] * self.num_experts_per_device
            for index in range(remainder):
                self.expert_token_counts[index] += 1

    @property
    def total_routed_tokens(self) -> int:
        """Return the total number of tokens after top-k routing."""
        return sum(self.expert_token_counts)

    @property
    def tokens_per_expert_avg(self) -> float:
        """Return the average routed-token count per expert."""
        return self.total_routed_tokens / self.num_experts_per_device

    @property
    def model_expansion_ratio(self) -> float:
        """Return expert hidden dimension divided by model hidden dimension."""
        return self.expert_hidden_dim / self.hidden_dim

    @property
    def tokens_to_experts_ratio(self) -> float:
        """Return routed-token density per expert."""
        return self.total_routed_tokens / self.num_experts_per_device

    @property
    def expert_utilization(self) -> float:
        """Return the fraction of experts with non-zero load."""
        counts = np.array(self.expert_token_counts)
        active_experts = np.sum(counts > 0)
        return float(active_experts / self.num_experts_per_device)

    @property
    def min_load_ratio(self) -> float:
        """Return minimum expert load divided by average load."""
        counts = np.array(self.expert_token_counts)
        mean = counts.mean()
        return float(counts.min() / mean) if mean > 0 else 0.0

    @property
    def load_imbalance_cv(self) -> float:
        """Return the coefficient of variation of expert loads."""
        counts = np.array(self.expert_token_counts)
        mean = counts.mean()
        std = counts.std()
        return float(std / mean) if mean > 0 else 0.0

    @property
    def max_load_ratio(self) -> float:
        """Return maximum expert load divided by average load."""
        counts = np.array(self.expert_token_counts)
        mean = counts.mean()
        return float(counts.max() / mean) if mean > 0 else 0.0

    @property
    def load_entropy(self) -> float:
        """Return Shannon entropy of the expert-load distribution."""
        counts = np.array(self.expert_token_counts, dtype=float)
        total = counts.sum()
        if total == 0:
            return 0.0
        probabilities = counts / total
        probabilities = probabilities + 1e-12
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-12))
        return float(entropy)

    @property
    def load_gini_coefficient(self) -> float:
        """Return the Gini coefficient of expert loads."""
        counts = np.array(self.expert_token_counts, dtype=float)
        sorted_counts = np.sort(counts)
        num_experts = len(sorted_counts)
        total = sorted_counts.sum()
        if total == 0:
            return 0.0
        gini = (
            2 * np.sum((np.arange(num_experts) + 1) * sorted_counts)
        ) / (num_experts * total) - (num_experts + 1) / num_experts
        return float(gini)

    def to_features_dict(self) -> dict:
        """Return the feature vector consumed by grouped-GEMM predictors."""
        return {
            "total_routed_tokens": self.total_routed_tokens,
            "num_experts_per_device": self.num_experts_per_device,
            "hidden_dim": self.hidden_dim,
            "expert_hidden_dim": self.expert_hidden_dim,
            "router_topk": self.router_topk,
            "model_expansion_ratio": self.model_expansion_ratio,
            "tokens_per_expert_avg": self.tokens_per_expert_avg,
            "tokens_to_experts_ratio": self.tokens_to_experts_ratio,
            "expert_utilization": self.expert_utilization,
            "min_load_ratio": self.min_load_ratio,
            "load_imbalance_cv": self.load_imbalance_cv,
            "max_load_ratio": self.max_load_ratio,
            "load_entropy": self.load_entropy,
            "load_gini_coefficient": self.load_gini_coefficient,
            "load_distribution": self.load_distribution,
            "seed": self.seed,
        }

    def __str__(self) -> str:
        """Return a concise human-readable description."""
        return (
            f"MoELoadImbalanceInput("
            f"num_tokens={self.num_tokens}, "
            f"num_experts={self.num_experts_per_device}, "
            f"distribution={self.load_distribution}, "
            f"cv={self.load_imbalance_cv:.3f}, "
            f"gini={self.load_gini_coefficient:.3f})"
        )


def moe_operator_curve_features(*, physical_rows, expert_token_counts, hidden_dim,
                                expert_hidden_dim, router_topk):
    """Derive the curve estimator's ordered features from explicit local counts."""
    counts = tuple(expert_token_counts)
    if (type(physical_rows) is not int or physical_rows <= 0 or not counts
            or any(type(count) is not int or count < 0 for count in counts)):
        raise ValueError("MoE operator curves require positive physical width and ordered nonnegative integer counts")
    values = MoELoadImbalanceInput(num_tokens=physical_rows,
        num_experts_per_device=len(counts), hidden_dim=hidden_dim,
        expert_hidden_dim=expert_hidden_dim, router_topk=router_topk,
        expert_token_counts=list(counts)).to_features_dict()
    return {"num_tokens": physical_rows, **{name: values[name] for name in MOE_LOAD_IMBALANCE_FEATURES}}

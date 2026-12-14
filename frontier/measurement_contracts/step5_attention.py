"""Pure-CPU Step-5 attention operator contract metadata."""

from __future__ import annotations

from frontier.attention.families import STEP5_ATTENTION_FAMILY

OPERATOR_NAMES = tuple(op.name for op in STEP5_ATTENTION_FAMILY.profiling_ops())


def operator_contracts(config, layer_id: int, tp: int) -> dict[str, dict]:
    """Return typed Step-5 attention operator contract payloads keyed by operator name."""
    family = STEP5_ATTENTION_FAMILY.family_id
    return {
        name: {
            "profile_id": config.get_model_architecture_profile().profile_id,
            "operator_family_id": family,
            "operator_family_ids": [family],
            "layer_kind": None,
            "dimension_source": None,
            "effective_ffn_width": None,
            "tensor_parallel_mode": "attention_tp",
            "expert_parallel_mode": "off",
            "selected_expert_parallel_size": None,
            "tensor_parallel_sizes": [tp],
            "selected_tensor_parallel_size": tp,
            "selected_padded_ffn_width": None,
            "global_layer_id": layer_id,
        }
        for name in OPERATOR_NAMES
    }


__all__ = [
    "OPERATOR_NAMES",
    "operator_contracts",
]

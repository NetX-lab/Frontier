"""Tensor shapes one rank sees in one operator call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from frontier.attention.model_binding import resolve_attention_head_partition
from frontier.config.precision_type import PrecisionType

if TYPE_CHECKING:
    from frontier.config.model_config import BaseModelConfig


@dataclass(frozen=True)
class OperatorDimensions:
    """The model, TP size and precision that fix one operator call's tensor shapes on one rank.

    ``tensor_parallel_size`` is the TP size of the operator's own domain
    (attention, FFN or MoE, as its ``tp_mode`` in the operator registry says)
    and 1 for a replicated operator. ``precision`` is the operator's precision
    from the quantization settings: the precision of its weights and of its
    arithmetic. Activations stay in the model's own precision.
    """

    model: BaseModelConfig
    tensor_parallel_size: int
    precision: PrecisionType

    @property
    def hidden_size(self) -> int:
        return self.model.embedding_dim

    @property
    def weight_bytes(self) -> float:
        """Bytes of one weight element."""
        return self.precision.bytes_per_element

    @property
    def activation_bytes(self) -> float:
        """Bytes of one activation element."""
        return self.model.get_default_precision().bytes_per_element

    @property
    def local_query_width(self) -> int:
        """Elements of one token's query heads on this rank."""
        return self.model.num_q_heads // self.tensor_parallel_size * self.model.get_head_dim()

    @property
    def local_kv_width(self) -> int:
        """Elements of one token's key heads on this rank; the value heads have the same width."""
        local_kv_heads, _ = resolve_attention_head_partition(
            self.model.num_kv_heads, self.tensor_parallel_size
        )
        return local_kv_heads * self.model.get_head_dim()

    def local_ffn_width(self, operator_name: str) -> int:
        """Intermediate width on this rank of the FFN layer kind that ``operator_name`` belongs to."""
        contract = self.model.get_model_architecture_profile().resolve_layer_contract(
            self.model,
            operator_name=operator_name,
            tensor_parallel_size=self.tensor_parallel_size,
        )
        return contract.effective_ffn_width // self.tensor_parallel_size

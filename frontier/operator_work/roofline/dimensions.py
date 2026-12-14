"""Tensor shapes one rank sees in one operator call."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from frontier.attention.model_binding import resolve_attention_head_partition
from frontier.config.precision_type import PrecisionType

if TYPE_CHECKING:
    from frontier.config.model_config import BaseModelConfig

# Weight precisions no listed device computes in. A kernel expands such weights
# as it reads them and computes in the model's own precision.
_PRECISIONS_OF_STORED_WEIGHTS_ONLY = (PrecisionType.FP4,)


@dataclass(frozen=True)
class OperatorDimensions:
    """The model, TP size and precision that fix one operator call's tensor shapes on one rank.

    ``tensor_parallel_size`` is the TP size of the operator's own domain
    (attention, FFN or MoE, as its ``tp_mode`` in the operator registry says)
    and 1 for a replicated operator. ``precision`` is the operator's precision
    from the quantization settings: the precision of its weights, and of its
    arithmetic unless ``arithmetic_precision`` says otherwise. Activations stay
    in the model's own precision; ``output_precision`` is set for an operator
    that writes its output in another one.
    """

    model: BaseModelConfig
    tensor_parallel_size: int
    precision: PrecisionType
    output_precision: PrecisionType | None = None
    _local_ffn_widths: dict[str, int] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    @property
    def hidden_size(self) -> int:
        return self.model.embedding_dim

    @property
    def weight_bytes(self) -> float:
        """Bytes of one weight element."""
        return self.precision.bytes_per_element

    @property
    def arithmetic_precision(self) -> PrecisionType:
        """Precision whose peak rate of the device the operator's arithmetic takes."""
        if self.precision in _PRECISIONS_OF_STORED_WEIGHTS_ONLY:
            return self.model.get_default_precision()
        return self.precision

    @property
    def activation_bytes(self) -> float:
        """Bytes of one activation element."""
        return self.model.get_default_precision().bytes_per_element

    @property
    def output_bytes(self) -> float:
        """Bytes of one output element."""
        if self.output_precision is None:
            return self.activation_bytes
        return self.output_precision.bytes_per_element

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
        if type(operator_name) is str:
            cached_width = self._local_ffn_widths.get(operator_name)
            if cached_width is not None:
                return cached_width
        contract = self.model.get_model_architecture_profile().resolve_layer_contract(
            self.model,
            operator_name=operator_name,
            tensor_parallel_size=self.tensor_parallel_size,
        )
        local_width = contract.effective_ffn_width // self.tensor_parallel_size
        if type(operator_name) is str:
            self._local_ffn_widths[operator_name] = local_width
        return local_width

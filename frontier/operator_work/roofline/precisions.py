"""Precision of each operator's tensors in a roofline run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from frontier.attention.families import STEP5_ATTENTION_FAMILY
from frontier.attention.step5 import describe_step5_layer
from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.operators import ROOFLINE_OPERATORS
from frontier.operators.binding import build_operator_manifest

if TYPE_CHECKING:
    from frontier.config.model_config import BaseModelConfig
    from frontier.config.quantization_manager import QuantizationManager
    from frontier.types import ClusterType

_ROUTER_PROJECTION = "moe_gating_linear"
_ROUTER_SELECTION = "moe_gating_routing_topk"
# The router's projection writes the logits in the precision its top-k selection reads.
_OPERATOR_READING_THE_OUTPUT = {_ROUTER_PROJECTION: _ROUTER_SELECTION}
# Operators whose weight is a layer norm's, which a model config can give its own ``norm_dtype``.
_LAYER_NORMS = ("input_layernorm", "post_attention_layernorm")


def _step5_router_precisions(model: BaseModelConfig) -> dict[str, PrecisionType]:
    """Router precisions of a Step5 model, which its layer description declares.

    The quantization settings of a Step5 model hold its FP8 projections only.
    """
    families = {spec.family_id for spec in model.get_layer_attention_specs()}
    if STEP5_ATTENTION_FAMILY.family_id not in families:
        return {}
    for layer_id in range(model.num_layers):
        layer = describe_step5_layer(
            model, layer_id, attention_tp_size=1, moe_tp_size=1, expert_parallel_size=1
        )
        for projection in layer.projections:
            if projection.operator_name == _ROUTER_PROJECTION:
                return {
                    _ROUTER_PROJECTION: projection.weight_precision,
                    _ROUTER_SELECTION: layer.router_precision,
                }
    return {}


class OperatorPrecisions:
    """Precision of each operator of one model on one cluster role.

    An operator takes the precision the quantization settings hold under its
    own name, else the one under the precision name its layer manifest gives
    it, which operators of one family can share. A layer norm without an entry
    of its own takes the model's ``norm_dtype`` when the model sets one. An
    operator outside the quantization settings takes the model's default
    precision.
    """

    def __init__(
        self,
        model: BaseModelConfig,
        quantization: QuantizationManager,
        cluster_type: ClusterType | None = None,
    ) -> None:
        self._model = model
        self._quantization = quantization
        self._cluster_type = cluster_type
        # A model whose layers differ in their operators has a manifest per layer only.
        self._shared_names = {
            operator.profiling_name(): operator.precision_name()
            for layer_id in range(model.num_layers)
            for binding in build_operator_manifest(model, global_layer_id=layer_id).family_bindings
            for operator in binding.family.operators
        }
        self._step5_router = _step5_router_precisions(model)

    def of(self, operator: str) -> PrecisionType:
        if ROOFLINE_OPERATORS[operator].outside_quantization_settings:
            return self._model.get_default_precision()
        if operator in self._step5_router:
            return self._step5_router[operator]
        if self._quantization.has_explicit_precision(operator, self._cluster_type):
            return self._quantization.get_precision(operator, self._cluster_type)
        if operator in _LAYER_NORMS and self._model.norm_dtype is not None:
            return PrecisionType.from_torch_dtype(self._model.norm_dtype)
        return self._quantization.get_precision(
            self._shared_names.get(operator, operator), self._cluster_type
        )

    def dimensions(self, operator: str, tensor_parallel_size: int) -> OperatorDimensions:
        reader = _OPERATOR_READING_THE_OUTPUT.get(operator)
        return OperatorDimensions(
            self._model,
            tensor_parallel_size,
            self.of(operator),
            output_precision=None if reader is None else self.of(reader),
        )

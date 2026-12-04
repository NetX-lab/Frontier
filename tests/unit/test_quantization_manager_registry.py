import pytest
from types import SimpleNamespace

import frontier.attention as attention_package
import frontier.config.quantization_manager as quantization_manager_module
from frontier.attention.ops import (
    AttentionFamilySpec,
    AttentionMemoryLayout,
    AttentionOperatorRole,
    AttentionOperatorSpec,
    AttentionPhase,
)

from frontier.operators.spec import ResourceClass
from frontier.config.quantization_manager import QuantizationManager
from tests.unit.structural_pd_harness import DSA_FIXTURE_NAME, bind_dsa_model_fixture


def _dense_operator(
    name: str,
    role: AttentionOperatorRole,
    execution_time_attr: str,
) -> AttentionOperatorSpec:
    return AttentionOperatorSpec(
        name=name,
        role=role,
        resource_class=(
            ResourceClass.MEMORY
            if role is AttentionOperatorRole.CACHE_WRITE
            else ResourceClass.COMP
        ),
        phases=(AttentionPhase.PREFILL, AttentionPhase.DECODE),
        execution_time_attr=execution_time_attr,
    )


def test_default_quantization_registry_derives_dense_attention_ops_from_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renamed_dense_family = AttentionFamilySpec(
        family_id="dense_attention",
        display_name="Renamed Dense Attention",
        supported_variants=("gqa",),
        operators=(
            _dense_operator(
                "quant_cache",
                AttentionOperatorRole.CACHE_WRITE,
                "attention_kv_cache_save_execution_time",
            ),
            _dense_operator(
                "quant_prefill",
                AttentionOperatorRole.PREFILL_KERNEL,
                "attention_prefill_execution_time",
            ),
            _dense_operator(
                "quant_decode",
                AttentionOperatorRole.DECODE_KERNEL,
                "attention_decode_execution_time",
            ),
        ),
        memory_layout=AttentionMemoryLayout.DENSE_KV,
        dense_compatible=True,
        requires_runtime_kv_helpers=False,
    )
    monkeypatch.setattr(
        quantization_manager_module,
        "DENSE_ATTENTION_FAMILY",
        renamed_dense_family,
    )
    QuantizationManager.reset()
    try:
        manager = QuantizationManager()
        compute_ops = set(manager.get_supported_operations()["compute_operations"])
        assert {"quant_cache", "quant_prefill", "quant_decode"}.issubset(
            compute_ops
        )
        assert not {
            "attn_kv_cache_save",
            "attn_prefill",
            "attn_decode",
        } & compute_ops
    finally:
        QuantizationManager.reset()


def test_default_quantization_registry_derives_all_enabled_attention_family_ops() -> None:
    from frontier.attention.families import iter_execution_enabled_families

    QuantizationManager.reset()
    try:
        manager = QuantizationManager()
        compute_ops = set(manager.get_supported_operations()["compute_operations"])
        expected_attention_ops = {
            operator.name
            for family in iter_execution_enabled_families()
            for operator in family.profiling_ops()
        }

        assert expected_attention_ops.issubset(compute_ops)
        for op_name in expected_attention_ops:
            assert manager.is_compute_operation(op_name)
            assert manager.get_precision(op_name).name == "FP16"
    finally:
        QuantizationManager.reset()


def test_precision_metadata_excludes_inactive_gdn_operations_for_dense_model() -> None:
    """Dense simulations must not gain hybrid-only metadata rows."""

    QuantizationManager.reset()
    try:
        manager = QuantizationManager()
        dense_model = SimpleNamespace(
            get_default_precision=lambda: quantization_manager_module.PrecisionType.FP16,
            get_name=lambda: "dense-fixture",
            torch_dtype="float16",
            quantization_config=None,
            get_quant_signature=lambda: "none",
        )
        manager.configure_from_model_config(dense_model)
        names = {row["operation"] for row in manager.get_operation_precision_metadata()}
        assert not {"gdn_core_prefill", "gdn_core_decode", "gdn_input_projections", "gdn_output_projection"} & names
    finally:
        QuantizationManager.reset()


def test_precision_metadata_includes_gdn_operations_for_hybrid_model() -> None:
    QuantizationManager.reset()
    try:
        manager = QuantizationManager()
        hybrid_model = SimpleNamespace(
            get_default_precision=lambda: quantization_manager_module.PrecisionType.FP16,
            get_name=lambda: "hybrid-fixture",
            torch_dtype="float16",
            quantization_config=None,
            get_quant_signature=lambda: "none",
            get_num_gdn_layers=lambda: 1,
        )
        manager.configure_from_model_config(hybrid_model)
        names = {row["operation"] for row in manager.get_operation_precision_metadata()}
        assert {"gdn_core_prefill", "gdn_core_decode", "gdn_input_projections", "gdn_output_projection"} <= names
    finally:
        QuantizationManager.reset()


def test_optional_quantized_operations_none_preserves_config_hash_identity() -> None:
    QuantizationManager.reset()
    try:
        manager = QuantizationManager()
        model = SimpleNamespace(
            get_default_precision=lambda: quantization_manager_module.PrecisionType.BF16,
            get_name=lambda: "moe-fixture",
            torch_dtype="bfloat16",
            quantization_config=SimpleNamespace(
                quant_method=None,
                to_dict=lambda: {
                    "quant_method": None,
                    "activation_scheme": None,
                    "is_checkpoint_fp8_serialized": False,
                    "weight_block_size": None,
                    "ignored_layers": [],
                    "quantized_operations": None,
                },
            ),
            get_quant_signature=lambda: "none",
        )
        manager.configure_from_model_config(model)
        assert "quantized_operations" not in manager._config["quantization_config"]
    finally:
        QuantizationManager.reset()


@pytest.mark.parametrize(
    ("model_name", "shared_expert_precision"),
    [
        # vLLM passes the model quant_config to these models' shared experts
        # and their checkpoints do not exclude them.
        ("deepseek-v3", "FP8"),
        ("step-moe", "FP8"),
        # An explicit operation list keeps shared experts at the model dtype.
        ("Qwen3.8-2.4T-A95B-Quark-MXFP4", "BF16"),
    ],
)
def test_shared_expert_projections_follow_model_quantization(
    model_name: str, shared_expert_precision: str
) -> None:
    from frontier.config import BaseModelConfig

    QuantizationManager.reset()
    try:
        manager = QuantizationManager()
        manager.configure_from_model_config(BaseModelConfig.create_from_name(model_name))
        for operation in ("share_expert_up_proj", "share_expert_down_proj"):
            assert manager.get_precision(operation).name == shared_expert_precision
        assert manager.get_precision("share_expert_act").name == "BF16"
    finally:
        QuantizationManager.reset()


def test_attention_package_keeps_trace_mapper_lazy_export_after_config_import() -> None:
    from frontier.attention import get_attention_trace_op_times

    assert attention_package.get_attention_trace_op_times.__name__ == (
        "get_attention_trace_op_times"
    )
    assert get_attention_trace_op_times.__name__ == "get_attention_trace_op_times"


@pytest.mark.parametrize(
    "model_name",
    ["meta-llama/Llama-2-7b-hf", "deepseek-v3", DSA_FIXTURE_NAME, "stepfun-ai/Step-5-Preview"],
)
def test_selected_family_precision_metadata_follows_the_configured_attention_family(
    model_name: str, monkeypatch: pytest.MonkeyPatch
):
    from pathlib import Path
    from frontier.config import BaseModelConfig

    if model_name == DSA_FIXTURE_NAME:
        bind_dsa_model_fixture(monkeypatch)
        monkeypatch.chdir(Path(__file__).resolve().parents[2])

    QuantizationManager.reset()
    try:
        manager = QuantizationManager()
        model = BaseModelConfig.create_from_name(model_name)
        manager.configure_from_model_config(model)
        selected = model.get_attention_family().family_id
        names = {row["operation"] for row in manager.get_operation_precision_metadata()}
        for family_id, family_ops in QuantizationManager._SELECTED_FAMILY_OPERATION_NAMES.items():
            assert family_ops & names == (family_ops if family_id == selected else set())
        # Reconfiguring the singleton must not leak the previous family's operations.
        manager.configure_from_model_config(BaseModelConfig.create_from_name("meta-llama/Llama-2-7b-hf"))
        names = {row["operation"] for row in manager.get_operation_precision_metadata()}
        for family_ops in QuantizationManager._SELECTED_FAMILY_OPERATION_NAMES.values():
            assert not family_ops & names
    finally:
        QuantizationManager.reset()

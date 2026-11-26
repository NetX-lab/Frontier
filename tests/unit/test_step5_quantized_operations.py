"""Step's checkpoint identity is distinct from its manager's operation selector."""

from hashlib import sha256

import pytest

from frontier.config import BaseModelConfig, QuantizationManager

STEP5 = "stepfun-ai/Step-5-Preview"


def _precision_result(manager):
    rows = manager.get_operation_precision_metadata()
    assert {r["precision"] for r in rows} == {"FP8", "BF16"}
    return (
        {r["operation"] for r in rows if r["precision"] == "FP8"},
        manager.get_custom_operation_count(), manager.get_config_hash(),
    )


@pytest.fixture
def manager():
    QuantizationManager.reset()
    yield QuantizationManager()
    QuantizationManager.reset()


def test_step_manager_uses_checkpoint_without_changing_model_signature(manager):
    model = BaseModelConfig.create_from_name(STEP5)
    manager.configure_from_model_config(model)
    assert _precision_result(manager) == (
        {"moe_grouped_gemm"}, 1, "10c7602b15940e67ac7882a927ca9c2b8d0f77eb0d4893b060fbb77fb692c25d",
    )
    assert model.quantization_config.quantized_operations is None
    assert sha256(model.get_quant_signature().encode()).hexdigest() == (
        "a28404ccacecc9831881e618e3b385a41eb2e2e6819162048715ee829822229a"
    )

    # Make just one dense down projection eligible in the checkpoint.
    model.quantization_config.ignored_layers.remove("model.layers.0.mlp.down_proj")
    manager.configure_from_model_config(model)
    assert _precision_result(manager)[0] == {"moe_grouped_gemm", "mlp_down_proj"}


def test_step_profiler_and_simulator_manager_agree(manager):
    pytest.importorskip("torch")
    from frontier.profiling.common.utils import configure_quantization_manager_for_model_name

    manager.configure_from_model_config(BaseModelConfig.create_from_name(STEP5))
    simulator_result = _precision_result(manager)
    manager.load_config(None)
    configure_quantization_manager_for_model_name(STEP5)
    assert _precision_result(manager) == simulator_result
    assert simulator_result[0] == {"moe_grouped_gemm"}

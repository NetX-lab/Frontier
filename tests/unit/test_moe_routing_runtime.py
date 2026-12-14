from __future__ import annotations

import pytest

from frontier.moe_routing_runtime import (
    STANDARD_MOE_GATING_ROUTING_RUNTIME_PATH,
    UNIFORM_MOE_GATING_ROUTING_RUNTIME_PATH,
    resolve_moe_gating_routing_runtime_path,
)


@pytest.mark.parametrize("distribution_type", ["balanced", "skewed", "zipf"])
def test_structured_distributions_use_standard_runtime_path(
    distribution_type: str,
) -> None:
    assert (
        resolve_moe_gating_routing_runtime_path(distribution_type)
        == STANDARD_MOE_GATING_ROUTING_RUNTIME_PATH
    )


def test_random_distribution_uses_uniform_runtime_path() -> None:
    assert (
        resolve_moe_gating_routing_runtime_path("random")
        == UNIFORM_MOE_GATING_ROUTING_RUNTIME_PATH
    )


def test_removed_routing_mode_values_fail_fast() -> None:
    with pytest.raises(ValueError, match="moe_routing_distribution_type"):
        resolve_moe_gating_routing_runtime_path("simulation")


@pytest.mark.parametrize("distribution", ["balanced", "random", "skewed", "zipf"])
def test_requested_router_kernel_is_not_the_workload_distribution(distribution):
    assert (
        resolve_moe_gating_routing_runtime_path(
            distribution, requested_runtime_path="grouped_topk_sigmoid",
        )
        == "grouped_topk_sigmoid"
    )


@pytest.mark.parametrize(("distribution", "runtime_path", "message"), [
    ("skewed", "balanced_topk", "balanced_topk requires"),
    ("balanced", "position_cyclic", "position_cyclic requires"),
    ("position_cyclic", "standard_fused_topk", "requires routing_runtime_path='position_cyclic'"),
])
def test_runtime_path_must_agree_with_the_distribution(distribution, runtime_path, message):
    with pytest.raises(ValueError, match=message):
        resolve_moe_gating_routing_runtime_path(distribution, requested_runtime_path=runtime_path)


def test_every_distribution_default_path_is_a_known_router_kernel():
    from frontier.moe_routing_policy import ROUTING_COUNT_POLICIES
    from frontier.moe_routing_runtime import MOE_GATING_ROUTING_RUNTIME_PATHS
    for distribution, policy in ROUTING_COUNT_POLICIES.items():
        assert MOE_GATING_ROUTING_RUNTIME_PATHS[policy.runtime_path] in (None, distribution)


def test_grouped_router_parameters_come_from_model_config(monkeypatch):
    from frontier.profiling.common.model_config import ModelConfig
    from tests.unit.structural_pd_harness import DSA_FIXTURE_NAME, bind_dsa_model_fixture
    bind_dsa_model_fixture(monkeypatch)
    model = ModelConfig.from_model_name(DSA_FIXTURE_NAME)
    assert (model.n_group, model.topk_group, model.scoring_func) == (1, 1, "sigmoid")
    assert model.norm_topk_prob is True
    assert model.routed_scaling_factor == 2.5


def test_position_policy_resolves_before_parent_initialization(monkeypatch):
    from frontier.config import global_vars
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
    from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
    from tests.unit.predictor_cache_fixtures import predictor_fixture_config
    assert resolve_moe_gating_routing_runtime_path("position_cyclic") == "position_cyclic"
    kwargs = predictor_fixture_config()
    kwargs["replica_config"].moe_routing_distribution_type = "position_cyclic"
    monkeypatch.setattr(global_vars, "SYS_ARCH", "co-location")
    monkeypatch.setattr(SklearnExecutionTimePredictor, "__init__", lambda *a, **k: pytest.fail("Unsupported scope reached parent init"))
    with pytest.raises(ValueError, match="only Step P/D"):
        class SourcePredictor(SklearnMoEExecutionTimePredictor):
            def _get_estimator(self):
                pytest.fail("Unsupported scope must not train")
            def _get_grid_search_params(self):
                return {}
        SourcePredictor(**kwargs)

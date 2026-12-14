"""Release-readiness regression tests for the co-location review findings."""

from __future__ import annotations

from pathlib import Path
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
COLOCATION_SCRIPTS = [
    REPO_ROOT / "examples/architecture/co-location/offline/dense_model_basic.sh",
    REPO_ROOT / "examples/architecture/co-location/offline/moe_model_basic.sh",
    REPO_ROOT / "examples/architecture/co-location/offline/thinking_mode_basic.sh",
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("script", COLOCATION_SCRIPTS, ids=lambda p: p.name)
def test_colocation_examples_prepend_repo_root_to_existing_pythonpath(script: Path) -> None:
    content = _read(script)

    assert 'REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"' in content
    assert 'export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"' in content
    assert 'export PYTHONPATH="${PYTHONPATH:-' not in content


def test_readme_quick_start_calls_out_collective_sim_prerequisite() -> None:
    content = _read(REPO_ROOT / "README.md")

    assert "--cc_backend_config_type analytical" in content
    assert "--cc_backend_config_type collective_sim" in content
    assert "frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp" in content


def test_docs_explain_kaleido_is_png_only_optional_dependency() -> None:
    content = _read(REPO_ROOT / "README.md") + "\n" + _read(REPO_ROOT / "examples/README.md")

    assert "kaleido" in content.lower()
    assert "PNG" in content
    assert "CSV/JSON" in content


def test_dummy_mode_does_not_load_profiling_metadata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from frontier.config import (
        MetricsConfig,
        RandomForrestExecutionTimePredictorConfig,
        ReplicaConfig,
        VllmV1SchedulerConfig,
    )
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )
    from frontier.types import ClusterType

    class _DummyPredictor(SklearnExecutionTimePredictor):
        def _get_estimator(self):
            return None

        def _get_grid_search_params(self):
            return {}

    def fail_if_metadata_is_loaded(self) -> None:  # noqa: ANN001
        raise AssertionError("dummy mode must not load profiling metadata files")

    for method_name in [
        "_initialize_pp_stage_boundary_lookup",
        "_initialize_pp_receiver_head_lookup",
        "_initialize_pp_producer_send_path_lookup",
        "_initialize_pp_prefill_consumer_active_lookup",
    ]:
        monkeypatch.setattr(_DummyPredictor, method_name, lambda self: None)
    monkeypatch.setattr(
        _DummyPredictor,
        "_register_profiling_metadata_from_files",
        fail_if_metadata_is_loaded,
    )

    predictor_config = RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=True)
    replica_config = ReplicaConfig(
        model_name="meta-llama/Llama-2-7b-hf",
        device="a100",
        network_device="a100_pairwise_nvlink",
        attn_tensor_parallel_size=2,
    )
    metrics_config = MetricsConfig(output_dir=str(tmp_path / "sim_out"))
    scheduler_config = VllmV1SchedulerConfig()

    _DummyPredictor(
        predictor_config=predictor_config,
        replica_config=replica_config,
        replica_scheduler_config=scheduler_config,
        metrics_config=metrics_config,
        cluster_type=ClusterType.MONOLITHIC,
        training_file_paths=None,
    )


def test_non_dummy_shared_model_manager_registers_profiling_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from frontier.config import (
        MetricsConfig,
        RandomForrestExecutionTimePredictorConfig,
        ReplicaConfig,
        VllmV1SchedulerConfig,
    )
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )
    from frontier.types import ClusterType

    class _DummyPredictor(SklearnExecutionTimePredictor):
        def _get_estimator(self):
            return None

        def _get_grid_search_params(self):
            return {}

    class _FakeModelManager:
        def get_gdn_predictor(self, cluster_type: ClusterType) -> None:
            return None

        def get_models(self) -> dict[str, dict[str, object]]:
            return {"eager": {}, "kernel_only": {}}

        def get_models_for_cluster(self, cluster_type: ClusterType) -> dict[str, dict[str, object]]:
            return {"eager": {}, "kernel_only": {}}

    metadata_calls = []

    for method_name in [
        "_initialize_pp_stage_boundary_lookup",
        "_initialize_pp_receiver_head_lookup",
        "_initialize_pp_producer_send_path_lookup",
        "_initialize_pp_prefill_consumer_active_lookup",
    ]:
        monkeypatch.setattr(_DummyPredictor, method_name, lambda self: None)
    monkeypatch.setattr(
        _DummyPredictor,
        "_predict_from_models_for_family",
        lambda self, measurement_type, models: {},
    )
    monkeypatch.setattr(
        _DummyPredictor,
        "_register_profiling_metadata_from_files",
        lambda self: metadata_calls.append(True),
    )

    predictor_config = RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=False)
    replica_config = ReplicaConfig(
        model_name="meta-llama/Llama-2-7b-hf",
        device="a100",
        network_device="a100_pairwise_nvlink",
        attn_tensor_parallel_size=2,
    )
    metrics_config = MetricsConfig(output_dir=str(tmp_path / "sim_out"))
    scheduler_config = VllmV1SchedulerConfig()

    _DummyPredictor(
        predictor_config=predictor_config,
        replica_config=replica_config,
        replica_scheduler_config=scheduler_config,
        metrics_config=metrics_config,
        cluster_type=ClusterType.MONOLITHIC,
        training_file_paths=None,
        model_manager=_FakeModelManager(),
    )

    assert metadata_calls == [True]

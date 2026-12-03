"""Normal shared-manager attention fitting with explicit modality ownership."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.config import global_vars
from frontier.config.config import RandomForrestExecutionTimePredictorConfig
from frontier.config.model_config import BaseModelConfig
from frontier.execution_time_predictor.cache_io import dataset_fingerprint
from frontier.execution_time_predictor.measurement_input_paths import resolve_training_file_paths
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.step5_cost import step5_measurements_for_role
from frontier.execution_time_predictor.prediction_model_identity import (
    _serialize_selected_layer_cache_identity,
)
from frontier.provenance import AdmissionPolicy
from frontier.types import ClusterType, MeasurementType
from tests.helpers.provenance_fixtures import stage_existing_test_files
from test_step5_measured_training import _manager, _replica, _row, _scheduler, _write
from test_step5_mrv2_inputs import producer_row
from frontier.attention.step5_inputs import MRv2DummyDescriptor
from frontier.profiling.attention.step5_attn.inputs import Step5ProfileInput


@pytest.mark.parametrize("mode", ["none", "full_decode_only", "piecewise", "full_and_piecewise"])
@pytest.mark.parametrize("role", [ClusterType.PREFILL, ClusterType.DECODE,
                                  ClusterType.MONOLITHIC, ClusterType.DECODE_FFN])
def test_attention_policy_is_independent_from_generic_operator_family(mode, role):
    decode = MeasurementType.KERNEL_ONLY if mode == "none" else MeasurementType.CUDA_EVENT
    expected = {
        ClusterType.PREFILL: tuple(dict.fromkeys((MeasurementType.KERNEL_ONLY, decode))),
        ClusterType.DECODE: tuple(dict.fromkeys((MeasurementType.KERNEL_ONLY, decode))),
        ClusterType.MONOLITHIC: tuple(dict.fromkeys((MeasurementType.KERNEL_ONLY, decode))),
        ClusterType.DECODE_FFN: (),
    }
    assert step5_measurements_for_role(role, mode) == expected[role]


@pytest.mark.parametrize("mode", ["full_decode_only", "piecewise", "full_and_piecewise"])
def test_normal_manager_fits_both_required_p_attention_families(tmp_path, monkeypatch, mode):
    # This isolates attention fitting/lifetime; generic compute tables are outside its subject.
    monkeypatch.setattr(
        "frontier.execution_time_predictor.required_compute_inputs.validate_manager_compute_inputs",
        lambda *_: None,
    )
    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    path = _write(tmp_path, [_row(model, layer, context=8176) for layer in (0, 3)])
    event_dir = tmp_path / "event_attention"
    event_dir.mkdir()
    event_path = _write(event_dir, [producer_row(model, Step5ProfileInput.from_mrv2_dummy(
        layer, MRv2DummyDescriptor(1, 1, "full", None, "CPU_P_FULL_DUMMY_FIXTURE", 1),
        block_table_columns=512), duration=.321, count=17) for layer in (0, 3)],
        MeasurementType.CUDA_EVENT)
    gap = tmp_path / "kernel_gap.csv"
    pd.DataFrame({"execution_mode": ["eager", "cuda_graph"],
                  "num_tensor_parallel_workers": [8, 8],
                  "kernel_gap_us": [1., 2.]}).to_csv(gap, index=False)
    stage_existing_test_files(
        [gap],
        producer_family="kernel_gap",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
    )
    predictor_config = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False, skip_cpu_overhead_modeling=True,
        atten_input_file=str(event_path),
        atten_kernel_only_input_file=str(path), kernel_gap_input_file=str(gap),
        num_estimators=[2], max_depth=[3], min_samples_split=[2],
        k_fold_cv_splits=2, num_training_job_threads=1,
    )
    replica = _replica(model)
    replica.kv_cache_dtype = "auto"
    replica.moe_tensor_parallel_size = 1
    replica.moe_expert_parallel_size = 1
    replica.attn_dp = 4
    replica.num_pipeline_stages = 1
    replica.network_device = "cpu_fixture_network"
    replica.speculative_decoding_config = SimpleNamespace(enabled=False)
    scheduler = _scheduler()
    scheduler.get_type = lambda: "cpu_fixture_scheduler"
    cluster = SimpleNamespace(replica_config=replica, replica_scheduler_config=scheduler,
                              execution_time_predictor_config=predictor_config,
                              cc_backend_config=SimpleNamespace(get_name=lambda: "cpu_fixture_comm"))
    metrics = SimpleNamespace(cache_dir=str(tmp_path / "cache"))
    monkeypatch.setattr(global_vars, "SYS_ARCH", "pd-disaggregation")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", mode)
    calls = []

    def generic(self, *args, **kwargs):
        calls.append(self._active_measurement_type)
        return {}

    # This test isolates the attention component. Full FFN/CPU fitting is separate.
    for name in ("_train_ffn_models_for_cluster", "_train_residual_models_for_cluster",
                 "_train_cpu_overhead_models_for_cluster", "_train_step5_input_layernorm_for_cluster"):
        monkeypatch.setattr(ExecutionTimePredictionModelManager, name, generic)
    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_should_train_communication_models",
                        lambda *_: False)
    manager = ExecutionTimePredictionModelManager(
        {ClusterType.PREFILL: cluster},
        metrics,
        admission_policy=AdmissionPolicy(allow_development_only=True),
    )
    assert calls == [MeasurementType.CUDA_EVENT] * 4 + [MeasurementType.KERNEL_ONLY] * 4
    models = manager.get_models_for_cluster(ClusterType.PREFILL)
    assert set(models["kernel_only"]) == {"step5_layer_e2e", "step5_layer_e2e_kernel_count"}
    assert set(models["eager"]) == {"step5_layer_e2e", "step5_layer_e2e_kernel_count"}
    assert set(manager._trained_models) == {f"{family}:{name}"
        for family in ("eager", "kernel_only")
        for name in ("step5_layer_e2e", "step5_layer_e2e_kernel_count")}


def _complete_prefill_cluster(tmp_path, monkeypatch, mode, kernel_compute=True):
    """A PREFILL cluster over complete CPU fixture tables, its replica, and two of its files."""
    import test_step5_measured_ffn as ffn_fixture
    from frontier.types import CCBackendType

    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    attention_dir, compute_dir = tmp_path / "attention", tmp_path / "compute"
    attention_dir.mkdir()
    compute_dir.mkdir()
    path = _write(attention_dir, [_row(model, layer, context=8176) for layer in range(92)])
    event_dir = tmp_path / "event_attention"
    event_dir.mkdir()
    event_path = _write(event_dir, [producer_row(model, Step5ProfileInput.from_mrv2_dummy(
        layer, MRv2DummyDescriptor(1, 1, "full", None, "CPU_P_FULL_DUMMY_FIXTURE", 1),
        block_table_columns=512), duration=.321, count=17) for layer in range(92)],
        MeasurementType.CUDA_EVENT)
    kernel_dir = tmp_path / "kernel_compute"
    kernel_dir.mkdir()
    kernel_linear, kernel_moe = ffn_fixture._tables(
        kernel_dir, model, token_counts=(1, 8, 16, 32), expert_parallel_size=32, include_stage_boundaries=True,
    )
    metadata, stats = ffn_fixture._metadata, ffn_fixture._stats
    with monkeypatch.context() as context:
        # Generate separate labelled fixtures with a 10x eager price, so a wrong
        # family or reused event fit cannot satisfy the kernel-only queries.
        context.setattr(ffn_fixture, "_metadata", lambda config: {
            **metadata(config), "measurement_type": MeasurementType.CUDA_EVENT.value,
        })
        context.setattr(ffn_fixture, "_stats", lambda tokens, *, scale=1.: stats(tokens, scale=10. * scale))
        linear, moe = ffn_fixture._tables(
            compute_dir, model, token_counts=(1, 8, 16, 32), expert_parallel_size=32, include_stage_boundaries=True,
        )
    gap = tmp_path / "kernel_gap.csv"
    pd.DataFrame({"execution_mode": ["eager", "cuda_graph"],
                  "num_tensor_parallel_workers": [8, 8],
                  "kernel_gap_us": [1., 2.]}).to_csv(gap, index=False)
    stage_existing_test_files(
        [gap],
        producer_family="kernel_gap",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
    )
    config = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False, skip_cpu_overhead_modeling=True,
        linear_op_input_file=str(linear), moe_input_file=str(moe),
        linear_op_kernel_only_input_file=str(kernel_linear),
        moe_kernel_only_input_file=str(kernel_moe),
        atten_input_file=str(event_path),
        atten_kernel_only_input_file=str(path), kernel_gap_input_file=str(gap),
        num_estimators=[2], max_depth=[3], min_samples_split=[2],
        k_fold_cv_splits=2, num_training_job_threads=1,
    )
    if not kernel_compute:
        # An eager-only policy must not require captured compute inputs.
        config.linear_op_kernel_only_input_file = str(tmp_path / "absent_kernel_linear.csv")
        config.moe_kernel_only_input_file = str(tmp_path / "absent_kernel_moe.csv")
    replica = ffn_fixture._replica(model)
    replica.num_pipeline_stages = 1
    replica.attn_dp = 4
    replica.moe_expert_parallel_size = 32
    replica.network_device = "cpu_fixture_network"
    replica.speculative_decoding_config = SimpleNamespace(enabled=False)
    scheduler = _scheduler()
    scheduler.get_type = lambda: "cpu_fixture_scheduler"
    backend = SimpleNamespace(get_type=lambda: CCBackendType.COLLECTIVE_SIM,
                              get_name=lambda: "collective_sim")
    cluster = SimpleNamespace(replica_config=replica, replica_scheduler_config=scheduler,
                              execution_time_predictor_config=config, cc_backend_config=backend)
    monkeypatch.setattr(global_vars, "SYS_ARCH", "pd-disaggregation")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", mode)
    return cluster, replica, kernel_moe, gap


@pytest.mark.parametrize("mode,kernel_compute", [
    ("full_decode_only", True), ("piecewise", True), ("full_and_piecewise", True),
    ("none", False),
])
def test_normal_manager_fits_complete_cpu_fixture_and_records_the_gap_file(
    tmp_path, monkeypatch, mode, kernel_compute,
):
    """No category fitting spies: native qualification is not asserted."""
    cluster, replica, kernel_moe, gap = _complete_prefill_cluster(tmp_path, monkeypatch, mode, kernel_compute)
    manager = ExecutionTimePredictionModelManager(
        {ClusterType.PREFILL: cluster}, SimpleNamespace(cache_dir=str(tmp_path / "cache")),
        admission_policy=AdmissionPolicy(allow_development_only=True),
    )
    views = manager.get_models_for_cluster(ClusterType.PREFILL)
    assert {"step5_layer_e2e", "step5_layer_e2e_kernel_count"} <= set(views["kernel_only"])
    generic_ops = {"input_layernorm", "input_cast", "final_residual", "post_attention_layernorm",
                   "mlp_up_proj", "mlp_down_proj", "mlp_act", "share_expert_up_proj",
                   "share_expert_down_proj", "share_expert_act", "moe_grouped_gemm", "step5_ffn_merge"}
    assert generic_ops <= set(views["eager"])
    assert set(manager._cluster_configs) == {ClusterType.PREFILL}
    if kernel_compute:
        assert generic_ops <= set(views["kernel_only"])
        _assert_prefill_kernel_queries(manager, replica, kernel_moe)
    else:
        assert generic_ops.isdisjoint(views["kernel_only"])
        assert views["eager"]["input_layernorm"]._frontier_exact_lookup[(16.,)] == pytest.approx(1.6)
    assert manager._step5_kernel_gap_file_sha256 == {
        ClusterType.PREFILL: (os.path.abspath(gap), dataset_fingerprint(gap)),
    }

    def precisions(family):
        return {
            str(precision).upper()
            for registry in (manager._legacy_precision_registry(family),
                             manager._contract_precision_registry(family))
            for precision, models in registry.items() if models
        }

    assert precisions("eager") >= {"BF16", "FP8", "FP32"}
    assert precisions("kernel_only") == ({"BF16", "FP8", "FP32"} if kernel_compute else {"BF16"})
    pd.DataFrame({"execution_mode": ["eager", "cuda_graph"], "num_tensor_parallel_workers": [8, 8],
                  "kernel_gap_us": [1., 3.]}).to_csv(gap, index=False)
    stage_existing_test_files(
        [gap],
        producer_family="kernel_gap",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
    )
    with pytest.raises(ValueError, match="kernel-gap file changed after its models were trained"):
        manager.get_models_for_cluster(ClusterType.PREFILL)


def test_two_evidence_kinds_in_one_role_and_family_stop_the_manager(tmp_path, monkeypatch):
    cluster, _, _, _ = _complete_prefill_cluster(tmp_path, monkeypatch, "full_and_piecewise")
    train = ExecutionTimePredictionModelManager._train_all_required_models

    def train_then_relabel_one_model(self):
        trained = train(self)
        model = next(iter(self._models_view_for_family("kernel_only", ClusterType.PREFILL).values()))
        identity = json.loads(model._frontier_measurement_identity)
        assert identity["evidence_kind"] == "cpu_fixture"
        identity["evidence_kind"] = "native_measurement"
        model._frontier_measurement_identity = json.dumps(identity)
        return trained

    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_train_all_required_models",
                        train_then_relabel_one_model)
    with pytest.raises(ValueError, match=r"kernel_only mixes evidence kinds: \['cpu_fixture', 'native_measurement'\]"):
        ExecutionTimePredictionModelManager(
            {ClusterType.PREFILL: cluster}, SimpleNamespace(cache_dir=str(tmp_path / "cache")),
            admission_policy=AdmissionPolicy(allow_development_only=True),
        )


def test_default_path_template_and_explicit_path_bind_the_same_gap_file(tmp_path, monkeypatch):
    cluster, replica, _, gap = _complete_prefill_cluster(tmp_path, monkeypatch, "full_and_piecewise")
    config = cluster.execution_time_predictor_config
    template = RandomForrestExecutionTimePredictorConfig().kernel_gap_input_file
    assert template.startswith("./") and "{MODEL}" in template
    # The template is relative to the working directory: the scratch directory is the profiling root.
    monkeypatch.chdir(tmp_path)
    config.kernel_gap_input_file = template
    resolved = Path(resolve_training_file_paths(
        config, device=replica.device, model=replica.model_config.get_name(),
        network_device=replica.network_device, cluster_type=ClusterType.PREFILL,
    )["kernel_gap_input_file"])
    assert not resolved.is_absolute() and "{" not in str(resolved)
    resolved.parent.mkdir(parents=True)
    resolved.write_bytes(gap.read_bytes())
    stage_existing_test_files(
        [resolved],
        producer_family="kernel_gap",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
    )
    expected = (os.path.abspath(resolved), dataset_fingerprint(resolved))
    assert expected[0] != str(gap)

    for label, value in (("template", template), ("explicit", os.path.abspath(resolved))):
        config.kernel_gap_input_file = value
        manager = ExecutionTimePredictionModelManager(
            {ClusterType.PREFILL: cluster}, SimpleNamespace(cache_dir=str(tmp_path / f"cache_{label}")),
            admission_policy=AdmissionPolicy(allow_development_only=True),
        )
        assert manager._kernel_gap_ms == pytest.approx({"eager": .001, "cuda_graph": .002})
        assert manager._step5_kernel_gap_file_sha256 == {ClusterType.PREFILL: expected}
        assert manager.get_models_for_cluster(ClusterType.PREFILL)["eager"]


def test_a_role_without_the_gap_file_records_no_checksum(tmp_path, monkeypatch):
    cluster, _, _, gap = _complete_prefill_cluster(tmp_path, monkeypatch, "full_and_piecewise")
    cluster.execution_time_predictor_config.kernel_gap_input_file = str(tmp_path / "absent_kernel_gap.csv")
    manager = ExecutionTimePredictionModelManager(
        {ClusterType.PREFILL: cluster}, SimpleNamespace(cache_dir=str(tmp_path / "cache")),
        admission_policy=AdmissionPolicy(allow_development_only=True),
    )
    assert manager._kernel_gap_ms is None
    assert manager._step5_kernel_gap_file_sha256 == {}
    views = manager.get_models_for_cluster(ClusterType.PREFILL)
    assert {"step5_layer_e2e", "step5_layer_e2e_kernel_count", "mlp_up_proj"} <= set(views["kernel_only"])


def _assert_prefill_kernel_queries(manager, replica, kernel_moe):
    """Query independent PREFILL fits using its selected physical contracts."""
    moe_row = pd.read_csv(kernel_moe, float_precision="round_trip").query("num_tokens == 16").iloc[0]
    for name, precision, layer_id, expected in (
        ("input_layernorm", "BF16", None, .16),
        ("post_attention_layernorm", "BF16", 3, .16),
        ("mlp_up_proj", "BF16", 1, .16),
        ("share_expert_up_proj", "BF16", 3, .16),
        ("moe_grouped_gemm", "FP8", 3, .32),
        ("moe_grouped_gemm", "BF16", 88, .48),
    ):
        contract = None if layer_id is None else manager._resolve_typed_layer_contract(
            name, ClusterType.PREFILL, replica, is_moe_model=True, layer_id=layer_id,
        )
        identity = _serialize_selected_layer_cache_identity(contract)
        for family, multiplier in (("kernel_only", 1.), ("eager", 10.)):
            fitted = manager._get_family_model(
                family, name, precision_key=precision, requested_identity=identity,
            )
            assert fitted is not None, (family, name, precision, layer_id)
            features = moe_row if name == "moe_grouped_gemm" else {"num_tokens": 16.}
            key = tuple(float(features[column]) for column in fitted._frontier_feature_names)
            assert fitted._frontier_exact_lookup[key] == pytest.approx(expected * multiplier)
            assert fitted._frontier_kernel_count_model._frontier_exact_lookup[key] == 7
            measurement = json.loads(fitted._frontier_measurement_identity)
            assert measurement["evidence_kind"] == "cpu_fixture"
            assert measurement["operator_precision"] == precision


def test_synthetic_prefill_does_not_fit_captured_compute(tmp_path, monkeypatch):
    import test_step5_measured_ffn as ffn_fixture

    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    replica = ffn_fixture._replica(model)
    replica.network_device = "cpu_fixture_network"
    cluster = SimpleNamespace(
        replica_config=replica,
        execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(
            enable_dummy_mode=True, skip_cpu_overhead_modeling=True,
        ),
    )
    monkeypatch.setattr(global_vars, "SYS_ARCH", "pd-disaggregation")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")
    manager = ExecutionTimePredictionModelManager(
        {ClusterType.PREFILL: cluster}, SimpleNamespace(cache_dir=str(tmp_path / "cache")),
        admission_policy=AdmissionPolicy(allow_development_only=True),
    )

    assert manager._get_compute_measurement_types_for_cluster(ClusterType.PREFILL, replica) == [
        MeasurementType.CUDA_EVENT,
    ]
    assert manager._trained_models == {}
    assert manager._step5_kernel_gap_file_sha256 == {}


def test_pd_af_prefill_compute_declaration_keeps_event_precedence(tmp_path, monkeypatch):
    """Check policy scope without constructing unsupported Step PD-AF execution."""
    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    manager = _manager(tmp_path / "cache")
    manager._two_stream_eager_clusters = frozenset()
    monkeypatch.setattr(global_vars, "SYS_ARCH", "pd-af-disaggregation")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")

    assert manager._get_compute_measurement_types_for_cluster(ClusterType.PREFILL, _replica(model)) == [
        MeasurementType.CUDA_EVENT,
    ]

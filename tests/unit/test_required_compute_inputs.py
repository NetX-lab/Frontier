"""Startup failure is complete and precedes any training or artifact loading."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier.config import (ClusterConfig, MetricsConfig, RandomForrestExecutionTimePredictorConfig,
                             ReplicaConfig, VllmV1SchedulerConfig, global_vars)
from frontier.execution_time_predictor.dsv4_measurement import dsv4_measurement_type
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.required_compute_inputs import (
    COMPUTE_PROFILERS, required_compute_inputs, validate_predictor_compute_inputs,
)
from frontier.types import ClusterType, MeasurementType
from tests.helpers.provenance_fixtures import stage_existing_test_files
from tests.unit.predictor_cache_fixtures import cache_model

_KIND_TO_FAMILY = {
    "compute": "linear_op",
    "attention": "attention",
    "moe": "moe",
    "dsa_attention": "dsa_attention",
    "dsv4_attention": "dsv4_attention",
    "step5_attention": "step5_attention",
    "gdn": "gdn_attention",
}


@pytest.fixture(autouse=True)
def reset_globals():
    global_vars.reset_global_vars()
    yield
    global_vars.reset_global_vars()


def cluster(tmp_path, *, moe=False, model_name="test-model", device="h200"):
    replica = ReplicaConfig(model_name="qwen2_dense_test", device=device, network_device="h200_dgx")
    replica.model_config = replace(cache_model(), is_moe=moe, num_experts=8 if moe else 0)
    replica.model_config._model_name = model_name
    replica.model_name = model_name
    config = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False, skip_cpu_overhead_modeling=True,
        linear_op_input_file=str(tmp_path / "{VLLM_VERSION}/compute/{DEVICE}/{MODEL}/linear_op.csv"),
        atten_input_file=str(tmp_path / "{VLLM_VERSION}/compute/{DEVICE}/{MODEL}/attention.csv"),
        moe_input_file=str(tmp_path / "{VLLM_VERSION}/compute/{DEVICE}/{MODEL}/moe.csv"),
    )
    return ClusterConfig(replica_config=replica, execution_time_predictor_config=config,
                         replica_scheduler_config=VllmV1SchedulerConfig())


@pytest.mark.parametrize("missing_count", [1, 2])
@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
def test_manager_reports_all_missing_before_training(tmp_path, monkeypatch, missing_count, label):
    item = cluster(tmp_path)
    monkeypatch.setattr(global_vars, "get_vllm_version", lambda: label)
    types = (MeasurementType.CUDA_EVENT,)
    required = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
                                      item.execution_time_predictor_config, types, types)
    for entry in required[missing_count:]:
        Path(entry.path).parent.mkdir(parents=True, exist_ok=True)
        Path(entry.path).write_text("existing input")
        stage_existing_test_files(
            [entry.path],
            producer_family=_KIND_TO_FAMILY[entry.kind],
            vllm_version_label=label,
            measurement_family=entry.measurement_type.value,
        )
    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_train_all_required_models",
                        lambda *_: pytest.fail("training began before required input resolution"))
    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_load_gdn_predictor_for_cluster",
                        lambda *_: pytest.fail("model loading began before required input resolution"))
    with pytest.raises(FileNotFoundError) as raised:
        ExecutionTimePredictionModelManager({ClusterType.MONOLITHIC: item}, MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics")))
    error = str(raised.value)
    for entry in required[:missing_count]:
        assert entry.path in error
        assert entry.profiler_command() in error
    for entry in required[missing_count:]:
        assert entry.path not in error
    assert f"--vllm_version {label}" in error
    assert "--device h200" in error and "--models test-model" in error
    assert "--random_forrest_execution_time_predictor_config_enable_dummy_mode" in error


@pytest.mark.parametrize("startup", ["manager", "independent"])
def test_new_version_never_uses_existing_old_version_tables(tmp_path, monkeypatch, startup):
    item = cluster(tmp_path)
    for name, fam in (("linear_op.csv", "linear_op"), ("attention.csv", "attention")):
        path = tmp_path / "v0.10.2/compute/h200/test-model" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old version only")
        stage_existing_test_files([path], producer_family=fam, vllm_version_label="v0.10.2")
    monkeypatch.setattr(global_vars, "get_vllm_version", lambda: "v0.28.0")
    with pytest.raises(FileNotFoundError) as raised:
        metrics = MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics"))
        if startup == "manager":
            monkeypatch.setattr(ExecutionTimePredictionModelManager, "_train_all_required_models", lambda *_: pytest.fail("training started"))
            ExecutionTimePredictionModelManager({ClusterType.MONOLITHIC: item}, metrics)
        else:
            from frontier.execution_time_predictor.random_forrest_execution_time_predictor import RandomForrestExecutionTimePredictor
            from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
            monkeypatch.setattr(SklearnExecutionTimePredictor, "_train_models_for_family", lambda *_: pytest.fail("training started"))
            RandomForrestExecutionTimePredictor(item.execution_time_predictor_config, item.replica_config,
                item.replica_scheduler_config, metrics, cluster_type=ClusterType.MONOLITHIC)
    error = str(raised.value)
    for name in ("linear_op.csv", "attention.csv"):
        assert str(tmp_path / "v0.28.0/compute/h200/test-model" / name) in error
    assert "v0.10.2" not in error
    assert "--vllm_version v0.28.0" in error


def test_dense_ffn_and_attention_roles_only_require_consumed_tables(tmp_path):
    item = cluster(tmp_path)
    types = (MeasurementType.KERNEL_ONLY,)
    attn = required_compute_inputs(ClusterType.DECODE_ATTN, item.replica_config, item.execution_time_predictor_config, types, types)
    ffn = required_compute_inputs(ClusterType.DECODE_FFN, item.replica_config, item.execution_time_predictor_config, types, types)
    assert {entry.kind for entry in attn} == {"compute", "attention"}
    assert {entry.kind for entry in ffn} == {"compute"}
    item.replica_config.model_config.is_moe = True
    assert {entry.kind for entry in required_compute_inputs(ClusterType.DECODE_FFN, item.replica_config,
            item.execution_time_predictor_config, types, types)} == {"compute", "moe"}


def test_existing_required_inputs_pass_without_optional_tables(tmp_path):
    item = cluster(tmp_path)
    types = (MeasurementType.CUDA_EVENT,)
    for entry in required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
                                        item.execution_time_predictor_config, types, types):
        Path(entry.path).parent.mkdir(parents=True, exist_ok=True)
        Path(entry.path).write_text("existing input")
        stage_existing_test_files(
            [entry.path],
            producer_family=_KIND_TO_FAMILY[entry.kind],
            vllm_version_label="v0.10.2",
            measurement_family=entry.measurement_type.value,
        )
    validate_predictor_compute_inputs(ClusterType.MONOLITHIC, item.replica_config, item.execution_time_predictor_config,
                                          MeasurementType.CUDA_EVENT, True, False)
    item.execution_time_predictor_config.enable_dummy_mode = True
    validate_predictor_compute_inputs(ClusterType.MONOLITHIC, item.replica_config, item.execution_time_predictor_config,
                                     MeasurementType.CUDA_EVENT, True, False, overrides={"compute_input_file": "missing", "attention_input_file": "missing"})


def test_explicit_paths_and_device_event_derivation(tmp_path):
    item = cluster(tmp_path)
    types = (MeasurementType.DEVICE_EVENT,)
    entries = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
        item.execution_time_predictor_config, types, types, overrides={"attention_device_event_input_file": str(tmp_path / "explicit.csv")})
    assert entries[0].path.endswith("linear_op_device_event.csv")
    assert entries[1].path == str(tmp_path / "explicit.csv")
    assert "--profile_method device_event" in entries[0].profiler_command()


def test_model_names_with_owner_keep_version_output_root(tmp_path):
    item = cluster(tmp_path, model_name="owner/model")
    entries = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
        item.execution_time_predictor_config, (MeasurementType.CUDA_EVENT,), (MeasurementType.CUDA_EVENT,))
    assert f"--output_dir {tmp_path}/v0.10.2" in entries[0].profiler_command()


@pytest.mark.parametrize("family,extra_kinds", [
    ("dense_attention", set()), ("dsa_attention", {"dsa_attention"}),
    ("step5_attention", {"step5_attention"}),
    ("deepseek_v4_attention", {"dsv4_attention", "kv_cache_blocks_kernel_only", "input_preparation_kernel_only", "sampling_kernel_only", "moe"}),
])
def test_all_attention_family_inputs_and_commands(tmp_path, monkeypatch, family, extra_kinds):
    from frontier.execution_time_predictor import required_compute_inputs as admission
    item = cluster(tmp_path, moe=True)
    monkeypatch.setattr(admission, "resolve_runtime_attention_family", lambda _: SimpleNamespace(family_id=family))
    monkeypatch.setattr(admission, "dsv4_measurement_type", lambda _: MeasurementType.KERNEL_ONLY if family == "deepseek_v4_attention" else None)
    measurement = MeasurementType.KERNEL_ONLY
    entries = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
        item.execution_time_predictor_config, (measurement,), (measurement,))
    kinds = {entry.kind for entry in entries}
    assert "compute" in kinds
    assert extra_kinds <= kinds
    assert len(entries) == (6 if family == "deepseek_v4_attention" else 3)
    if family == "deepseek_v4_attention":
        attention = next(entry for entry in entries if entry.kind == "dsv4_attention")
        assert Path(attention.path).name == "attention_graph_replay_kernel_only.csv"
        assert "cp " not in attention.profiler_command()
        custom_attention = tmp_path / "forward" / "attention_graph_replay_kernel_only.csv"
        overrides = {"attention_kernel_only_input_file": str(custom_attention)}
        for stem in ("kv_cache_blocks_kernel_only", "input_preparation_kernel_only", "sampling_kernel_only"):
            overrides[f"{stem}_input_file"] = str(tmp_path / "{CLUSTER_TYPE}" / stem / "custom.csv")
        custom = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
            item.execution_time_predictor_config, (measurement,), (measurement,), overrides=overrides)
        for entry in custom:
            if f"{entry.kind}_input_file" in overrides:
                assert Path(entry.path) == tmp_path / str(ClusterType.MONOLITHIC) / entry.kind / "custom.csv"
                command = entry.profiler_command()
                assert command.endswith(f" {entry.path}")
                if entry.kind != "kv_cache_blocks_kernel_only":
                    assert f"--attention_table {custom_attention}" in command
        for entry in entries:
            if entry.kind not in extra_kinds - {"moe", "dsv4_attention"}:
                continue
            assert Path(entry.path).name == f"{entry.kind}.csv"
            assert "other_overhead" in Path(entry.path).parts
            with pytest.raises(FileNotFoundError) as missing:
                admission.validate_required_compute_inputs([entry])
            command = entry.profiler_command()
            subcommand = "block" if entry.kind == "kv_cache_blocks_kernel_only" else "replay"
            assert f"engine_step_ops.dsv4_tables {subcommand}" in command
            if subcommand == "replay":
                assert f"--attention_table {attention.path}" in command
            assert entry.path in str(missing.value) and command in str(missing.value)
    for entry in entries:
        command = entry.profiler_command()
        assert "--vllm_version v0.10.2" in command
        if entry.kind not in ("kv_cache_blocks_kernel_only", "input_preparation_kernel_only", "sampling_kernel_only"):
            assert "--device h200" in command
        assert "test-model" in command or entry.kind == "kv_cache_blocks_kernel_only"
    if family == "step5_attention":
        attention = next(entry for entry in entries if entry.kind == family)
        assert "step5_attention_kernel_only.csv" in attention.profiler_command()
        assert "cp " in attention.profiler_command(), "Step producer canonical name must be placed at selected attention input"


def test_gdn_file_is_checked_before_artifact_loading(tmp_path, monkeypatch):
    item = cluster(tmp_path)
    monkeypatch.setattr(item.replica_config.model_config, "get_num_gdn_layers", lambda: 1)
    item.execution_time_predictor_config.gdn_input_file = str(tmp_path / "gdn-custom.csv")
    entries = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
        item.execution_time_predictor_config, (MeasurementType.CUDA_EVENT,), (MeasurementType.CUDA_EVENT,))
    assert {entry.kind for entry in entries} == {"compute", "attention", "gdn"}
    gdn = entries[-1]
    assert gdn.path == str(tmp_path / "gdn-custom.csv")
    assert "frontier.profiling.attention.gdn.main" in gdn.profiler_command()
    assert "gdn.csv" in gdn.profiler_command() and "cp " in gdn.profiler_command()


def test_independent_moe_ffn_checks_all_required_operator_tables(tmp_path):
    item = cluster(tmp_path, moe=True)
    item.execution_time_predictor_config.linear_op_kernel_only_input_file = str(tmp_path / "linear.csv")
    item.execution_time_predictor_config.atten_kernel_only_input_file = str(tmp_path / "attention.csv")
    from unittest.mock import patch
    with patch.object(global_vars, "get_sys_arch", return_value="pd-af-disaggregation"):
        with pytest.raises(FileNotFoundError) as raised:
            validate_predictor_compute_inputs(ClusterType.DECODE_FFN, item.replica_config, item.execution_time_predictor_config,
                                              MeasurementType.CUDA_EVENT, False, True)
    assert str(tmp_path / "linear.csv") in str(raised.value)
    assert str(tmp_path / "attention.csv") in str(raised.value)
    assert "frontier.profiling.moe.main" in str(raised.value)


@pytest.mark.parametrize("role", [None, ClusterType.MONOLITHIC, ClusterType.PREFILL, ClusterType.DECODE, ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN])
@pytest.mark.parametrize("architecture", ["co-location", "pd-af-disaggregation"])
@pytest.mark.parametrize("graph", [False, True])
def test_independent_admission_uses_existing_predictor_family_selection(tmp_path, monkeypatch, role, architecture, graph):
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
    item = cluster(tmp_path)
    monkeypatch.setattr(global_vars, "get_sys_arch", lambda: architecture)
    monkeypatch.setattr(global_vars, "get_decode_cuda_graph_mode", lambda: "full_decode_only" if graph else "none")
    monkeypatch.setattr(global_vars, "get_use_cuda_graph", lambda: graph)
    class Selector(SklearnExecutionTimePredictor):
        def _get_estimator(self):
            raise AssertionError("No estimator should be constructed")

        def _get_grid_search_params(self):
            raise AssertionError("No training should start")

    predictor = object.__new__(Selector)
    predictor._replica_config = item.replica_config
    predictor._model_config = item.replica_config.model_config
    predictor._dsv4_measurement_type = dsv4_measurement_type(predictor._model_config)
    predictor._cluster_type = role
    predictor._two_stream_eager_pricing = False
    expected = tuple(measurement for measurement in (MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY)
                     if predictor._should_enable_measurement_family(measurement))
    from frontier.execution_time_predictor import sklearn_execution_time_predictor as sklearn_module
    observed = []
    def admission(role, replica, config, event, load_event, load_kernel, **kwargs):
        observed.extend(measurement for measurement, enabled in ((event, load_event), (MeasurementType.KERNEL_ONLY, load_kernel)) if enabled)
        validate_predictor_compute_inputs(role, replica, config, event, load_event, load_kernel, **kwargs)
    monkeypatch.setattr(sklearn_module, "validate_predictor_compute_inputs", admission)
    monkeypatch.setattr(Selector, "_train_models_for_family", lambda *_: pytest.fail("training preceded admission"))
    with pytest.raises(FileNotFoundError):
        Selector(item.execution_time_predictor_config, item.replica_config, item.replica_scheduler_config,
                 MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics")), cluster_type=role)
    assert tuple(observed) == expected


def test_custom_input_command_finishes_at_exact_selected_file(tmp_path):
    import shlex
    item = cluster(tmp_path, model_name="owner/model")
    selected = tmp_path / "custom parent" / "custom name.csv"
    entries = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
        item.execution_time_predictor_config, (MeasurementType.DEVICE_EVENT,), (),
        overrides={"compute_device_event_input_file": str(selected)})
    command = entries[0].profiler_command()
    stages = [shlex.split(stage) for stage in command.split(" && ")]
    assert stages[-2] == ["mkdir", "-p", str(selected.parent)]
    assert stages[-1] == ["cp", "data/profiling/vllm/v0.10.2/compute/h200/owner/model/linear_op_device_event.csv", str(selected)]


def test_multiple_clusters_report_union_before_any_training(tmp_path, monkeypatch):
    first, second = cluster(tmp_path / "first"), cluster(tmp_path / "second", moe=True)
    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_train_all_required_models", lambda *_: pytest.fail("training started"))
    with pytest.raises(FileNotFoundError) as raised:
        ExecutionTimePredictionModelManager({ClusterType.PREFILL: first, ClusterType.DECODE: second},
            MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics")))
    text = str(raised.value)
    for role, item in ((ClusterType.PREFILL, first), (ClusterType.DECODE, second)):
        for entry in required_compute_inputs(role, item.replica_config, item.execution_time_predictor_config,
                (MeasurementType.CUDA_EVENT,), (MeasurementType.CUDA_EVENT,)):
            assert entry.path in text and entry.profiler_command() in text


@pytest.mark.parametrize("missing_count", [1, 2])
def test_nondummy_cli_reports_complete_error(tmp_path, missing_count):
    import os
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[2]
    linear, attention = tmp_path / "missing-linear.csv", tmp_path / "attention.csv"
    if missing_count == 1:
        attention.write_text("Existing file must never be trained before admission")
        stage_existing_test_files([attention], producer_family="attention", vllm_version_label="v0.10.2", device_sku="h200")
    command = [sys.executable, "-m", "frontier.main", "--sys_arch", "co-location",
        "--cc_backend_config_type", "analytical", "--vllm_version", "v0.10.2",
        "--decode_cuda_graph_mode", "none", "--replica_config_device", "h200",
        "--replica_config_model_name", "llama2_7b_dense_example",
        "--replica_config_attn_tensor_parallel_size", "1", "--replica_config_num_pipeline_stages", "1",
        "--metrics_config_output_dir", str(tmp_path / "metrics"),
        "--metrics_config_cache_dir", str(tmp_path / "cache"), "--no-metrics_config_store_plots",
        "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling",
        "--random_forrest_execution_time_predictor_config_linear_op_input_file", str(linear),
        "--random_forrest_execution_time_predictor_config_atten_input_file", str(attention)]
    result = subprocess.run(command, cwd=root, env=os.environ, capture_output=True, text=True, timeout=60)
    (tmp_path / "command.txt").write_text("\n".join(command))
    (tmp_path / "result.log").write_text(result.stdout + result.stderr)
    assert result.returncode != 0
    # Startup logs print config paths too; assess the actual final diagnostic.
    error = result.stderr.split("FileNotFoundError:")[-1]
    assert str(linear) in error and "frontier.profiling.linear_op.main" in error
    if missing_count == 2:
        assert str(attention) in error and "frontier.profiling.attention.main" in error
    else:
        assert str(attention) not in error
    assert "--vllm_version v0.10.2" in error and "--device h200" in error
    assert "--models llama2_7b_dense_example" in error
    assert "--random_forrest_execution_time_predictor_config_enable_dummy_mode" in error
    assert result.stderr.count("Required compute tables are missing") == 1
    assert "Training Summary" not in result.stdout
    assert not list((tmp_path / "cache").rglob("*.pkl"))


def test_nondummy_cli_new_version_has_no_old_directory_fallback(tmp_path):
    import os
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[2]
    old = root / "data/profiling/vllm/v0.10.2/compute/h200/llama2_7b_dense_example"
    new = root / "data/profiling/vllm/v0.28.0/compute/h200/llama2_7b_dense_example"
    assert all((old / name).is_file() and not (new / name).exists() for name in ("linear_op.csv", "attention.csv"))
    command = [sys.executable, "-m", "frontier.main", "--sys_arch", "co-location",
        "--cc_backend_config_type", "analytical", "--vllm_version", "v0.28.0",
        "--decode_cuda_graph_mode", "none", "--replica_config_device", "h200",
        "--replica_config_model_name", "llama2_7b_dense_example",
        "--replica_config_attn_tensor_parallel_size", "1", "--replica_config_num_pipeline_stages", "1",
        "--metrics_config_output_dir", str(tmp_path / "metrics"),
        "--metrics_config_cache_dir", str(tmp_path / "cache"), "--no-metrics_config_store_plots",
        "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling"]
    result = subprocess.run(command, cwd=root, env=os.environ, capture_output=True, text=True, timeout=60)
    (tmp_path / "command.txt").write_text("\n".join(command))
    (tmp_path / "result.log").write_text(result.stdout + result.stderr)
    assert result.returncode != 0
    error = result.stderr.split("FileNotFoundError:")[-1]
    assert "data/profiling/vllm/v0.28.0/compute/h200/llama2_7b_dense_example/linear_op.csv" in error
    assert "data/profiling/vllm/v0.28.0/compute/h200/llama2_7b_dense_example/attention.csv" in error
    assert "--vllm_version v0.28.0" in error and "v0.10.2" not in error
    assert "Training Summary" not in result.stdout


@pytest.mark.parametrize("missing_count", [1, 2])
@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
def test_independent_predictor_reports_all_missing_before_training(tmp_path, monkeypatch, missing_count, label):
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
    class IndependentPredictor(SklearnExecutionTimePredictor):
        def _get_estimator(self):
            pytest.fail("model constructed before admission")

        def _get_grid_search_params(self):
            pytest.fail("training started before admission")

    item = cluster(tmp_path)
    monkeypatch.setattr(global_vars, "get_vllm_version", lambda: label)
    types = (MeasurementType.CUDA_EVENT,)
    entries = required_compute_inputs(ClusterType.MONOLITHIC, item.replica_config,
        item.execution_time_predictor_config, types, types)
    for entry in entries[missing_count:]:
        Path(entry.path).parent.mkdir(parents=True, exist_ok=True)
        Path(entry.path).write_text("existing input must not be loaded")
        stage_existing_test_files(
            [entry.path],
            producer_family=_KIND_TO_FAMILY[entry.kind],
            vllm_version_label=label,
            measurement_family=entry.measurement_type.value,
        )
    monkeypatch.setattr(IndependentPredictor, "_train_models_for_family", lambda *_: pytest.fail("training started"))
    with pytest.raises(FileNotFoundError) as raised:
        IndependentPredictor(item.execution_time_predictor_config, item.replica_config,
            item.replica_scheduler_config, MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics")),
            cluster_type=ClusterType.MONOLITHIC)
    error = str(raised.value)
    for entry in entries[:missing_count]:
        assert entry.path in error and entry.profiler_command() in error
    for entry in entries[missing_count:]:
        assert entry.path not in error
    assert "--random_forrest_execution_time_predictor_config_enable_dummy_mode" in error
    assert not list((tmp_path / "cache").rglob("*.pkl"))


@pytest.mark.parametrize("kind,command_index", [(kind, index) for kind, recipe in COMPUTE_PROFILERS.items()
                                              for index in range(len(recipe.commands))])
def test_recorded_compute_profiler_commands_parse(tmp_path, monkeypatch, kind, command_index):
    import argparse
    import importlib
    import sys
    context = {"version": "v0.28.0", "device": "h200", "model": "qwen2_dense_test",
               "root": str(tmp_path), "parent": str(tmp_path / "compute/h200/qwen2_dense_test"),
               "method": "record_function", "tp": "1", "kv_dtype": "fp8", "attention": str(tmp_path / "attention.csv")}
    placeholders = {"<block-size>": "16", "<max-context>": "512", "<max-seqs>": "8", "<max-kv-tokens>": "1024",
                    "<chunk-budget>": "64", "<max-model-len>": "512", "<seed>": "0", "<fraction>": "0.8"}
    command = [arg.format(**context) for arg in COMPUTE_PROFILERS[kind].commands[command_index]]
    command = [placeholders.get(arg, str(tmp_path / arg[1:-1]) if arg.startswith("<") else arg) for arg in command]
    original = argparse.ArgumentParser.parse_args
    captured = []
    class Parsed(Exception):
        pass
    def stop_after_parse(parser, args=None, namespace=None):
        captured.append(original(parser, args, namespace))
        raise Parsed()
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parse)
    assert command[:2] == ["python", "-m"] and command[2].startswith("frontier.")
    entry = importlib.import_module(command[2])
    monkeypatch.setattr(sys, "argv", [command[0], *command[3:]])
    with pytest.raises(Parsed):
        entry.main()
    assert len(captured) == 1


@pytest.mark.parametrize("role", [ClusterType.MONOLITHIC, ClusterType.PREFILL, ClusterType.DECODE,
                                  ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN])
@pytest.mark.parametrize("graph", ["none", "full_decode_only", "piecewise", "full_and_piecewise"])
def test_dsv4_manager_and_admission_consume_only_kernel_tables(tmp_path, monkeypatch, role, graph):
    from frontier.execution_time_predictor import required_compute_inputs as admission
    replica = ReplicaConfig(model_name="deepseek-ai/DeepSeek-V4-Flash", device="h200", network_device="h200_dgx")
    config = RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=False, skip_cpu_overhead_modeling=True)
    item = ClusterConfig(replica_config=replica, execution_time_predictor_config=config,
                         replica_scheduler_config=VllmV1SchedulerConfig())
    manager = object.__new__(ExecutionTimePredictionModelManager)
    manager._cluster_configs = {role: item}
    manager._two_stream_eager_clusters = frozenset()
    monkeypatch.setattr(global_vars, "get_decode_cuda_graph_mode", lambda: graph)
    compute, attention = manager.get_training_measurement_types_for_cluster(role, replica)
    assert compute == attention == [MeasurementType.KERNEL_ONLY]
    assert manager._get_measurement_types_for_cluster(role, replica) == [MeasurementType.KERNEL_ONLY]
    captured = []
    monkeypatch.setattr(admission, "validate_required_compute_inputs", lambda entries, **_: captured.extend(entries))
    admission.validate_manager_compute_inputs(manager)
    assert {entry.measurement_type for entry in captured} == {MeasurementType.KERNEL_ONLY}
    assert {entry.kind for entry in captured} == {"compute", "moe", "dsv4_attention", "kv_cache_blocks_kernel_only", "input_preparation_kernel_only", "sampling_kernel_only"}


def test_admission_only_calls_manager_training_family_interface():
    import ast
    from frontier.execution_time_predictor import required_compute_inputs as admission
    tree = ast.parse(Path(admission.__file__).read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "validate_manager_compute_inputs")
    manager_calls = [node.func.attr for node in ast.walk(function) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                     and node.func.value.id == "manager"]
    assert manager_calls == ["get_training_measurement_types_for_cluster"]

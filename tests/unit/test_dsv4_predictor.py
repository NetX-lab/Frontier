"""CPU replay aggregate, fitting, signed-gap lookup and strict admission contracts."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from frontier.attention.deepseek_v4 import DeepSeekV4CoverageError
from frontier.attention.dsv4_features import build_dsv4_features, build_dsv4_dummy_features
from frontier.config.model_config import BaseModelConfig
from frontier.execution_time_predictor.dsv4_composition import compose_attention_phase
from frontier.execution_time_predictor.dsv4_predictor import (
    DeepSeekV4AttentionPredictor, TILE_PLANNER_SCOPE, TARGET_TIME, TARGET_GAP,
    dsv4_input_path, load_dsv4_attention_dataframe, train_dsv4_attention_models,
    dsv4_model_key, dsv4_model_name,
)
from frontier.profiling.attention.dsv4_attn import main
from frontier.profiling.attention.dsv4_attn.rows import routing_columns
from frontier.profiling.attention.dsv4_attn.replay_rows import build_dsv4_replay_rows
from frontier.profiling.common.runtime_identity import canonical_json
from frontier.profiling.moe.moe_profile_identity import BALANCED_ROUTING_SHA256
from frontier.types import MeasurementType
from tests.helpers.provenance_fixtures import stage_existing_test_files
from test_dsa_predictor import _fit
from test_dsv4_attention_profiling import PLAN_ARGS
from test_dsv4_graph_bridge_check import bridge
from test_dsv4_replay_rows import MODE, OUT, Q, plan, saved_records


@pytest.fixture
def model():
    return BaseModelConfig.create_from_name("deepseek-ai/DeepSeek-V4-Flash")


@pytest.fixture
def replica():
    return SimpleNamespace(attn_tensor_parallel_size=8, device="h200", kv_cache_dtype="fp8_ds_mla")


def batch_features(row, model):
    if row["phase"] == "dummy":
        return build_dsv4_dummy_features(int(row["padded_rows"]))
    q = json.loads(row["prefill_seq_lens"])
    c = json.loads(row["prefill_kv_cache_sizes"])
    d = json.loads(row["decode_kv_cache_sizes"])
    return build_dsv4_features(q + [1] * len(d), c + d, [False] * len(q) + [True] * len(d),
                               variant=row["attention_variant"], compress_ratio=int(row["compress_ratio"]),
                               sliding_window=model.sliding_window, index_topk=model.index_topk,
                               padded_rows=int(row["padded_rows"]))


def options(row, threshold):
    return dict(variant=row["attention_variant"], graph_runtime_mode=row["graph_runtime_mode"],
                rows=int(row["padded_rows"]), multi_stream_gemm_token_threshold=threshold,
                indexer_short_context=bool(row["indexer_short_context"]))


def predict(predictor, row, model, **overrides):
    args = dict(variant=row["attention_variant"], graph_runtime_mode=row["graph_runtime_mode"],
                plans_tile_schedule=bool(row["plans_tile_schedule"]), scopes=json.loads(row["operator_scopes"]))
    args.update(overrides)
    return predictor.scope_times(batch_features(row, model), **args)


def aggregate(tmp_path, plan, specs=None, *, routing=None):
    from frontier.profiling.common.worker_attestation import (
        attest_worker_runtime,
        build_single_process_topology,
        write_verified_provenance_sidecar,
    )
    from frontier.provenance.contract import DeclaredInstrumentation

    plan = replace(plan, kv_cache_dtype="fp8_ds_mla")
    scopes = dict.fromkeys((layer.global_layer_id for layer in plan.shape.layers), (Q, TILE_PLANNER_SCOPE, OUT))
    specs = [dict(spec, scopes=scopes) for spec in (specs or [{}])]
    record = saved_records(plan, specs)
    record = replace(record, engine=dict(record.engine, device_name="NVIDIA H200", kv_cache_dtype="fp8_ds_mla"))
    if routing is not None:
        record = replace(record, engine=dict(record.engine, moe_routing=routing))
    expected = build_dsv4_replay_rows(plan, [record])
    raw = tmp_path / "raw"
    raw.mkdir()
    raw_file = raw / "dsv4_raw_e0.jsonl"
    raw_file.write_text("".join(json.dumps(row) + "\n" for row in (
        record.engine, *record.steps, *record.calls, *record.intervals)))
    receipt = attest_worker_runtime(
        vllm_version_label="v0.28.0",
        op_family="dsv4_attention",
        mode="graph_replay",
        executed_provider="vllm_dsv4_graph_replay",
        declared_instrumentation=DeclaredInstrumentation(kind="graph_replay_hooks", hooks=("cuda_graph",)),
        platform="cuda",
        device_name=record.engine["device_name"],
        device_capability=record.engine["device_capability"],
        runtime_versions={"vllm": "0.28.0", "torch": "2.9.0", "torch_cuda": "12.8", "triton": "3.5.0", "flashinfer-python": "0.6.0"},
        global_rank=0,
        local_rank=0,
    )
    write_verified_provenance_sidecar(
        primary_artifact_path=raw_file,
        artifact_paths=(raw_file,),
        vllm_version_label="v0.28.0",
        platform="cuda",
        op_family="dsv4_attention",
        producer_family="dsv4_attention",
        execution_mode="graph_replay",
        measurement_family="RAW_REPLAY_RECORDS",
        launch_topology=build_single_process_topology(),
        participant_receipts=(receipt,),
        device_sku="h200",
        allow_shared_device_uuid=True,
    )
    main.main(["aggregate", *("fp8_ds_mla" if arg == "fp8" else arg for arg in PLAN_ARGS), *bridge.graph_mode_flags(MODE, (1, 2, 4, 8)),
               "--raw_dir", str(raw), "--output_root", str(tmp_path / "output"), "--device", "h200",
               "--source_revision", "source", "--model_config_revision", "config", "--allow_partial_engines"])
    path, = (p for p in (tmp_path / "output").glob("**/*.csv") if "generations" not in p.parts)
    assert len(expected) == len(pd.read_csv(path))
    stage_existing_test_files(
        [path],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    return path


@pytest.fixture
def table(tmp_path, plan):
    return aggregate(tmp_path, plan)


def load(path, model, replica, measurement=MeasurementType.KERNEL_ONLY):
    return load_dsv4_attention_dataframe(str(path), model, replica, 256, measurement)


def trained(df):
    return DeepSeekV4AttentionPredictor(train_dsv4_attention_models(df, _fit))


def test_records_aggregate_loader_training_prediction_and_composition_round_trip(tmp_path, plan, model, replica):
    phases = [dict(phase="decode"),
              dict(phase="first_tail", requests=[dict(num_scheduled_tokens=1, num_computed_tokens=63, prompt_len=64),
                                                  dict(num_scheduled_tokens=1, num_computed_tokens=80, prompt_len=64)]),
              dict(phase="prefill", requests=[dict(num_scheduled_tokens=4, num_computed_tokens=0, prompt_len=4)]),
              dict(phase="dummy", requests=[], tokens=4)]
    path = aggregate(tmp_path, plan, [dict(spec, mode=mode, case=f"{mode}_{spec['phase']}")
                                    for mode in ("FULL", "PIECEWISE", "NONE") for spec in phases])
    df = load(path, model, replica)
    predictor = trained(df)
    assert len(df) == 60
    for _, row in df.iterrows():
        result = predict(predictor, row, model)
        scopes = json.loads(row["operator_scopes"])
        assert set(result.cost_ms) == set(result.gap_ms) == set(scopes)
        own_times = {scope: row[f"time_stats.{scope}.median"] for scope in scopes}
        own_gaps = {scope: row[f"gap_stats.{scope}.median"] for scope in scopes}
        assert dict(result.cost_ms) == own_times and dict(result.gap_ms) == own_gaps
        assert result.gap_ms[OUT] < 0
        assert compose_attention_phase(result.cost_ms, result.gap_ms, **options(row, predictor.multi_stream_gemm_token_threshold)) == compose_attention_phase(own_times, own_gaps, **options(row, predictor.multi_stream_gemm_token_threshold))
        with pytest.raises(TypeError):
            result.gap_ms[OUT] = 0
        assert not hasattr(result, "kernel_counts")


def test_only_tile_planner_scope_splits_roles_and_names_separate_modes_phases(table, model, replica):
    df = load(table, model, replica)
    models = train_dsv4_attention_models(df, _fit)
    for target in (TARGET_TIME, TARGET_GAP):
        for planner in (False, True):
            assert dsv4_model_name(dsv4_model_key(TILE_PLANNER_SCOPE, "csa", "FULL", "decode", planner), target) in models
        pooled = dsv4_model_key(Q, "csa", "FULL", "decode", False)
        assert pooled == dsv4_model_key(Q, "csa", "FULL", "decode", True)
        assert dsv4_model_name(pooled, target) in models
    names = {dsv4_model_name(dsv4_model_key(scope, "csa", mode, phase, planner), target)
             for scope in (Q, TILE_PLANNER_SCOPE) for mode in ("FULL", "PIECEWISE", "NONE")
             for phase in ("decode", "first_tail", "prefill", "dummy")
             for planner in (False, True) for target in (TARGET_TIME, TARGET_GAP)}
    assert len(names) == 72


def test_training_excludes_absent_scopes_and_records_workload_group_ranges(table, model, replica):
    df = load(table, model, replica)
    index = df.index[0]
    scopes = json.loads(df.loc[index, "operator_scopes"])
    scopes.pop(OUT)
    df.loc[index, "operator_scopes"] = json.dumps(scopes)
    df.loc[index, f"time_stats.{OUT}.median"] = np.nan
    df.loc[index, f"gap_stats.{OUT}.median"] = np.nan
    calls = []
    def fit(**kwargs):
        assert kwargs["df"][kwargs["feature_cols"] + [kwargs["target_col"]]].notna().all().all()
        calls.append(kwargs)
        return _fit(**kwargs)
    models = train_dsv4_attention_models(df, fit)
    assert calls and models
    qmodel = models[dsv4_model_name(dsv4_model_key(Q, "csa", "FULL", "decode", False), TARGET_TIME)]
    assert set(qmodel._frontier_dsv4_workload_group_ranges) == {1}
    assert qmodel._frontier_dsv4_workload_group_ranges[1]["max_context_len"] == (64, 64)


@pytest.mark.parametrize("column", ["padded_rows", "max_context_len"])
def test_lookup_checks_feature_and_geometry_bounds(table, model, replica, column):
    df = load(table, model, replica)
    row = df.iloc[0]
    feature = batch_features(row, model)
    feature = replace(feature, values={**feature.values, column: feature.values[column] + 100})
    with pytest.raises(DeepSeekV4CoverageError, match=column + ".*outside"):
        trained(df).scope_times(feature, variant=row.attention_variant, graph_runtime_mode="FULL",
                               plans_tile_schedule=True, scopes=[Q])


def test_missing_key_and_feature_schema_mismatch(table, model, replica):
    df = load(table, model, replica)
    row = df.iloc[0]
    predictor = trained(df)
    with pytest.raises(DeepSeekV4CoverageError, match="key.*PIECEWISE"):
        predict(predictor, row, model, graph_runtime_mode="PIECEWISE")
    for fitted in predictor._models.values():
        fitted._frontier_feature_names = ["wrong"]
    with pytest.raises(ValueError, match="feature schema mismatch"):
        predict(predictor, row, model)


def test_unmeasured_rows_between_measured_sizes_are_rejected(tmp_path, plan, model, replica):
    df = load(aggregate(tmp_path, plan, [dict(tokens=1), dict(tokens=4)]), model, replica)
    row = df.iloc[0].copy()
    row["padded_rows"] = 2
    with pytest.raises(DeepSeekV4CoverageError, match="operator.*key.*padded_rows=2.*outside"):
        predict(trained(df), row, model)


def test_geometry_from_another_row_group_is_rejected_and_own_group_keeps_value(table, model, replica):
    df = load(table, model, replica)
    larger = df.copy()
    larger["padded_rows"] = 4
    for column in ("min_context_len", "max_context_len", "max_key_len"):
        larger[column] += 100
    predictor = trained(pd.concat([df, larger], ignore_index=True))
    row = df.iloc[0]
    assert predict(predictor, row, model).cost_ms == predict(trained(df), row, model).cost_ms
    features = batch_features(row, model)
    features = replace(features, values={**features.values, "max_context_len": 164})
    with pytest.raises(DeepSeekV4CoverageError, match="group.*max_context_len=164.*outside.*64"):
        predictor.scope_times(features, variant=row.attention_variant, graph_runtime_mode="FULL",
                              plans_tile_schedule=True, scopes=[Q])


def test_interpolation_uses_predict_inside_its_measured_row_group(table, model, replica):
    df = load(table, model, replica)
    larger = df.copy()
    for column in ("min_context_len", "max_context_len", "max_key_len",
                   "sum_compressed_key_pairs", "sum_selected_key_pairs"):
        larger[column] += 100
    predictor = trained(pd.concat([df, larger], ignore_index=True))
    row = df.iloc[0]
    features = batch_features(row, model)
    features = replace(features, values={
        **features.values, "sum_selected_key_pairs": features.values["sum_selected_key_pairs"] + 50,
    })
    result = predictor.scope_times(features, variant=row.attention_variant, graph_runtime_mode="FULL",
                                   plans_tile_schedule=True, scopes=[TILE_PLANNER_SCOPE])
    assert dict(result.cost_ms) == dict(result.gap_ms) == {TILE_PLANNER_SCOPE: 0.25}


def test_dummy_admission_requires_measured_rows_and_no_geometry(table, model, replica):
    df = load(table, model, replica).copy()
    df["phase"] = "dummy"
    models = train_dsv4_attention_models(df, _fit)
    assert all(fitted._frontier_dsv4_workload_group_ranges == {1: {}} for fitted in models.values())
    predictor = DeepSeekV4AttentionPredictor(models)
    args = dict(variant="csa", graph_runtime_mode="FULL", plans_tile_schedule=True, scopes=[Q])
    assert predictor.scope_times(build_dsv4_dummy_features(1), **args).cost_ms[Q] == df.iloc[0][f"time_stats.{Q}.median"]
    with pytest.raises(DeepSeekV4CoverageError, match="padded_rows=2"):
        predictor.scope_times(build_dsv4_dummy_features(2), **args)


@pytest.mark.parametrize("target,value,valid", [(TARGET_TIME, -0.1, False), (TARGET_TIME, 0, True),
                                                (TARGET_TIME, np.inf, False), (TARGET_GAP, np.nan, False),
                                                (TARGET_GAP, -0.2, True)])
def test_prediction_value_contract(table, model, replica, target, value, valid):
    df = load(table, model, replica)
    row = df.iloc[0]
    predictor = trained(df)
    key = dsv4_model_key(Q, row.attention_variant, "FULL", "decode", bool(row.plans_tile_schedule))
    predictor._models[dsv4_model_name(key, target)]._frontier_exact_lookup[(1.0,)] = value
    if valid:
        result = predict(predictor, row, model, scopes=[Q])
        assert (result.cost_ms if target == TARGET_TIME else result.gap_ms)[Q] == value
    else:
        with pytest.raises(ValueError, match="Invalid V4 " + target):
            predict(predictor, row, model, scopes=[Q])


def test_predictor_keeps_only_its_models_and_requires_some(table, model, replica):
    with pytest.raises(ValueError, match="requires trained"):
        DeepSeekV4AttentionPredictor({"attn_dsa_other": object()})
    df = load(table, model, replica)
    models = train_dsv4_attention_models(df, _fit)
    predictor = DeepSeekV4AttentionPredictor({**models, "attn_dsa_other": object()})
    assert predictor._models == models and predictor.multi_stream_gemm_token_threshold == int(df.multi_stream_gemm_token_threshold.iloc[0])


@pytest.mark.parametrize("column,value", [
    ("schema_version", "dsv4_attention.v1"), ("padded_heads", 128),
    ("kv_cache_dtype", "bf16"), ("attention_kv_cache_dtype", "bf16"),
    ("compress_ratio", 7), ("phase", "prefill"),
    (f"gap_stats.{Q}.median", None), (f"time_stats.{Q}.median", 0),
    (f"time_stats.{Q}.median", np.inf), (f"gap_stats.{Q}.median", np.inf),
    (f"time_stats.{Q}.kernel_count", 1.5), ("plans_tile_schedule", "not_boolean"),
    ("multi_stream_gemm_token_threshold", "varied"),
    ("multi_stream_gemm_token_threshold", 0), ("multi_stream_gemm_token_threshold", 1.5),
    ("engine_cudagraph_mode", "PIECEWISE"),
    ("batch_size", 3), ("total_tokens", 3), ("max_key_len", 999),
    ("prefill_kv_cache_sizes", "[1]"), ("decode_kv_cache_sizes", "[1.5]"),
    ("decode_kv_cache_sizes", "bad_json"), ("attention_variant", "unknown"),
    ("operator_scopes", '{"not_a_scope":["not_a_scope"]}'),
    ("operator_scopes", '{"dsv4_q_projection":["other"]}'),
])
def test_loader_rejections_name_file_and_column(table, model, replica, column, value):
    df = pd.read_csv(table, float_precision="round_trip")
    if value is None:
        df = df.drop(columns=[column])
    elif value == "varied":
        df.loc[df.index[0], column] = 512
    else:
        df[column] = value
    df.to_csv(table, index=False)
    stage_existing_test_files(
        [table],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    with pytest.raises(ValueError, match=column) as error:
        load(table, model, replica)
    assert str(table) in str(error.value)


def test_loader_rejects_device_and_cuda_event_measurement(table, model, replica):
    with pytest.raises(DeepSeekV4CoverageError, match="device_name") as error:
        load(table, model, SimpleNamespace(**{**vars(replica), "device": "h800"}))
    assert str(table) in str(error.value)
    with pytest.raises(DeepSeekV4CoverageError, match="measurement_type") as error:
        load(table, model, replica, MeasurementType.CUDA_EVENT)
    assert str(table) in str(error.value)


def test_loader_requires_nan_for_absent_family_scopes(table, model, replica):
    df = pd.read_csv(table, float_precision="round_trip")
    df["operator_scopes"] = df.operator_scopes.map(lambda value: json.dumps({Q: [Q], OUT: [OUT]}))
    df.to_csv(table, index=False)
    stage_existing_test_files(
        [table],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    with pytest.raises(DeepSeekV4CoverageError, match="time_stats.*absent scope"):
        load(table, model, replica)


def test_input_mapping_and_aggregate_filename_agree(table):
    assert dsv4_input_path(str(table)) == str(table)
    assert dsv4_input_path(str(table.with_name("attention_kernel_only.csv"))) == str(table)
    with pytest.raises(ValueError, match="filename"):
        dsv4_input_path(str(table.with_name("attention.csv")))


@pytest.mark.parametrize("invalid", ["missing", "different"])
def test_predictor_requires_one_threshold_on_all_its_models(table, model, replica, invalid):
    models = train_dsv4_attention_models(load(table, model, replica), _fit)
    fitted = next(iter(models.values()))
    if invalid == "missing":
        del fitted._frontier_dsv4_multi_stream_gemm_token_threshold
    else:
        fitted._frontier_dsv4_multi_stream_gemm_token_threshold += 1
    with pytest.raises(ValueError, match="exactly one.*threshold"):
        DeepSeekV4AttentionPredictor(models)


def test_loader_resolves_main_cache_fp8_alias(table, model, replica):
    alias = SimpleNamespace(**{**vars(replica), "kv_cache_dtype": "fp8"})
    pd.testing.assert_frame_equal(load(table, model, alias), load(table, model, replica))


@pytest.fixture
def balanced_routing():
    router = "vllm.model_executor.layers.fused_moe.router.routing_simulator_router.RoutingSimulatorRouter"
    runner = "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner"
    identity = dict(environment="balanced_topk", runtime_path="balanced_topk",
                    strategy="balanced_routing.BalancedTopKRouting", sha256=BALANCED_ROUTING_SHA256,
                    origin="/base/package/balanced_routing.py", routers={"model.layers.0.mlp": router},
                    runners={"model.layers.0.mlp": runner})
    routing_columns(identity)
    return identity


def write_routing(table, identity):
    rows = pd.read_csv(table, float_precision="round_trip")
    for column, value in routing_columns(identity).items():
        rows[column] = value
    return rows


@pytest.mark.parametrize("package_count", [1, 2])
def test_balanced_loader_accepts_package_origins_and_preserves_descriptors(
        table, model, replica, balanced_routing, package_count):
    expected = load(table, model, replica)
    rows = write_routing(table, balanced_routing)
    if package_count == 2:
        supplement = dict(balanced_routing, origin="/supplement/package/balanced_routing.py")
        rows.loc[rows.index[0], "moe_routing"] = canonical_json(supplement)
    rows.to_csv(table, index=False)
    stage_existing_test_files(
        [table],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    replica.moe_gating_routing_runtime_path = "balanced_topk"
    loaded = load(table, model, replica)
    assert loaded.moe_routing.nunique() == package_count
    pd.testing.assert_series_equal(loaded.moe_routing, rows.moe_routing)
    pd.testing.assert_frame_equal(loaded[expected.columns], expected)


def test_balanced_loader_rejects_different_routing_identities(
        table, model, replica, balanced_routing):
    rows = write_routing(table, balanced_routing)
    different = json.loads(canonical_json(balanced_routing))
    different["routers"]["model.layers.1.mlp"] = next(iter(different["routers"].values()))
    different["runners"]["model.layers.1.mlp"] = next(iter(different["runners"].values()))
    routing_columns(different)
    rows.loc[rows.index[0], "moe_routing"] = canonical_json(different)
    rows.to_csv(table, index=False)
    stage_existing_test_files(
        [table],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    replica.moe_gating_routing_runtime_path = "balanced_topk"
    with pytest.raises(DeepSeekV4CoverageError, match="missing/ambiguous moe_routing") as error:
        load(table, model, replica)
    assert str(table) in str(error.value)


def test_balanced_loader_reads_tracked_rows_beside_version_only_rows(
        table, model, replica, balanced_routing):
    """Tracked tables carry the native sources that the version-only identity dropped."""
    expected = load(table, model, replica)
    rows = write_routing(table, balanced_routing)
    tracked = dict(json.loads(canonical_json(balanced_routing)), native_sources={
        "vllm/envs.py": dict(origin="/native/vllm/envs.py", sha256="0" * 64)})
    rows.loc[rows.index[0], "moe_routing"] = canonical_json(tracked)
    rows.to_csv(table, index=False)
    stage_existing_test_files(
        [table],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    replica.moe_gating_routing_runtime_path = "balanced_topk"
    loaded = load(table, model, replica)
    assert loaded.moe_routing.nunique() == 2
    pd.testing.assert_frame_equal(loaded[expected.columns], expected)


@pytest.mark.parametrize("missing", ["column", "value"])
def test_balanced_loader_rejects_missing_descriptor(table, model, replica, balanced_routing, missing):
    rows = write_routing(table, balanced_routing)
    if missing == "column":
        rows = rows.drop(columns="moe_routing")
    else:
        rows.loc[rows.index[0], "moe_routing"] = None
    rows.to_csv(table, index=False)
    stage_existing_test_files(
        [table],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    replica.moe_gating_routing_runtime_path = "balanced_topk"
    with pytest.raises(DeepSeekV4CoverageError, match="missing/ambiguous moe_routing"):
        load(table, model, replica)


@pytest.mark.parametrize("invalid", ["json", "missing_origin", "origin_suffix", "sha256"])
def test_balanced_loader_validates_each_package_descriptor(
        table, model, replica, balanced_routing, invalid):
    rows = write_routing(table, balanced_routing)
    different = dict(balanced_routing)
    if invalid == "missing_origin":
        different.pop("origin")
    elif invalid == "origin_suffix":
        different["origin"] = "/supplement/package/other.py"
    elif invalid == "sha256":
        different["sha256"] = "1" * len(BALANCED_ROUTING_SHA256)
    rows.loc[rows.index[0], "moe_routing"] = "invalid JSON" if invalid == "json" else canonical_json(different)
    rows.to_csv(table, index=False)
    stage_existing_test_files(
        [table],
        producer_family="dsv4_attention",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="v0.28.0",
    )
    replica.moe_gating_routing_runtime_path = "balanced_topk"
    with pytest.raises(DeepSeekV4CoverageError, match=r"routing identity mismatch \(moe_routing\)"):
        load(table, model, replica)

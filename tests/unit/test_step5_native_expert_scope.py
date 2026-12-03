"""Selected native expert scope removes duplicate shuffle duration and counts."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.config import global_vars
from frontier.config.model_config import BaseModelConfig
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.types import ClusterType, MeasurementType
from tests.unit.predictor_cache_fixtures import trained_costs
from tests.helpers.provenance_fixtures import stage_existing_test_files
from tests.unit.test_step5_measured_ffn import _tables
from test_step5_measured_public_predictor import _public_predictor
from frontier.entities import Batch, EPBatchGroup, Request
from frontier.scheduler.utils.batch_builders import build_ep_lane_batch
from tests.unit.test_step5_measured_ffn_replay import _lane
from frontier.scheduler.utils.forward_start_agreement import bind_forward_start


@pytest.fixture(scope="module")
def routed_rows(tmp_path_factory):
    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    _, path = _tables(tmp_path_factory.mktemp("expert_scope"), model)
    frame = pd.read_csv(path)
    fp8 = frame["moe_routed_precision"].str.upper().eq("FP8")
    frame["moe_native_backend"] = fp8.map({True: "DEEPGEMM", False: "TRITON"})
    frame["moe_native_experts_class"] = fp8.map({
        True: "TritonOrDeepGemmExperts", False: "TritonExperts",
    })
    return model, frame


def test_scope_retained_per_precision_and_legacy_identity_unchanged(routed_rows):
    model, frame = routed_rows
    selected = step5_operator_training_rows("moe_grouped_gemm", frame,
        {"step5_generic_compute": model}, MeasurementType.KERNEL_ONLY)
    assert len(selected) == 2
    for rows, context in selected:
        identity = context["measurement_identity"]
        for field in ("moe_native_backend", "moe_native_experts_class"):
            assert identity[field] == rows[field].iloc[0]
    legacy = frame.drop(columns=["moe_native_backend", "moe_native_experts_class"])
    for _, context in step5_operator_training_rows("moe_grouped_gemm", legacy,
            {"step5_generic_compute": model}, MeasurementType.KERNEL_ONLY):
        assert "moe_native_backend" not in context["measurement_identity"]
        assert "moe_native_experts_class" not in context["measurement_identity"]


@pytest.mark.parametrize("invalid", ["one_field", "missing_row", "missing_group", "mixed", "unknown"])
def test_malformed_native_scope_rejected(routed_rows, invalid):
    model, rows = routed_rows
    rows = rows.copy()
    if invalid == "one_field":
        rows = rows.drop(columns=["moe_native_backend"])
    elif invalid == "missing_row":
        rows.loc[0, "moe_native_backend"] = None
    elif invalid == "missing_group":
        rows.loc[rows["moe_routed_precision"].str.upper().eq("FP8"), "moe_native_backend"] = None
    elif invalid == "mixed":
        rows.loc[0, "moe_native_backend"] = "TRITON"
    else:
        rows["moe_native_experts_class"] = "UnclassifiedExperts"
    with pytest.raises(ValueError, match="native expert scope"):
        step5_operator_training_rows("moe_grouped_gemm", rows,
            {"step5_generic_compute": model}, MeasurementType.KERNEL_ONLY)


@pytest.mark.parametrize("role", [ClusterType.PREFILL, ClusterType.DECODE])
@pytest.mark.parametrize("graph_mode", ["none", "full_decode_only", "full_and_piecewise"])
def test_public_native_scope_owns_shuffle_for_selected_family(tmp_path, monkeypatch, role, graph_mode):
    predictor, replica, scheduler, manager, _ = _public_predictor(
        tmp_path, monkeypatch, role=role, graph_mode=graph_mode, native_kernel=True,
    )
    captured = graph_mode != "none"
    full = graph_mode == "full_decode_only"
    request = Request(arrived_at=0., num_prefill_tokens=8192, num_decode_tokens=2,
                      num_processed_tokens=8192 if full else 8176)
    batch = Batch(replica_id=0, requests=[request], num_tokens=[1 if full else 16],
                  is_moe=True, request_is_decoding=[full],
                  num_context_tokens=[8192 if full else 8176])
    bind_forward_start([batch], group_id=0, request_capacity=scheduler.batch_size_cap,
                       capture_sizes=global_vars.get_cudagraph_capture_sizes())
    assert batch.forward_start_descriptor.graph_mode == (
        "NONE" if not captured else "FULL" if full else "PIECEWISE")
    source = batch
    for layer, precision in ((3, "FP8"), (88, "BF16")):
        lane = _lane(replica.model_config, tokens=sum(source.num_tokens))
        batch = build_ep_lane_batch(source_batch=source, layer_id=layer, ep_id=0,
            layer_workload=SimpleNamespace(lane=lambda _: lane),
            create_batch_group=lambda *args: EPBatchGroup(*args, role, is_moe=True),
            cluster_type=role)
        for cache_pass in ("cold", "warm"):
            # This public stage queries shuffle before grouped GEMM; no previous
            # grouped cost exists when the first selected layer is evaluated.
            result = predictor.predict_stage_execution_time(
                batch, 0, role, layer_id=layer, include_attention=False,
            ).layer_execution_times[0]
            costs = result._step5_ffn_operator_costs
            assert costs["moe_grouped_gemm"]["precision"] == precision
            assert ("moe_shuffling" not in costs) == captured, cache_pass
            expected = sum(cost["duration_ms"] for cost in costs.values())
            assert result.moe_or_mlp_time_component.total_time() == pytest.approx(expected)
            expected_count = 7 * (8 if captured else 9)
            expected_gap = .002 * expected_count if captured else 0.
            assert result.kernel_gap_time == pytest.approx(expected_gap)
            assert result.get_single_layer_post_attention_time() == pytest.approx(expected + expected_gap)
            with predictor._step5_measured_layer(layer):
                fitted, _ = predictor._step5_ffn_model("moe_grouped_gemm")
                assert fitted._frontier_measurement_identity == fitted._frontier_kernel_count_model._frontier_measurement_identity
                identity = json.loads(fitted._frontier_measurement_identity)
                assert ("moe_native_backend" in identity) == captured
                if "moe_native_backend" in identity:
                    with pytest.raises(TypeError, match="EPLaneWorkload"):
                        predictor._get_moe_shuffling_time(batch, moe_tokens_input=1)
                    # Inclusive experts must not require a separate shuffle model.
                    with monkeypatch.context() as context:
                        context.setattr(predictor, "_operator_costs", trained_costs(predictor, {}))
                        with predictor._counting_kernels() as counts:
                            assert predictor._get_moe_shuffling_time(batch) == 0
                        assert counts.operators == {}
            # The other public caller queries grouped GEMM before shuffle.
            with predictor._counting_kernels() as counts:
                component = predictor.predict_moe_layer_time(batch, layer, role)
            assert ("moe_shuffling" not in component._step5_ffn_operator_costs) == captured
            assert ("moe_shuffling" not in counts.operators) == captured


def test_native_scope_invalidates_old_cache_and_reloads_the_new_pair(tmp_path, routed_rows, monkeypatch):
    from frontier.execution_time_predictor import step5
    from frontier.config.precision_type import PrecisionType
    from tests.unit.test_step5_measured_ffn import _ffn, _replica
    from tests.unit.test_step5_measured_training import _manager

    model, rows = routed_rows
    linear, moe = _tables(tmp_path, model)
    rows.to_csv(moe, index=False)
    stage_existing_test_files(
        [moe],
        producer_family="moe",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="step-5-preview",
    )
    select = step5.step5_operator_training_rows

    def old_identity(*args, **kwargs):
        # Reproduce the pre-correction metadata loss with the same source rows.
        selected = select(*args, **kwargs)
        for _, context in selected:
            for name in ("moe_native_backend", "moe_native_experts_class"):
                context["measurement_identity"].pop(name, None)
        return selected

    cache = tmp_path / "cache"
    old = _manager(cache)
    with monkeypatch.context() as context:
        context.setattr(step5, "step5_operator_training_rows", old_identity)
        _ffn(old, model, (linear, moe))
    old_files = {path.name: path.read_bytes() for path in cache.glob("moe_grouped_gemm*.pkl")}
    contract = old._resolve_typed_layer_contract("moe_grouped_gemm", ClusterType.MONOLITHIC,
        _replica(model), is_moe_model=True, layer_id=3)
    previous = {precision: old.get_model("moe_grouped_gemm", precision=precision.name,
        layer_contract=contract) for precision in (PrecisionType.FP8, PrecisionType.BF16)}
    current = {}
    for cache_pass in ("cold", "warm"):
        manager = _manager(cache)
        _ffn(manager, model, (linear, moe))
        for precision in previous:
            fitted = manager.get_model("moe_grouped_gemm", precision=precision.name,
                                       layer_contract=contract)
            for estimate in (fitted, fitted._frontier_kernel_count_model):
                assert "moe_native_experts_class" in json.loads(estimate._frontier_measurement_identity)
            assert fitted._frontier_measurement_identity == fitted._frontier_kernel_count_model._frontier_measurement_identity
            assert fitted._frontier_model_hash != previous[precision]._frontier_model_hash
            assert fitted._frontier_kernel_count_model._frontier_model_hash != previous[precision]._frontier_kernel_count_model._frontier_model_hash
            if cache_pass == "warm":
                assert fitted._frontier_model_hash == current[precision]._frontier_model_hash
                assert fitted._frontier_exact_lookup == current[precision]._frontier_exact_lookup
            current[precision] = fitted
    assert {name: (cache / name).read_bytes() for name in old_files} == old_files

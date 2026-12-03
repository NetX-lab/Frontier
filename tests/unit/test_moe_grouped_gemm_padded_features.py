"""Grouped-GEMM features from moe_align_block_size's padded token count (decisions T33-C2-F, T43-PAD).

The padding uses the BLOCK_SIZE_M ranges of vLLM's kernel config that the MoE profiler records.
"""

from __future__ import annotations

import json

from types import SimpleNamespace
from typing import Any

import pandas as pd
from unittest.mock import patch

import pytest

from tests.unit.predictor_cache_fixtures import trained_costs
from tests.helpers.provenance_fixtures import stage_existing_test_files

from frontier.execution_time_predictor.moe_dataset_training import (
    BLOCK_SIZE_M_COLUMN,
    BLOCK_SIZE_M_RANGES_COLUMN,
    NUM_TOKENS_POST_PADDED_COLUMN,
    block_size_m_ranges,
    select_moe_operator_features,
)
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import (
    SklearnMoEExecutionTimePredictor,
)
from frontier.moe_ep_workload import EPLaneWorkload, split_global_expert_tokens_into_lanes
from frontier.moe_load_imbalance import (
    MOE_GROUPED_GEMM_PADDED_FEATURES,
    MOE_LOAD_IMBALANCE_FEATURES,
    MOE_SHUFFLING_FEATURES,
    block_size_m_for_tokens,
    moe_grouped_gemm_schema,
    moe_shuffling_smallest_calls,
)
from frontier.operator_work.grouped_gemm import (
    GROUPED_GEMM_LANE_WORK_COUNTS, GROUPED_GEMM_WORK_FEATURES, LOCAL_PADDED_ROWS_COLUMN,
    grouped_gemm_smallest_calls, num_tokens_post_padded,
)
from frontier.types import ClusterType, MeasurementType


def test_padded_count_rounds_each_expert_up_to_the_block() -> None:
    assert num_tokens_post_padded([128] * 128, 64) == 16384
    assert num_tokens_post_padded([130] * 128, 64) == 24576
    assert num_tokens_post_padded([0, 1, 16, 17], 16) == 0 + 16 + 16 + 32


def test_block_size_comes_from_the_kernel_config_range_of_the_step() -> None:
    # vLLM's default config for 128 local experts: 16 up to 128 tokens, 64 above.
    default_ranges = ((1, 128, 16), (129, 256, 64))
    # A tuned config with keys 64 (16) and 256 (64): the nearest key changes after 160 tokens.
    tuned_ranges = ((1, 160, 16), (161, 256, 64))

    assert block_size_m_for_tokens(default_ranges, 1) == 16
    assert block_size_m_for_tokens(default_ranges, 128) == 16
    assert block_size_m_for_tokens(default_ranges, 129) == 64
    assert block_size_m_for_tokens(tuned_ranges, 150) == 16
    assert block_size_m_for_tokens(tuned_ranges, 161) == 64
    assert block_size_m_for_tokens(tuned_ranges, 256) == 64
    with pytest.raises(ValueError, match="above the largest profiled MoE row"):
        block_size_m_for_tokens(tuned_ranges, 257)


def _moe_rows(**columns: list[Any]) -> pd.DataFrame:
    rows = {"num_tokens": [8, 8, 16], "time_stats.moe_grouped_gemm.median": [1.0, 1.1, 2.0]}
    rows.update(columns)
    return pd.DataFrame(rows)


def _load_columns() -> dict[str, list[float]]:
    return {name: [1.0, 2.0, 3.0] for name in MOE_LOAD_IMBALANCE_FEATURES}


# Kernel-config ranges of the 8-, 8- and 16-token rows: 16 up to 12 tokens, 64 above.
_ROW_RANGES = [json.dumps([[1, 8, 16]])] * 2 + [json.dumps([[1, 12, 16], [13, 16, 64]])]


def test_known_local_padding_trains_grouped_gemm_on_domain_and_lane_work() -> None:
    op_df = _moe_rows(
        **{
            **_load_columns(),
            "expert_parallel_size": [1] * 3, "router_topk": [2] * 3,
            "total_routed_tokens": [16, 16, 32], "num_experts_per_device": [32] * 3,
            "expert_utilization": [0.5, 17 / 32, 0.25],
            NUM_TOKENS_POST_PADDED_COLUMN: [256, 272, 512],
            BLOCK_SIZE_M_COLUMN: [16, 16, 64],
            BLOCK_SIZE_M_RANGES_COLUMN: _ROW_RANGES,
        },
    )

    training_df, features = select_moe_operator_features("moe_grouped_gemm", op_df)

    assert features == list(GROUPED_GEMM_WORK_FEATURES)
    assert training_df[features].values.tolist() == [[16, 256], [16, 272], [32, 512]]
    schema = moe_grouped_gemm_schema(features)
    assert schema.uses_block_size_m_ranges and schema.per_unit_time_fit
    mixed = op_df.assign(expert_parallel_size=2, load_distribution="uniform",
                         **{LOCAL_PADDED_ROWS_COLUMN: [128, None, 256]})
    known = mixed.fillna({LOCAL_PADDED_ROWS_COLUMN: 144})
    selected, names = select_moe_operator_features("moe_grouped_gemm", known)
    assert names == list(GROUPED_GEMM_WORK_FEATURES)
    assert selected[names].values.tolist() == [[16, 128], [16, 144], [32, 256]]
    legacy, features = select_moe_operator_features("moe_grouped_gemm", mixed)
    assert features == list(MOE_GROUPED_GEMM_PADDED_FEATURES)
    assert legacy["num_tokens_post_padded"].tolist() == [256, 272, 512]
    schema = moe_grouped_gemm_schema(features)
    assert schema.uses_block_size_m_ranges and not schema.per_unit_time_fit
    assert block_size_m_ranges(training_df) == ((1, 12, 16), (13, 16, 64))
    shuffling_df, shuffling_features = select_moe_operator_features("moe_shuffling", op_df)
    assert shuffling_features == list(MOE_SHUFFLING_FEATURES) == ["domain_routed_rows", *MOE_LOAD_IMBALANCE_FEATURES]
    assert shuffling_df["domain_routed_rows"].tolist() == [16, 16, 32]
    assert shuffling_df[op_df.columns].equals(op_df)


def test_rows_that_separate_the_active_experts_train_grouped_gemm_on_them_too() -> None:
    op_df = pd.DataFrame({
        **{name: [1.0] * 5 for name in MOE_LOAD_IMBALANCE_FEATURES},
        "num_tokens": [4, 8, 8, 16, 16],
        "time_stats.moe_grouped_gemm.median": [1.0, 1.1, 1.2, 2.0, 2.1],
        "expert_parallel_size": [1] * 5, "router_topk": [2] * 5,
        "total_routed_tokens": [8, 16, 16, 32, 32], "num_experts_per_device": [32] * 5,
        "expert_utilization": [0.25, 0.5, 0.25, 0.5, 0.25],
        NUM_TOKENS_POST_PADDED_COLUMN: [128, 256, 192, 1024, 512],
        BLOCK_SIZE_M_COLUMN: [16, 16, 16, 64, 64],
        BLOCK_SIZE_M_RANGES_COLUMN: [json.dumps([[1, 8, 16]])] * 3 + [json.dumps([[1, 12, 16], [13, 16, 64]])] * 2,
    })

    training_df, features = select_moe_operator_features("moe_grouped_gemm", op_df)

    assert features == list(GROUPED_GEMM_LANE_WORK_COUNTS)
    assert training_df[features].values.tolist() == [
        [8, 128, 8], [16, 256, 16], [16, 192, 8], [32, 1024, 16], [32, 512, 8],
    ]
    schema = moe_grouped_gemm_schema(features)
    assert schema.uses_block_size_m_ranges and schema.per_unit_time_fit


def test_smallest_calls_route_one_token():
    assert grouped_gemm_smallest_calls(2, 1, 4) == {
        "lane with local rows": dict(domain_routed_rows=2, local_padded_rows=8, active_local_experts=2),
    }
    assert grouped_gemm_smallest_calls(2, 4, 4) == {
        "lane with local rows": dict(domain_routed_rows=2, local_padded_rows=4, active_local_experts=1),
        "lane without local rows": dict(domain_routed_rows=2),
    }
    assert moe_shuffling_smallest_calls(2) == {"one token": dict(domain_routed_rows=2)}


def test_tables_without_the_padded_column_keep_the_previous_features() -> None:
    load_df = _moe_rows(**_load_columns())
    assert select_moe_operator_features("moe_grouped_gemm", load_df) == (load_df, list(MOE_LOAD_IMBALANCE_FEATURES))

    plain_df = _moe_rows()
    assert select_moe_operator_features("moe_grouped_gemm", plain_df) == (plain_df, ["num_tokens"])
    assert select_moe_operator_features("moe_gating_linear", load_df) == (load_df, ["num_tokens"])

    partial_df = _moe_rows(total_routed_tokens=[16, 16, 32])
    with pytest.raises(ValueError, match="Partial load imbalance features"):
        select_moe_operator_features("moe_grouped_gemm", partial_df)
    assert select_moe_operator_features("moe_shuffling", partial_df) == (partial_df, ["num_tokens"])


def test_padded_column_must_cover_every_row() -> None:
    op_df = _moe_rows(**{NUM_TOKENS_POST_PADDED_COLUMN: [256, None, 512], BLOCK_SIZE_M_COLUMN: [16, None, 64]})

    with pytest.raises(ValueError, match="1 of 3 MoE rows lack"):
        select_moe_operator_features("moe_grouped_gemm", op_df)


def test_a_padded_table_without_block_size_ranges_is_rejected() -> None:
    op_df = _moe_rows(**{NUM_TOKENS_POST_PADDED_COLUMN: [256, 272, 512], BLOCK_SIZE_M_COLUMN: [16, 16, 64]})

    with pytest.raises(ValueError, match="re-profile the MoE table"):
        block_size_m_ranges(op_df)
    with pytest.raises(ValueError, match="1 of 3 MoE rows lack"):
        block_size_m_ranges(op_df.assign(**{BLOCK_SIZE_M_RANGES_COLUMN: [None, *_ROW_RANGES[1:]]}))


def test_a_row_block_size_that_disagrees_with_the_ranges_is_rejected() -> None:
    op_df = _moe_rows(
        **{
            NUM_TOKENS_POST_PADDED_COLUMN: [256, 256, 512],
            BLOCK_SIZE_M_COLUMN: [16, 64, 64],
            BLOCK_SIZE_M_RANGES_COLUMN: _ROW_RANGES,
        }
    )

    with pytest.raises(ValueError, match=r"\(8, 64\)\] disagree"):
        block_size_m_ranges(op_df)


class _ConcreteMoEPredictor(SklearnMoEExecutionTimePredictor):
    def _get_grid_search_params(self):
        return {}

    def _get_estimator(self):
        raise AssertionError("not used")


class _RecordingPaddedModel:
    def __init__(self, block_size_m_ranges: tuple[tuple[int, int, int], ...], features) -> None:
        self.n_features_in_ = 2
        self._frontier_feature_names = list(features)
        self._frontier_block_size_m_ranges = block_size_m_ranges
        self.seen: list[list[float]] = []

    def predict(self, features: Any) -> list[float]:
        assert list(features.columns) == self._frontier_feature_names
        self.seen.append(features.iloc[0].tolist())
        return [0.5]


def _padded_predictor(
    exact_lookup: dict[tuple[float, ...], float],
    block_size_m_ranges: tuple[tuple[int, int, int], ...] = ((1, 8, 16), (9, 16, 64)),
    features=GROUPED_GEMM_WORK_FEATURES,
    operator: str = "moe_grouped_gemm",
) -> tuple[_ConcreteMoEPredictor, _RecordingPaddedModel]:
    predictor = _ConcreteMoEPredictor.__new__(_ConcreteMoEPredictor)
    predictor._cluster_type = ClusterType.MONOLITHIC
    predictor._active_measurement_type = MeasurementType.KERNEL_ONLY
    predictor._supports_operation = lambda _operation: True
    model = _RecordingPaddedModel(block_size_m_ranges, features)
    predictor._model_config = SimpleNamespace(embedding_dim=8, mlp_hidden_dim=16)
    predictor._operator_costs = trained_costs(predictor, {
        operator: {
            "_on_demand_prediction": True,
            "_model": model,
            "_feature_names": list(features),
            "_exact_lookup": exact_lookup,
        }
    })
    return predictor, model


def _lane(local_token_counts: tuple[int, ...]) -> EPLaneWorkload:
    return EPLaneWorkload(
        ep_id=0,
        moe_expert_parallel_size=1,
        total_expert_num=len(local_token_counts),
        owned_expert_ids=tuple(range(len(local_token_counts))),
        local_token_counts=local_token_counts,
        global_token_counts=local_token_counts,
        routed_token_count=sum(local_token_counts),
        router_topk=2,
    )


def _batch(effective_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_prefill_tokens=0,
        get_effective_total_tokens_rounded=lambda _cluster_type: effective_tokens,
    )


def test_runtime_pads_each_local_expert_with_the_block_size_of_the_step() -> None:
    predictor, model = _padded_predictor({})

    # 10 pre-routing tokens -> range 9..16 -> BLOCK_SIZE_M 64.
    assert predictor._get_grouped_gemm_time(_lane((17, 3, 0, 0)), batch=_batch(10)) == 0.5
    # 8 pre-routing tokens -> range 1..8 -> BLOCK_SIZE_M 16.
    assert predictor._get_grouped_gemm_time(_lane((13, 3, 0, 0)), batch=_batch(8)) == 0.5

    assert model.seen == [[20.0, 128.0], [16.0, 32.0]]


def test_a_step_between_profiled_rows_pads_with_the_kernel_config_block_size() -> None:
    # bf16, 128 local experts, top-k 2, no tuned config: vLLM selects 16 up to 128 tokens.
    # The 64- and 256-token profiled rows record 16 and 64; the 100-token step uses 16,
    # not the 256-token row's 64 (8,192 padded rows).
    predictor, model = _padded_predictor({}, block_size_m_ranges=((1, 128, 16), (129, 256, 64)))

    predictor._get_grouped_gemm_time(_lane((2,) * 72 + (1,) * 56), batch=_batch(100))

    assert model.seen == [[200.0, 2048.0]]


def test_runtime_padded_features_hit_the_profiled_row_exactly() -> None:
    predictor, model = _padded_predictor({(16.0, 32.0): 0.25})

    assert predictor._get_grouped_gemm_time(_lane((13, 3, 0, 0)), batch=_batch(8)) == 0.25
    assert model.seen == []


def test_work_query_matches_the_previous_ep1_counts_and_refuses_unknown_block_size():
    lane = _lane((17, 3, 0, 0))
    for features in (GROUPED_GEMM_LANE_WORK_COUNTS, GROUPED_GEMM_WORK_FEATURES, MOE_GROUPED_GEMM_PADDED_FEATURES):
        predictor, _ = _padded_predictor({}, features=features)
        with patch.object(predictor._operator_costs, "_time_for_features", return_value=1.5) as lookup:
            assert predictor._get_grouped_gemm_time(lane, batch=_batch(10)) == 1.5
        assert lookup.call_args.args == ("moe_grouped_gemm", dict(zip(features, (20, 128, 2))))
        with pytest.raises(ValueError, match="above the largest profiled MoE row"):
            predictor._get_grouped_gemm_time(lane, batch=_batch(17))


def test_each_ep_rank_pads_every_expert_of_the_domain() -> None:
    predictor, model = _padded_predictor({}, features=MOE_GROUPED_GEMM_PADDED_FEATURES)
    lanes = split_global_expert_tokens_into_lanes(
        {0: 17, 1: 3, 2: 5, 3: 0},
        total_expert_num=4,
        moe_expert_parallel_size=2,
        router_topk=2,
    )

    # 10 pre-routing tokens -> BLOCK_SIZE_M 64; experts 0, 1 and 2 each pad to one block.
    for lane in lanes:
        assert predictor._get_grouped_gemm_time(lane, batch=_batch(10)) == 0.5

    assert model.seen == [[20.0, 192.0], [5.0, 192.0]]


def test_work_query_counts_the_domain_on_a_lane_without_local_rows():
    _, empty = split_global_expert_tokens_into_lanes(
        {0: 8, 1: 8, 2: 0, 3: 0}, total_expert_num=4, moe_expert_parallel_size=2, router_topk=2,
    )
    predictor, model = _padded_predictor({})
    assert predictor._get_grouped_gemm_time(empty, batch=_batch(8)) == 0.5
    assert model.seen == [[16., 0.]]
    legacy, model = _padded_predictor({}, features=MOE_GROUPED_GEMM_PADDED_FEATURES)
    assert legacy._get_grouped_gemm_time(empty, batch=_batch(8)) == 0.
    assert model.seen == []


def test_shuffling_query_counts_the_rows_of_the_domain():
    predictor, model = _padded_predictor({}, features=MOE_SHUFFLING_FEATURES, operator="moe_shuffling")
    model.n_features_in_ = len(MOE_SHUFFLING_FEATURES)
    predictor._step5_measured_layer_metadata = None
    hot, cold = split_global_expert_tokens_into_lanes(
        {0: 8, 1: 4, 2: 4, 3: 0}, total_expert_num=4, moe_expert_parallel_size=2, router_topk=2,
    )
    for lane in (hot, cold):
        assert predictor._get_moe_shuffling_time(_batch(8), moe_tokens_input=lane) == 0.5
    queries = [dict(zip(MOE_SHUFFLING_FEATURES, seen)) for seen in model.seen]
    assert [query["domain_routed_rows"] for query in queries] == [16, 16]
    assert [query["total_routed_tokens"] for query in queries] == [12, 4]
    assert [query["expert_utilization"] for query in queries] == [1., .5]
    # A lane without rows of its own costs nothing, as before the domain count.
    _, empty = split_global_expert_tokens_into_lanes(
        {0: 12, 1: 4, 2: 0, 3: 0}, total_expert_num=4, moe_expert_parallel_size=2, router_topk=2,
    )
    assert predictor._get_moe_shuffling_time(_batch(8), moe_tokens_input=empty) == 0.
    assert len(model.seen) == 2


def _position_source_rows(model, *, quant_dtype="float8_e4m3fn", context="standalone_legacy"):
    from frontier.config.precision_type import PrecisionType
    from frontier.operators.binding import bind_operator_query
    from frontier.operators.families import get_moe_profiling_operators
    from frontier.profiling.moe.inputs import MoESourceFrame, MoERoutingProfileInput, MoERoutingProfileCell
    from frontier.entities import Batch, Request
    from frontier.entities.batch import DummyForwardBatch
    from frontier.config import global_vars
    from frontier.scheduler.utils.forward_start_agreement import bind_forward_start
    from frontier.moe_routing_policy import build_wave_routing_source
    from tests.unit.test_moe_position_routing import materialize
    native = dict(model_architecture_profile="step5", routing_runtime_path="position_cyclic",
                  quant_dtype=quant_dtype, defer_input_quant=False)
    contracts, facts = {}, {}
    for spec in get_moe_profiling_operators(native):
        contract = model.get_model_architecture_profile().resolve_layer_contract(
            model, layer_id=3, operator_name=spec.name, attention_tp_size=8,
            ffn_tp_size=8, moe_tp_size=1, expert_parallel_size=16)
        contracts[spec.name] = contract.typed_metadata_identity()
        if spec.ep_agnostic:
            name = spec.name + ("__prefill_hot" if spec.precision_name() == "moe_gating" and context == "prefill_hot" else "")
            facts[name] = dict(spec=spec, binding=bind_operator_query(spec.name), layer_contract=contract,
                model_name=name, native_context=native, frame_scope="source_local", gating_runtime_context=context,
                precision=PrecisionType.FP32 if spec.precision_name() == "moe_gating" else PrecisionType.FP8,
                feature_columns=("num_tokens", "live_routing_token_count"), row_metadata=dict(moe_layer_ids="3-87", gathered_physical_rows=16, moe_prediction_coverage="operator_curves"))
    rows = []
    for live in (0, 4):
        batch = Batch(0, [Request(0, 6144, 1024)], [live], is_moe=True, num_context_tokens=[6128]) if live else DummyForwardBatch(0, 0, 0)
        batches = {0: batch, 1: DummyForwardBatch(0, 0, 0)}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")
            bind_forward_start(list(batches.values()), group_id=0, request_capacity=128,
                               capture_sizes=[8])
            source = build_wave_routing_source(batches, policy_id="position_cyclic", cluster_type=ClusterType.DECODE,
                gathered_physical_rows=16, model_config=model)
        lane = source.source_lanes[0]
        frame = MoESourceFrame(0, tuple(i.length for i in lane.intervals), tuple(i.start for i in lane.intervals), lane.physical_rows, context)
        assert materialize(source).live_routing_token_count == live
        routing = MoERoutingProfileInput("live" if live else "empty",
            (frame, MoESourceFrame(1, (), (), source.source_lanes[1].physical_rows, context)), source.gathered_physical_rows, "operator_curves")
        cell = MoERoutingProfileCell(routing, "source_local", 0)
        row = dict(moe_prediction_coverage="operator_curves", gathered_physical_rows=16, num_tokens=frame.physical_rows, live_routing_token_count=frame.live_rows,
            masked_routing_token_count=frame.physical_rows-frame.live_rows, moe_input_id=routing.moe_input_id,
            moe_source_lane_id=cell.source_lane_id, moe_ep_rank=cell.ep_id,
            routing_input=json.dumps(cell.to_json()["routing_input"]),
            num_tensor_parallel_workers=1, expert_parallel_size=16, moe_frame_scope="source_local",
            gating_runtime_context=context, moe_layer_ids="3-87", model_architecture_profile="step5",
            routing_runtime_path="position_cyclic", profiling_precision="BF16", measurement_type="CUDA_EVENT",
            runtime_stack_signature="cpu_fixture_unadmitted", evidence_kind="cpu_fixture",
            quant_signature=model.get_quant_signature(),
            typed_operator_contracts=json.dumps({name: value for name, value in contracts.items() if name != "moe_grouped_gemm"}))
        for fact in facts.values():
            name = fact["spec"].name
            row.update({f"time_stats.{name}.median": 1. + live, f"time_stats.{name}.kernel_count": 3})
        rows.append(row)
    return pd.DataFrame(rows), facts


def test_moe_loader_derives_family_once_without_skipping_unselected_rows(tmp_path):
    from unittest.mock import patch
    from frontier.attention import step5
    from frontier.config.model_config import BaseModelConfig
    from frontier.execution_time_predictor.profiling_dataframe_loaders import ProfilingDataFrameLoaders

    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    rows, facts = _position_source_rows(model)
    rows = pd.concat([rows, rows.iloc[:1].assign(moe_layer_ids="3")], ignore_index=True)
    path = tmp_path / "moe.csv"
    rows.to_csv(path, index=False)
    stage_existing_test_files([path], producer_family="moe")
    fact = facts["moe_input_quantize"]
    replica = SimpleNamespace(model_config=model)
    loader = ProfilingDataFrameLoaders()
    expected = pd.read_csv(path, float_precision="round_trip")
    with patch.object(step5, "validate_step5_config", wraps=step5.validate_step5_config) as derive:
        for _ in range(2):
            derive.reset_mock()
            loaded = loader._load_moe_df(str(path), replica, tensor_parallel_size=1,
                layer_contract=fact["layer_contract"], operator_name="moe_input_quantize", operator_facts=fact)
            pd.testing.assert_frame_equal(loaded, expected.iloc[:2].assign(
                source_profiling_precision="BF16", profiling_precision="FP8"))
            assert derive.call_count == 1
        typed = json.loads(rows.loc[2, "typed_operator_contracts"])
        typed["moe_gating_linear"]["tensor_parallel_mode"] = "invalid"
        rows.loc[2, "typed_operator_contracts"] = json.dumps(typed)
        rows.to_csv(path, index=False)
        stage_existing_test_files([path], producer_family="moe")
        derive.reset_mock()
        with pytest.raises(ValueError, match="tensor_parallel_mode"):
            loader._load_moe_df(str(path), replica, tensor_parallel_size=1,
                layer_contract=fact["layer_contract"], operator_name="moe_input_quantize", operator_facts=fact)
        assert derive.call_count == 1


def test_selected_sources_reach_real_preflights_loader_and_both_trainers_before_old_helpers(tmp_path, monkeypatch):
    from frontier.config.model_config import BaseModelConfig
    from frontier.execution_time_predictor.moe_dataset_training import MoeDatasetTraining
    from frontier.execution_time_predictor.step5 import step5_operator_training_rows
    from tests.unit.test_step5_measured_training import _manager
    from tests.unit.test_step5_measured_ffn import _config, _tables
    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    replica = SimpleNamespace(model_config=model, model_name="stepfun-ai/Step-5-Preview", device="h800",
        attn_tensor_parallel_size=8, moe_tensor_parallel_size=1, moe_expert_parallel_size=16,
        moe_routing_distribution_type="position_cyclic", speculative_decoding_config=None)
    linear, moe = _tables(tmp_path, model, expert_parallel_size=16)
    linear_rows = pd.read_csv(linear)
    linear_rows["measurement_type"] = "CUDA_EVENT"
    linear_rows.to_csv(linear, index=False)
    stage_existing_test_files([linear], producer_family="linear_op", vllm_version_label="step-5-preview")
    rows, facts = _position_source_rows(model)
    rows.to_csv(moe, index=False)
    stage_existing_test_files([moe], producer_family="moe", vllm_version_label="step-5-preview")
    manager = _manager(tmp_path / "selected", MeasurementType.CUDA_EVENT)
    manager._cluster_configs = {ClusterType.MONOLITHIC: SimpleNamespace(replica_config=replica)}
    def forbidden(*args, **kwargs):
        pytest.fail("unbound legacy MoE helper reached")
    monkeypatch.setattr(manager, "_get_moe_op_tp_key", forbidden)
    monkeypatch.setattr(manager, "_is_moe_op_ep_agnostic", forbidden)
    manager._validate_moe_dataset_contract(str(moe), replica, list(facts), ClusterType.MONOLITHIC, operator_facts=facts)
    prepare = facts["moe_input_quantize"]
    loaded = manager._load_moe_df(str(moe), replica, tensor_parallel_size=1, expert_parallel_size=None,
        layer_contract=prepare["layer_contract"], operator_name="moe_input_quantize", operator_facts=prepare)
    assert loaded["profiling_precision"].tolist() == ["FP8", "FP8"]
    assert loaded["source_profiling_precision"].tolist() == ["BF16", "BF16"]
    models = manager._train_ffn_models_for_cluster(ClusterType.MONOLITHIC, replica, _config(),
        str(linear), str(moe), True, set(), operator_facts=facts)
    for name in facts:
        fitted = models[name]
        assert fitted._frontier_exact_lookup[(8., 0.)] == 1.
        assert fitted._frontier_kernel_count_model._frontier_exact_lookup[(8., 0.)] == 3
        assert set(fitted._frontier_exact_lookup) == set(fitted._frontier_kernel_count_model._frontier_exact_lookup)
    warm = _manager(tmp_path / "selected", MeasurementType.CUDA_EVENT)
    warm._cluster_configs = manager._cluster_configs
    monkeypatch.setattr(warm, "_get_moe_op_tp_key", forbidden)
    monkeypatch.setattr(warm, "_is_moe_op_ep_agnostic", forbidden)
    monkeypatch.setattr(warm, "_create_estimator_and_params", forbidden)
    reloaded = warm._train_ffn_models_for_cluster(ClusterType.MONOLITHIC, replica, _config(),
        str(linear), str(moe), True, set(), operator_facts=facts)
    for name in facts:
        assert reloaded[name]._frontier_model_hash == models[name]._frontier_model_hash
        assert reloaded[name]._frontier_kernel_count_model._frontier_measurement_identity == reloaded[name]._frontier_measurement_identity
    rebound_facts = {name: {**item, "native_context": {**item["native_context"], "backend": "cpu_fixture_other"}} for name, item in facts.items()}
    rebound = manager._train_ffn_models_for_cluster(ClusterType.MONOLITHIC, replica, _config(), str(linear), str(moe), True, set(), operator_facts=rebound_facts)
    assert rebound["moe_gating_linear"]._frontier_model_hash != models["moe_gating_linear"]._frontier_model_hash
    with pytest.raises(ValueError, match="shared ExecutionTimePredictionModelManager"):
        MoeDatasetTraining._train_moe_models(SimpleNamespace(_moe_input_file=str(moe)))
    hot, hot_facts = _position_source_rows(model, context="prefill_hot")
    _, bound = step5_operator_training_rows("moe_gating_linear__prefill_hot", hot,
        dict(operator_facts=hot_facts["moe_gating_linear__prefill_hot"], input_file=str(moe),
             cluster_type=str(ClusterType.MONOLITHIC)), MeasurementType.CUDA_EVENT)[0]
    assert bound["measurement_identity"]["gating_runtime_context"] == "prefill_hot"
    bf16, bf16_facts = _position_source_rows(model, quant_dtype=None)
    assert "moe_input_quantize" not in bf16_facts


@pytest.mark.parametrize("damage", ["zero", "opposite", "typed", "missing", "physical", "context"])
def test_selected_source_filter_rejects_unmeasured_or_wrong_physical_rows(damage):
    from frontier.config.model_config import BaseModelConfig
    from frontier.moe_routing_runtime import filter_moe_operator_rows
    model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    rows, facts = _position_source_rows(model)
    if damage == "zero": rows.loc[0, "time_stats.moe_input_quantize.median"] = 0
    if damage == "opposite": rows["time_stats.moe_grouped_gemm.median"] = 0
    if damage == "typed": rows["typed_operator_contracts"] = "{}"
    if damage == "missing": rows = rows.drop(columns="time_stats.moe_input_quantize.kernel_count")
    if damage == "physical": rows.loc[0, "masked_routing_token_count"] = 7
    if damage == "context": rows["gating_runtime_context"] = "prefill_hot"
    with pytest.raises(ValueError):
        filter_moe_operator_rows(rows, operator_facts=facts["moe_gating_linear"],
            requested_runtime_path="position_cyclic", source_name="explicit_cpu_source_fixture")


def test_selected_output_inventory_uses_declared_cells_without_structural_zero_fill():
    from frontier.config.model_config import BaseModelConfig
    from frontier.profiling.moe.main import _validate_canonical_moe_result_df
    rows, facts = _position_source_rows(BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview"))
    rows["moe_input_id"], rows["moe_source_lane_id"], rows["moe_ep_rank"] = ["empty", "live"], 0, None
    expected = {(name, "3-87", "source_local", 0, None) for name in ("empty", "live")}
    _validate_canonical_moe_result_df(rows, model="cpu_fixture", operator_facts=facts, expected_cells=expected)
    for broken in (rows.iloc[:1], pd.concat([rows, rows.iloc[:1]])):
        with pytest.raises(ValueError, match="physical cells"):
            _validate_canonical_moe_result_df(broken, model="cpu_fixture", operator_facts=facts, expected_cells=expected)

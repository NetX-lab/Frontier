"""CPU acceptance checks for dense and DP1 vLLM collective plans."""

import csv
import json
from pathlib import Path

import pytest

from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig
from frontier.profiling.collectives.vllm_collective_benchmark import plan_from_config
from frontier.profiling.collectives.vllm_forward_collectives import (
    ForwardScenario,
    ModelShape,
    ServingParallelism,
    call_bytes,
    dp1_forward_collectives,
)
from frontier.types import ClusterType
from tests.helpers.provenance_fixtures import stage_existing_test_files


MODEL_CONFIGS = Path(__file__).resolve().parents[2] / "data/config/models"


def _model_config(filename: str) -> dict:
    return json.loads((MODEL_CONFIGS / filename).read_text(encoding="utf-8"))


def _parallel(tp: int, *, expert_parallel: bool, **overrides) -> ServingParallelism:
    engine = {
        "tensor_parallel_size": tp,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "enable_expert_parallel": expert_parallel,
        "dtype": "bfloat16",
        "async_scheduling": True,
    }
    engine.update(overrides)
    return ServingParallelism.from_engine(engine)


GRID = {"eager": [[96, 3]], "cuda_graph_batch_sizes": [16]}


def _expected_calls(config: dict, ffn_call: str) -> dict:
    layers = config["num_hidden_layers"]
    return {
        "embedding_all_reduce": ("all_reduce", 1),
        "attention_all_reduce": ("all_reduce", layers),
        ffn_call: ("all_reduce", layers),
        "logits_all_gather": ("all_gather", 1),
    }


def _check_plan(filename: str, tp: int, expert_parallel: bool, ffn_call: str) -> None:
    config = _model_config(filename)
    parallel = _parallel(tp, expert_parallel=expert_parallel)
    plan = plan_from_config(config, parallel, GRID)
    expected = _expected_calls(config, ffn_call)
    hidden_bytes = config["hidden_size"] * 2
    padded_vocab = -(-config["vocab_size"] // 64) * 64

    assert {scenario.name for scenario, _ in plan} == {"eager_uniform_t96_r3", "graph_decode_b16"}
    for scenario in ("eager_uniform_t96_r3", "graph_decode_b16"):
        calls = {call.name: call for s, call in plan if s.name == scenario}
        assert {name: (call.op, call.calls_per_forward) for name, call in calls.items()} == expected
    for scenario, call in plan:
        assert call.group == "tp"
        tokens = scenario.tokens_per_dp_rank[0]
        if call.name == "logits_all_gather":
            rows = scenario.logit_rows_per_dp_rank[0]
            shard = rows * (padded_vocab // tp) * 2
            assert call.captured is False
            assert call_bytes(call, parallel, 0) == (shard, shard * tp)
        else:
            assert call.captured is scenario.cuda_graph
            assert call_bytes(call, parallel, 0) == (tokens * hidden_bytes,) * 2


@pytest.mark.parametrize("tp", [2, 4])
def test_llama_dp1_plan_lists_tp_collectives(tp):
    _check_plan("llama3.1-8b.json", tp, False, "dense_down_proj_all_reduce")


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_qwen3_dp1_ep_equals_tp_plan_lists_tp_collectives(tp):
    _check_plan("qwen3-a3b-30b-moe.json", tp, True, "routed_expert_all_reduce")


def test_tp1_plan_has_no_collective():
    plan = plan_from_config(
        _model_config("llama3.1-8b.json"), _parallel(1, expert_parallel=False), GRID)
    assert plan == []


def test_qwen3_sparse_layers_follow_vllm_decoder_sparse_step():
    config = _model_config("qwen3-a3b-30b-moe.json")
    assert ModelShape.from_hf_config(config).moe_layer_ids() == list(range(48))
    config = config | {"num_hidden_layers": 8, "decoder_sparse_step": 2, "mlp_only_layers": [3]}
    # qwen3_moe.py: sparse when not in mlp_only_layers and (layer + 1) % step == 0.
    assert ModelShape.from_hf_config(config).moe_layer_ids() == [1, 5, 7]


def test_dense_model_has_no_moe_layers():
    shape = ModelShape.from_hf_config(_model_config("llama3.1-8b.json"))
    assert shape.moe_layer_ids() == []
    assert shape.num_experts_per_tok == 0


@pytest.mark.parametrize("overrides", [{"data_parallel_size": 2}, {"pipeline_parallel_size": 2}])
def test_dp1_planner_rejects_other_layouts(overrides):
    parallel = _parallel(2, expert_parallel=False, **overrides)
    with pytest.raises(ValueError, match="data_parallel_size=1 and pipeline_parallel_size=1"):
        dp1_forward_collectives(
            ModelShape.from_hf_config(_model_config("llama3.1-8b.json")), parallel,
            ForwardScenario("eager", (8,), (1,), False))


def _summary_row(tp: int, cuda_graph: bool) -> dict:
    payload = 4096 * (2 if not cuda_graph else 4)
    return {
        "scenario": f"{'graph' if cuda_graph else 'eager'}_tp{tp}",
        "call": "attention_all_reduce",
        "op": "all_reduce",
        "group": "tp",
        "group_size": tp,
        "tokens_per_dp_rank": "/".join(["2" if not cuda_graph else "4"] * tp),
        "cuda_graph": cuda_graph,
        "max_input_bytes": payload,
        "max_output_bytes": payload,
        "last_entry_median_us": 10 + tp + int(cuda_graph),
    }


def test_synthetic_dp1_rows_load_into_measured_backend_with_graph_keys(tmp_path):
    path = tmp_path / "summary.csv"
    rows = [
        _summary_row(tp, cuda_graph)
        for tp in (2, 4, 8)
        for cuda_graph in (False, True)
    ]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    stage_existing_test_files(
        [path],
        producer_family="collectives",
        vllm_version_label="v0.28.0",
        device_sku="h800_dgx",
        platform="cuda",
        executed_provider="nccl",
        measurement_family="CUDA_EVENT",
    )
    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(path)),
        ClusterType.PREFILL,
        "h800",
        "h800_dgx",
        8,
    )

    expected_keys = {
        ("all_reduce", "tp", tp, cuda_graph)
        for tp in (2, 4, 8)
        for cuda_graph in (False, True)
    }
    assert {curve["key"] for curve in backend.describe_curves()} == expected_keys
    for tp in (2, 4, 8):
        for cuda_graph in (False, True):
            payload = 4096 * (2 if not cuda_graph else 4)
            expected_ms = (10 + tp + int(cuda_graph)) / 1000
            assert backend.predict_allreduce(
                payload, tp, comm_domain="ATTN_TP", cuda_graph=cuda_graph
            ) == pytest.approx(expected_ms)

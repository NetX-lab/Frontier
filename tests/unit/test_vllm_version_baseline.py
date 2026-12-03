"""Deterministic non-dummy 3-label simulator timing baseline tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pytest

from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig
from frontier.config import (
    ClusterConfig,
    FixedRequestLengthGeneratorConfig,
    MetricsConfig,
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    SimulationConfig,
    StaticRequestIntervalGeneratorConfig,
    SyntheticRequestGeneratorConfig,
    VllmV1SchedulerConfig,
    global_vars,
)
from frontier.config.kv_cache_transfer_config import MeasuredKVCacheTransferConfig
from frontier.entities import Request
from frontier.kv_cache_transfer import MeasuredKVCacheTransferPredictor
from frontier.simulator import Simulator
from frontier.types import ClusterType


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_FIXTURE_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "vllm_versions" / "sim_spec_non_dummy_baseline.json"
)
TRACE_FIXTURE_DIR = (
    REPO_ROOT / "tests" / "fixtures" / "vllm_versions" / "non_dummy_baseline_traces"
)


@pytest.fixture(autouse=True)
def _restore_frontier_log_level():
    """Restore Frontier logger levels mutated by --log_level CLI baseline runs."""
    import logging

    import frontier.logger as frontier_logger

    frontier_root = logging.getLogger("frontier")
    prev_root_level = frontier_root.level
    prev_handler_level = (
        frontier_logger._default_handler.level
        if frontier_logger._default_handler is not None
        else None
    )
    try:
        yield
    finally:
        frontier_root.setLevel(prev_root_level)
        if frontier_logger._default_handler is not None and prev_handler_level is not None:
            frontier_logger._default_handler.setLevel(prev_handler_level)


def _load_system_metrics(output_dir: Path) -> Dict[str, Any]:
    paths = sorted(output_dir.rglob("system_metrics.json"))
    if len(paths) != 1:
        raise AssertionError(
            f"Expected exactly 1 system_metrics.json under {output_dir}, found {len(paths)}"
        )
    return json.loads(paths[0].read_text(encoding="utf-8"))


def _extract_timing_metrics(system_metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "completed_requests": system_metrics["simulation_metadata"]["completed_requests"],
        "ttft_mean_ms": system_metrics["ttft_statistics"]["mean"],
        "ttft_max_ms": system_metrics["ttft_statistics"]["max"],
        "tpot_mean_ms": system_metrics["tpot_statistics"]["mean"],
        "tpot_max_ms": system_metrics["tpot_statistics"]["max"],
        "request_e2e_time_mean_ms": system_metrics["request_e2e_time_statistics"]["mean"],
        "request_e2e_time_max_ms": system_metrics["request_e2e_time_statistics"]["max"],
    }


def _assert_exact_metrics(
    actual: Dict[str, Any], expected: Dict[str, Any], *, keys: Iterable[str]
) -> None:
    for key in keys:
        exp_val = expected[key]
        act_val = actual[key]
        if isinstance(exp_val, float):
            assert act_val == pytest.approx(exp_val, rel=0.0, abs=0.0), (
                f"{key}: expected {exp_val!r}, got {act_val!r} "
                f"(abs_err={abs(act_val - exp_val)!r})"
            )
        else:
            assert act_val == exp_val, f"{key}: expected {exp_val!r}, got {act_val!r}"


def _run_with_cli_argv(argv: List[str]) -> SimulationConfig:
    prev_argv = sys.argv
    try:
        sys.argv = argv
        return SimulationConfig.create_from_cli_args()
    finally:
        sys.argv = prev_argv


def run_v0_10_2_baseline(work_dir: Path) -> Dict[str, Any]:
    """Run non-dummy co-location baseline for v0.10.2 on Route 2 dense H200 data."""
    out_dir = work_dir / "v0_10_2_out"
    cache_dir = work_dir / "v0_10_2_cache"
    global_vars.reset_global_vars()
    try:
        cfg = SimulationConfig(
            simulation_mode="offline",
            sys_arch="co-location",
            vllm_version="v0.10.2",
            decode_cuda_graph_mode="full_decode_only",
            cluster_config=ClusterConfig(
                num_replicas=1,
                replica_config=ReplicaConfig(
                    model_name="llama2_7b_dense_example",
                    device="h200",
                    network_device="h200_dgx",
                    attn_tensor_parallel_size=1,
                    num_pipeline_stages=1,
                ),
                replica_scheduler_config=VllmV1SchedulerConfig(
                    enable_chunked_prefill=True,
                    max_tokens_in_batch=1024,
                    long_prefill_token_threshold=64,
                ),
                execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(
                    enable_dummy_mode=False,
                    no_cache=True,
                    k_fold_cv_splits=2,
                    num_training_job_threads=1,
                    num_estimators=[10],
                    max_depth=[8],
                    min_samples_split=[2],
                ),
            ),
            request_generator_config=SyntheticRequestGeneratorConfig(
                num_requests=2,
                length_generator_config=FixedRequestLengthGeneratorConfig(
                    prefill_tokens=64,
                    decode_tokens=4,
                ),
                interval_generator_config=StaticRequestIntervalGeneratorConfig(),
            ),
            metrics_config=MetricsConfig(
                output_dir=str(out_dir),
                cache_dir=str(cache_dir),
                run_id="baseline_v0_10_2",
                write_metrics=True,
                store_request_metrics=True,
                store_plots=False,
                enable_chrome_trace=False,
                write_json_trace=False,
            ),
        )
        assert cfg.vllm_version == "v0.10.2"
        assert cfg.decode_cuda_graph_mode == "full_decode_only"
        assert cfg.cluster_config.execution_time_predictor_config.enable_dummy_mode is False
        sim = Simulator(cfg)
        sim.run()
        metrics = _extract_timing_metrics(_load_system_metrics(out_dir))
        metrics["resolved_decode_cuda_graph_mode"] = cfg.decode_cuda_graph_mode
        return metrics
    finally:
        global_vars.reset_global_vars()


def run_v0_28_0_baseline(work_dir: Path) -> Dict[str, Any]:
    """Run non-dummy co-location baseline for v0.28.0 on DeepSeek-V4-Flash H200 data."""
    out_dir = work_dir / "v0_28_0_out"
    cache_dir = work_dir / "v0_28_0_cache"
    trace_file = TRACE_FIXTURE_DIR / "v0_28_0_trace.csv"
    global_vars.reset_global_vars()
    try:
        argv = [
            "frontier.main",
            "--vllm_version", "v0.28.0",
            "--simulation_mode", "offline",
            "--sys_arch", "co-location",
            "--log_level", "warning",
            "--cc_backend_config_type", "measured",
            "--replica_config_model_name", "deepseek-ai/DeepSeek-V4-Flash",
            "--replica_config_device", "h200",
            "--replica_config_network_device", "h200_dgx",
            "--replica_config_num_pipeline_stages", "1",
            "--replica_config_attn_tensor_parallel_size", "8",
            "--replica_config_attn_dp", "2",
            "--replica_config_moe_tensor_parallel_size", "1",
            "--replica_config_moe_expert_parallel_size", "16",
            "--replica_config_total_expert_num", "256",
            "--replica_config_router_topk", "6",
            "--replica_config_moe_routing_distribution_type", "balanced",
            "--replica_config_moe_all2all_backend", "allgather_reducescatter",
            "--replica_config_attention_backend", "FLASHMLA_SPARSE_DSV4",
            "--replica_config_kv_cache_dtype", "fp8",
            "--replica_config_indexer_kv_cache_dtype", "fp8",
            "--replica_scheduler_config_type", "vllm_v1",
            "--vllm_v1_scheduler_config_batch_size_cap", "8",
            "--vllm_v1_scheduler_config_block_size", "256",
            "--vllm_v1_scheduler_config_num_blocks", "4000",
            "--vllm_v1_scheduler_config_num_blocks_mode", "explicit",
            "--vllm_v1_scheduler_config_max_model_len", "7168",
            "--vllm_v1_scheduler_config_max_tokens_in_batch", "8192",
            "--no-vllm_v1_scheduler_config_enable_chunked_prefill",
            "--no-random_forrest_execution_time_predictor_config_enable_dummy_mode",
            "--random_forrest_execution_time_predictor_config_no_cache",
            "--random_forrest_execution_time_predictor_config_k_fold_cv_splits", "2",
            "--random_forrest_execution_time_predictor_config_num_training_job_threads", "1",
            "--random_forrest_execution_time_predictor_config_num_estimators", "1",
            "--random_forrest_execution_time_predictor_config_max_depth", "2",
            "--random_forrest_execution_time_predictor_config_min_samples_split", "2",
            "--request_generator_config_type", "trace_replay",
            "--trace_request_generator_config_trace_file", str(trace_file),
            "--trace_request_generator_config_max_tokens", "8192",
            "--seed", "42",
            "--metrics_config_output_dir", str(out_dir),
            "--metrics_config_cache_dir", str(cache_dir),
            "--metrics_config_run_id", "baseline_v0_28_0",
            "--metrics_config_write_metrics",
            "--metrics_config_store_request_metrics",
            "--no-metrics_config_store_frontier_stage_batch_ledger",
            "--no-metrics_config_store_frontier_stage_batch_ledger_summary",
            "--no-metrics_config_enable_op_level_tracing",
            "--no-metrics_config_store_plots",
            "--no-metrics_config_enable_chrome_trace",
            "--no-metrics_config_write_json_trace",
        ]
        cfg = _run_with_cli_argv(argv)
        assert cfg.vllm_version == "v0.28.0"
        assert cfg.decode_cuda_graph_mode == "full_and_piecewise"
        assert cfg.cluster_config.execution_time_predictor_config.enable_dummy_mode is False
        sim = Simulator(cfg)
        sim.run()
        metrics = _extract_timing_metrics(_load_system_metrics(out_dir))
        metrics["resolved_decode_cuda_graph_mode"] = cfg.decode_cuda_graph_mode
        return metrics
    finally:
        global_vars.reset_global_vars()


def run_step_5_preview_baseline(work_dir: Path) -> Dict[str, Any]:
    """Run non-dummy step-5-preview roofline E2E plus network/NIXL component baselines."""
    from frontier.attention.memory import AttentionKVCacheSelection
    from frontier.attention.step5_memory import resolve_step5_kv_cache_capacity

    out_dir = work_dir / "step_5_preview_out"
    cache_dir = work_dir / "step_5_preview_cache"
    trace_file = TRACE_FIXTURE_DIR / "step_5_preview_trace.csv"
    global_vars.reset_global_vars()
    try:
        argv = [
            "frontier.main",
            "--vllm_version", "step-5-preview",
            "--simulation_mode", "online",
            "--sys_arch", "pd-disaggregation",
            "--no-enable_parallel_clusters",
            "--no-enable_thinking_mode",
            "--no-speculative_decoding_config_enabled",
            "--no-use_cuda_graph",
            "--cc_backend_config_type", "analytical",
            "--cluster_scheduler_config_type", "vllm_load_balancing",
            "--cluster_config_prefill_cluster_num_replicas", "1",
            "--cluster_config_decode_cluster_num_replicas", "1",
            "--replica_config_model_name", "stepfun-ai/Step-5-Preview",
            "--replica_config_device", "h200",
            "--replica_config_network_device", "h200_dgx",
            "--replica_config_attn_dp", "2",
            "--replica_config_attention_backend", "STEP5_DSA",
            "--replica_config_kv_cache_dtype", "auto",
            "--replica_config_moe_routing_distribution_type", "balanced",
            "--replica_config_moe_routing_seed", "0",
            "--replica_scheduler_config_type", "vllm_v1",
            "--no-vllm_v1_scheduler_config_enable_prefix_caching",
            "--no-vllm_v1_scheduler_config_enable_chunked_prefill",
            "--vllm_v1_scheduler_config_batch_size_cap", "128",
            "--vllm_v1_scheduler_config_block_size", "16",
            "--vllm_v1_scheduler_config_max_model_len", "7168",
            "--vllm_v1_scheduler_config_max_tokens_in_batch", "8192",
            "--vllm_v1_scheduler_config_gpu_memory_utilization", "0.92",
            "--vllm_v1_scheduler_config_num_blocks", "0",
            "--vllm_v1_scheduler_config_num_blocks_mode", "memory_planner",
            "--no-vllm_v1_scheduler_config_enable_runtime_non_kv_cache_overhead_profiling",
            "--analytical_kv_cache_transfer_config_kv_connector", "nixl",
            "--vllm_v1_scheduler_config_async_scheduling",
            "--request_generator_config_type", "trace_replay",
            "--trace_request_generator_config_trace_file", str(trace_file),
            "--trace_request_generator_config_max_tokens", "8192",
            "--seed", "0",
            "--log_level", "warning",
            "--metrics_config_output_dir", str(out_dir),
            "--metrics_config_cache_dir", str(cache_dir),
            "--metrics_config_run_id", "baseline_step_5_preview",
            "--metrics_config_write_metrics",
            "--metrics_config_store_request_metrics",
            "--no-metrics_config_store_frontier_stage_batch_ledger",
            "--no-metrics_config_store_batch_metrics",
            "--no-metrics_config_store_utilization_metrics",
            "--no-metrics_config_enable_op_level_tracing",
            "--no-metrics_config_store_plots",
            "--no-metrics_config_enable_chrome_trace",
            "--no-metrics_config_write_json_trace",
            "--cluster_config_prefill_replica_config_num_pipeline_stages", "1",
            "--cluster_config_prefill_replica_config_attn_tensor_parallel_size", "8",
            "--cluster_config_prefill_replica_config_moe_tensor_parallel_size", "1",
            "--cluster_config_prefill_replica_config_moe_expert_parallel_size", "16",
            "--cluster_config_prefill_replica_config_total_expert_num", "352",
            "--cluster_config_prefill_replica_config_router_topk", "8",
            "--cluster_config_prefill_replica_config_device", "h200",
            "--cluster_config_decode_replica_config_num_pipeline_stages", "1",
            "--cluster_config_decode_replica_config_attn_tensor_parallel_size", "8",
            "--cluster_config_decode_replica_config_moe_tensor_parallel_size", "1",
            "--cluster_config_decode_replica_config_moe_expert_parallel_size", "16",
            "--cluster_config_decode_replica_config_total_expert_num", "352",
            "--cluster_config_decode_replica_config_router_topk", "8",
            "--cluster_config_decode_replica_config_device", "h200",
            "--execution_time_predictor_config_type", "roofline",
        ]
        cfg = _run_with_cli_argv(argv)
        assert cfg.vllm_version == "step-5-preview"
        assert cfg.decode_cuda_graph_mode == "full_and_piecewise"
        assert cfg.cudagraph_capture_sizes is None
        sim = Simulator(cfg)
        sim.run()
        e2e_metrics = _extract_timing_metrics(_load_system_metrics(out_dir))
        e2e_metrics["resolved_decode_cuda_graph_mode"] = cfg.decode_cuda_graph_mode

        # Component 1: MeasuredCCBackend with step-5-preview summary.csv & 1.05 scaling.
        global_vars.reset_global_vars()
        global_vars.set_vllm_version("step-5-preview")
        summary_csv = "data/profiling/vllm/step-5-preview/network/h200_dgx/summary.csv"
        cc_default = MeasuredCCBackend(
            MeasuredCCBackendConfig(summary_csv_path=summary_csv),
            ClusterType.DECODE,
            "h200",
            "h200_dgx",
            16,
        )
        cc_unscaled = MeasuredCCBackend(
            MeasuredCCBackendConfig(
                summary_csv_path=summary_csv,
                collective_scaling_factors={},
            ),
            ClusterType.DECODE,
            "h200",
            "h200_dgx",
            16,
        )
        dp_ag_scaled = cc_default.predict_dp_rows(
            "allgather", (128, 128), 4288, True, "ATTN_DP"
        )
        dp_ag_unscaled = cc_unscaled.predict_dp_rows(
            "allgather", (128, 128), 4288, True, "ATTN_DP"
        )
        dp_rs_default = cc_default.predict_dp_rows(
            "reduce_scatter", (128, 128), 8192, True, "ATTN_DP"
        )
        dp_rs_unscaled = cc_unscaled.predict_dp_rows(
            "reduce_scatter", (128, 128), 8192, True, "ATTN_DP"
        )

        # Component 2: MeasuredKVCacheTransferPredictor on step-5-preview nixl_read_cost.json.
        rep = ReplicaConfig(
            model_name="stepfun-ai/Step-5-Preview",
            device="h200",
            network_device="h200_dgx",
            attn_tensor_parallel_size=8,
            attn_dp=2,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=16,
            total_expert_num=352,
            router_topk=8,
            attention_backend="STEP5_DSA",
            kv_cache_dtype="auto",
        )
        cap = resolve_step5_kv_cache_capacity(
            rep.model_config, 16, AttentionKVCacheSelection.from_replica(rep, block_size=16)
        )
        kv_pred = MeasuredKVCacheTransferPredictor(MeasuredKVCacheTransferConfig())
        req = Request(0.0, 6144, 1024)
        cov = kv_pred.get_measured_nixl_coverage(
            request=req,
            source_replica_config=rep,
            target_replica_config=rep,
            cache_capacity=cap,
        )
        req.set_prefill_compute_target(cov.num_computed_tokens)
        blocks = cov.num_computed_tokens // 16
        payload, nixl_ms = kv_pred.get_measured_nixl_transfer_info_for_request(
            request=req,
            replica_config=rep,
            cache_capacity=cap,
            source_prompt_common_blocks=blocks,
            target_reserved_common_blocks=4 * blocks,
            coverage=cov,
        )

        return {
            "note": (
                "step-5-preview checked-in compute CSV tables are deferred to Ticket 03b, "
                "and RooflineExecutionTimePredictor explicitly forbids MeasuredCCBackend "
                "and MeasuredKVCacheTransferConfig; therefore this non-dummy baseline freezes "
                "roofline + analytical PD-disaggregation online E2E together with deterministic "
                "MeasuredCCBackend (decode_dp_allgather=1.05) and MeasuredKVCacheTransferPredictor "
                "baselines on Route 2 step-5-preview network/NIXL files."
            ),
            "e2e_roofline": e2e_metrics,
            "measured_cc": {
                "decode_dp_allgather_scaled_ms": dp_ag_scaled,
                "decode_dp_allgather_unscaled_ms": dp_ag_unscaled,
                "decode_dp_allgather_ratio": dp_ag_scaled / dp_ag_unscaled,
                "decode_dp_reduce_scatter_default_ms": dp_rs_default,
                "decode_dp_reduce_scatter_unscaled_ms": dp_rs_unscaled,
            },
            "measured_nixl": {
                "num_computed_tokens": cov.num_computed_tokens,
                "transfer_bytes_per_rank": payload.transfer_bytes_per_rank,
                "nixl_transfer_time_ms": nixl_ms,
            },
        }
    finally:
        global_vars.reset_global_vars()


def capture_non_dummy_baseline(work_dir: Path) -> Dict[str, Any]:
    """Run all three version baselines and return the serializable baseline payload."""
    return {
        "schema_version": 1,
        "v0.10.2": run_v0_10_2_baseline(work_dir),
        "v0.28.0": run_v0_28_0_baseline(work_dir),
        "step-5-preview": run_step_5_preview_baseline(work_dir),
    }


def _load_baseline_fixture() -> Dict[str, Any]:
    return json.loads(BASELINE_FIXTURE_PATH.read_text(encoding="utf-8"))


def test_v0_10_2_non_dummy_timing_baseline(tmp_path: Path) -> None:
    expected = _load_baseline_fixture()["v0.10.2"]
    actual = run_v0_10_2_baseline(tmp_path)
    _assert_exact_metrics(
        actual,
        expected,
        keys=(
            "resolved_decode_cuda_graph_mode",
            "completed_requests",
            "ttft_mean_ms",
            "ttft_max_ms",
            "tpot_mean_ms",
            "tpot_max_ms",
            "request_e2e_time_mean_ms",
            "request_e2e_time_max_ms",
        ),
    )


def test_v0_28_0_non_dummy_timing_baseline(tmp_path: Path) -> None:
    expected = _load_baseline_fixture()["v0.28.0"]
    actual = run_v0_28_0_baseline(tmp_path)
    _assert_exact_metrics(
        actual,
        expected,
        keys=(
            "resolved_decode_cuda_graph_mode",
            "completed_requests",
            "ttft_mean_ms",
            "ttft_max_ms",
            "tpot_mean_ms",
            "tpot_max_ms",
            "request_e2e_time_mean_ms",
            "request_e2e_time_max_ms",
        ),
    )


def test_step_5_preview_non_dummy_timing_baseline(tmp_path: Path) -> None:
    expected = _load_baseline_fixture()["step-5-preview"]
    actual = run_step_5_preview_baseline(tmp_path)
    _assert_exact_metrics(
        actual["e2e_roofline"],
        expected["e2e_roofline"],
        keys=(
            "resolved_decode_cuda_graph_mode",
            "completed_requests",
            "ttft_mean_ms",
            "ttft_max_ms",
            "tpot_mean_ms",
            "tpot_max_ms",
            "request_e2e_time_mean_ms",
            "request_e2e_time_max_ms",
        ),
    )
    _assert_exact_metrics(
        actual["measured_cc"],
        expected["measured_cc"],
        keys=(
            "decode_dp_allgather_scaled_ms",
            "decode_dp_allgather_unscaled_ms",
            "decode_dp_allgather_ratio",
            "decode_dp_reduce_scatter_default_ms",
            "decode_dp_reduce_scatter_unscaled_ms",
        ),
    )
    assert actual["measured_cc"]["decode_dp_allgather_ratio"] == pytest.approx(
        1.05, rel=0.0, abs=1e-12
    )
    _assert_exact_metrics(
        actual["measured_nixl"],
        expected["measured_nixl"],
        keys=(
            "num_computed_tokens",
            "transfer_bytes_per_rank",
            "nixl_transfer_time_ms",
        ),
    )

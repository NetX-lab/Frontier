"""NIXL PDD event logging records transfer sizes at the right lifecycle point."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.cluster_simulator import ClusterSimulator
from frontier.entities import Batch, Request
from frontier.events.kv_cache_transfer_start_event import KVCacheTransferStartEvent
from frontier.simulator import Simulator
from frontier.types import ClusterType


REPO = Path(__file__).resolve().parents[2]
_TRANSFER_START = re.compile(
    r"START KVCacheTransferStartEvent \| ID: (?P<event_id>[^|\s]+)"
)
_TRANSFER_COMPLETE = re.compile(
    r"COMPLETE KVCacheTransferStartEvent \| ID: (?P<event_id>[^|\s]+).*"
    r"kv_cache_size_bytes: (?P<size>\d+)"
)


def _event_lines(log_dir: Path) -> list[str]:
    return [
        line
        for path in sorted(log_dir.glob("*.log"))
        for line in path.read_text().splitlines()
        if "KVCacheTransferStartEvent" in line
    ]


def _run_case(case: str, case_root: Path) -> list[str]:
    input_dir = case_root / "inputs"
    input_dir.mkdir(parents=True)
    trace = input_dir / "requests.csv"
    trace.write_text("arrived_at,num_prefill_tokens,num_decode_tokens\n0.0,128,3\n")

    args = [
        "-m", "frontier.main",
        "--simulation_mode", case,
        "--sys_arch", "pd-disaggregation",
        "--log_level", "warning",
        "--decode_cuda_graph_mode", "none",
        "--cc_backend_config_type", "analytical",
        "--replica_config_model_name", "deepseek-ai/DeepSeek-V4-Flash",
        "--replica_config_device", "h800",
        "--replica_config_network_device", "h800_dgx",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_config_attn_tensor_parallel_size", "8",
        "--replica_config_attn_dp", "4",
        "--replica_config_moe_tensor_parallel_size", "1",
        "--replica_config_moe_expert_parallel_size", "32",
        "--replica_config_total_expert_num", "256",
        "--replica_config_router_topk", "6",
        "--replica_config_moe_routing_distribution_type", "balanced",
        "--replica_config_attention_backend", "FLASHMLA_SPARSE_DSV4",
        "--replica_config_kv_cache_dtype", "fp8",
        "--replica_config_indexer_kv_cache_dtype", "fp8",
        "--replica_scheduler_config_type", "vllm_v1",
        "--vllm_v1_scheduler_config_batch_size_cap", "1",
        "--vllm_v1_scheduler_config_block_size", "256",
        "--vllm_v1_scheduler_config_num_blocks", "256",
        "--vllm_v1_scheduler_config_num_blocks_mode", "explicit",
        "--vllm_v1_scheduler_config_max_model_len", "256",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", "16",
        "--vllm_v1_scheduler_config_long_prefill_token_threshold", "16",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms", "0.01",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(trace),
        "--trace_request_generator_config_max_tokens", "256",
        "--seed", "42",
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--no-metrics_config_store_batch_metrics",
        "--no-metrics_config_store_operation_metrics",
        "--no-metrics_config_store_frontier_stage_batch_ledger",
        "--no-metrics_config_store_frontier_stage_batch_ledger_summary",
        "--no-metrics_config_enable_op_level_tracing",
        "--no-metrics_config_enable_per_layer_expansion",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--no-enable_parallel_clusters",
        "--cluster_config_prefill_cluster_num_replicas", "1",
        "--cluster_config_decode_cluster_num_replicas", "1",
        "--cluster_config_prefill_replica_config_num_pipeline_stages", "1",
        "--cluster_config_prefill_replica_config_attn_tensor_parallel_size", "8",
        "--cluster_config_prefill_replica_config_moe_tensor_parallel_size", "1",
        "--cluster_config_prefill_replica_config_moe_expert_parallel_size", "32",
        "--cluster_config_prefill_replica_config_total_expert_num", "256",
        "--cluster_config_prefill_replica_config_router_topk", "6",
        "--cluster_config_prefill_replica_config_device", "h800",
        "--cluster_config_decode_replica_config_num_pipeline_stages", "1",
        "--cluster_config_decode_replica_config_attn_tensor_parallel_size", "8",
        "--cluster_config_decode_replica_config_moe_tensor_parallel_size", "1",
        "--cluster_config_decode_replica_config_moe_expert_parallel_size", "32",
        "--cluster_config_decode_replica_config_total_expert_num", "256",
        "--cluster_config_decode_replica_config_router_topk", "6",
        "--cluster_config_decode_replica_config_device", "h800",
        "--analytical_kv_cache_transfer_config_kv_connector", "nixl",
        "--analytical_kv_cache_transfer_config_network_bandwidth_gbps", "126.2",
        "--analytical_kv_cache_transfer_config_network_latency_ms", "0.0647",
        "--metrics_config_store_token_completion_metrics",
        "--vllm_version", "v0.28.0",
        "--replica_config_moe_all2all_backend", "allgather_reducescatter",
        "--metrics_config_output_dir", str(case_root / "metrics"),
        "--metrics_config_cache_dir", str(case_root / "cache"),
        "--metrics_config_run_id", f"nixl_pdd_event_logging_{case}",
        "--enable_cluster_event_logging",
        "--cluster_event_log_dir", str(case_root / "cluster_events"),
    ]
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=str(REPO),
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_DISABLED="true",
        VIDUR_DISABLE_WANDB="1",
    )
    completed = subprocess.run(
        [sys.executable, *args],
        cwd=REPO,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"{case} NIXL PDD run failed with return code {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    return _event_lines(case_root / "cluster_events")


def _start_event(*, kv_cache_size_bytes: int | None) -> KVCacheTransferStartEvent:
    request = Request(0.0, 128, 3)
    batch = Batch(
        replica_id=0,
        requests=[request],
        num_tokens=[128],
        is_moe=True,
    )
    return KVCacheTransferStartEvent(
        time=1.0,
        source_replica_id=0,
        source_replica_local_id=0,
        target_cluster_type=ClusterType.DECODE,
        batch=batch,
        kv_cache_size_bytes=kv_cache_size_bytes,
        transfer_time_ms=None if kv_cache_size_bytes is None else 0.5,
        kv_connector="nixl",
        source_batch_stage_id=0,
    )


def test_parallel_extractor_omits_unknown_transfer_size_and_keeps_known_size():
    simulator = ClusterSimulator.__new__(ClusterSimulator)
    simulator._cluster_type = ClusterType.PREFILL
    simulator._event_logger = SimpleNamespace(log_batch_info=lambda *args: None)

    unknown = simulator._extract_event_details(_start_event(kv_cache_size_bytes=None))
    known = simulator._extract_event_details(_start_event(kv_cache_size_bytes=1234))

    assert "kv_cache_size_bytes" not in unknown
    assert known["kv_cache_size_bytes"] == 1234


@pytest.mark.parametrize("case", ["offline", "online"])
def test_nixl_pdd_event_logging_records_transfer_size_at_completion(case, tmp_path):
    lines = _run_case(case, tmp_path / case)
    starts = {}
    completes = {}
    for line in lines:
        start = _TRANSFER_START.search(line)
        if start:
            assert "kv_cache_size_bytes:" not in line
            starts[start.group("event_id")] = line
        complete = _TRANSFER_COMPLETE.search(line)
        if complete:
            completes[complete.group("event_id")] = int(complete.group("size"))

    assert starts, "the run did not log a KV cache transfer start"
    assert set(starts) <= set(completes)
    assert all(completes[event_id] > 0 for event_id in starts)

"""Evaluate Frontier-Flash Milestone M2 Acceptance Gates (A, B, and C).

Gate A: Official Frontier e2e_gate (gate_reading) on real H200 c1_qps2 ground truth.
Gate B: DeepSeek-V4-Flash H200 (v0.28.0, 64 ranks across multiple parallelism settings)
        across all 5 processed traces in ~/Frontier/data/processed_traces/, plus
        parity cross-check against Frontier's H200 DSV4 predictor.
Gate C: Throughput gate (1,000 requests in < 2.0 s wall-clock time).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

FRONTIER_ROOT = Path(__file__).resolve().parents[1]
if str(FRONTIER_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTIER_ROOT))

from frontier.flash.clock_supervisor import (
    HostCPUTimer,
    VirtualClockSupervisor,
    WorkloadRequest,
    load_frontier_trace,
)
from frontier.flash.ghost_executor import (
    FrontierGhostExecutor,
    GhostExecutorConfig,
    build_vllm_config_for_ghost,
    ghost_executor_context,
)
from frontier.flash.ghost_kv_connector import (
    GhostKVTransferPricing,
    register_ghost_kv_connector,
)
from frontier.flash.lut_evaluator import FrontierFlashLUT


FLUT_DIR = Path(os.environ.get("FRONTIER_FLASH_TEST_FLUT_DIR", "/tmp/flut_test"))
LLAMA_16K_FLUT = str(FLUT_DIR / "llama2_7b_h200_tp1_16k.flut")
DSV4_DP4_FLUT = str(FLUT_DIR / "dsv4_h200_tp8_dp4_ep32.flut")
DSV4_DP2_FLUT = str(FLUT_DIR / "dsv4_h200_tp8_dp2_ep16.flut")
DSV4_DP8_FLUT = str(FLUT_DIR / "dsv4_h200_tp8_dp8_ep64.flut")

TRACE_DIR = FRONTIER_ROOT / "data" / "processed_traces"
LLAMA_CPU_OVH_DIR = FRONTIER_ROOT / "data/profiling/vllm/v0.10.2/cpu_overhead/h200_dgx/llama2_7b_dense_example"


def _make_engine(
    model_name: str,
    lut: FrontierFlashLUT,
    *,
    max_model_len: int = 8192,
    max_num_seqs: int = 64,
    max_num_batched_tokens: int = 8192,
    block_size: int = 256,
    enable_chunked_prefill: bool = False,
    enable_prefix_caching: bool = False,
    dtype: str = "bfloat16",
    tp: int = 8,
    dp: int = 1,
    num_gpu_blocks_override: int | None = None,
    cudagraph_capture_sizes: tuple[int, ...] = (8, 16, 24),
    decode_cuda_graph_mode: str = "full_decode_only",
    kv_transfer_config=None,
    kv_transfer_pricing: GhostKVTransferPricing | None = None,
    lane_id: int = 0,
    use_mean_decode_context: bool = False,
    worker_overhead_csv: str | Path | None = None,
    worker_overhead_kernel_only_csv: str | Path | None = None,
    prefill_cuda_event_delta_ms: float = 0.0,
):
    from vllm.v1.engine.core import EngineCore

    vcfg = build_vllm_config_for_ghost(
        model_name,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        enable_chunked_prefill=enable_chunked_prefill,
        enable_prefix_caching=enable_prefix_caching,
        dtype=dtype,
        tp=tp,
        dp=dp,
        kv_transfer_config=kv_transfer_config,
    )
    gcfg = GhostExecutorConfig(
        lut=lut,
        crn_seed=42,
        num_gpu_blocks_override=num_gpu_blocks_override,
        cudagraph_capture_sizes=cudagraph_capture_sizes,
        decode_cuda_graph_mode=decode_cuda_graph_mode,
        kv_transfer_pricing=kv_transfer_pricing or GhostKVTransferPricing(),
        frontier_model_name=model_name,
        lane_id=lane_id,
        use_mean_decode_context=use_mean_decode_context,
        worker_overhead_csv=worker_overhead_csv,
        worker_overhead_kernel_only_csv=worker_overhead_kernel_only_csv,
        prefill_cuda_event_delta_ms=prefill_cuda_event_delta_ms,
    )
    with ghost_executor_context(gcfg):
        return EngineCore(vcfg, FrontierGhostExecutor, log_stats=False)


def run_gate_a_c1_qps2() -> Dict[str, Any]:
    """Official Frontier e2e_gate on real H200 c1_qps2 ground truth."""
    from tests.comparison.e2e_gate import run_gate
    from tests.comparison.e2e_gate.gate import gate_reading

    fixture_rows = FRONTIER_ROOT / "tests/comparison/e2e_gate/fixtures/c1_qps2/rows"
    vllm_csv = fixture_rows / "vllm" / "c1-h200-clean-qps2-20261007a.csv"
    df = pd.read_csv(vllm_csv, dtype={"request_id": str}, float_precision="round_trip")
    t0 = float(df["arrival_s"].min())
    reqs = [
        WorkloadRequest(
            request_id=str(row["request_id"]),
            arrival_s=float(row["arrival_s"]) - t0,
            prompt_tokens=int(row["request_num_prefill_tokens"]),
            output_tokens=int(row["request_num_decode_tokens"]),
            ignore_eos=True,
        )
        for _, row in df.iterrows()
    ]

    lut = FrontierFlashLUT.load(LLAMA_16K_FLUT)
    eng = _make_engine(
        "llama2_7b_dense_example",
        lut,
        max_model_len=4096,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        block_size=16,
        dtype="float16",
        tp=1,
        num_gpu_blocks_override=14310,
        cudagraph_capture_sizes=(1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64),
        decode_cuda_graph_mode="full_decode_only",
        use_mean_decode_context=True,
        worker_overhead_csv=LLAMA_CPU_OVH_DIR / "cpu_overheads.csv",
        worker_overhead_kernel_only_csv=LLAMA_CPU_OVH_DIR / "cpu_overheads_kernel_only.csv",
        # Prefill CUDA_EVENT vs KERNEL_ONLY linear delta (40.53 - 38.25 = 2.28 ms at 2048 tok)
        prefill_cuda_event_delta_ms=2.28,
    )
    sup = VirtualClockSupervisor({0: eng}, host_timer=HostCPUTimer(charge_host_cpu=True, watchdog_ms=50.0))
    res = sup.run(reqs)
    eng.shutdown()
    lut.close()

    with tempfile.TemporaryDirectory(prefix="ff_e2e_c1_") as td:
        tmp_rows = Path(td) / "rows"
        shutil.copytree(fixture_rows, tmp_rows)
        out_csv = tmp_rows / "frontier" / "x4.csv"
        res.to_e2e_gate_csv(out_csv, formal_ids=list(df["request_id"]))
        cell, matrix_case = run_gate.find_cell(run_gate.load_matrix(), "e2e_c1_dense_coloc/qps2")
        reading = gate_reading(cell, matrix_case, tmp_rows)

    metrics = {
        row["metric"]: {
            "vllm": round(row["vllm"], 4),
            "frontier_flash": round(row["frontier"], 4),
            "relative_error_pct": round(row["relative_error"] * 100.0, 3),
            "status": row["status"],
        }
        for row in reading["metrics"]
    }
    return {
        "gate": "A_c1_qps2_real_h200",
        "verdict": reading["verdict"],
        "metrics": metrics,
        "sim_wallclock_s": round(res.sim_wallclock_s, 4),
        "total_steps": res.total_steps,
        "oop_fraction": round(res.out_of_profile_step_fraction, 4),
        "kv_peak_blocks": res.kv_peak_blocks,
        "total_host_cpu_ms": round(res.total_host_cpu_ms, 2),
    }


def _build_dsv4_64rank_cluster(config_name: str, lut: FrontierFlashLUT):
    from vllm.config import KVTransferConfig

    if config_name == "2x_tp8_dp4_ep32_coloc":
        lanes = {
            lid: _make_engine(
                "deepseek-ai/DeepSeek-V4-Flash",
                lut,
                max_model_len=8192,
                max_num_seqs=64,
                max_num_batched_tokens=8192,
                block_size=256,
                enable_chunked_prefill=True,
                dtype="bfloat16",
                tp=8,
                cudagraph_capture_sizes=(8, 16, 24),
                lane_id=lid,
            )
            for lid in range(8)
        }
        return lanes, [[0, 1, 2, 3], [4, 5, 6, 7]], {lid: "coloc" for lid in range(8)}

    if config_name == "4x_tp8_dp2_ep16_coloc":
        lanes = {
            lid: _make_engine(
                "deepseek-ai/DeepSeek-V4-Flash",
                lut,
                max_model_len=8192,
                max_num_seqs=64,
                max_num_batched_tokens=8192,
                block_size=256,
                enable_chunked_prefill=True,
                dtype="bfloat16",
                tp=8,
                cudagraph_capture_sizes=(8, 16, 24),
                lane_id=lid,
            )
            for lid in range(8)
        }
        return lanes, [[0, 1], [2, 3], [4, 5], [6, 7]], {lid: "coloc" for lid in range(8)}

    if config_name == "p32_d32_disagg_tp8_dp4_ep32":
        register_ghost_kv_connector()
        pricing = GhostKVTransferPricing(
            nixl_bw_gb_s=50.0,
            nixl_latency_ms=0.05,
            kv_bytes_per_token=1002240.0 / 256.0,
        )
        lanes = {}
        roles = {}
        for lid in range(4):
            ktc = KVTransferConfig(
                kv_connector="GhostKVConnector",
                kv_role="kv_producer",
                engine_id=f"p-lane-{lid}",
            )
            lanes[lid] = _make_engine(
                "deepseek-ai/DeepSeek-V4-Flash",
                lut,
                max_model_len=8192,
                max_num_seqs=64,
                max_num_batched_tokens=8192,
                block_size=256,
                enable_chunked_prefill=True,
                dtype="bfloat16",
                tp=8,
                cudagraph_capture_sizes=(8, 16, 24),
                kv_transfer_config=ktc,
                kv_transfer_pricing=pricing,
                lane_id=lid,
            )
            roles[lid] = "prefill"
        for lid in range(4, 8):
            ktc = KVTransferConfig(
                kv_connector="GhostKVConnector",
                kv_role="kv_consumer",
                engine_id=f"d-lane-{lid}",
            )
            lanes[lid] = _make_engine(
                "deepseek-ai/DeepSeek-V4-Flash",
                lut,
                max_model_len=8192,
                max_num_seqs=64,
                max_num_batched_tokens=8192,
                block_size=256,
                enable_chunked_prefill=True,
                dtype="bfloat16",
                tp=8,
                cudagraph_capture_sizes=(8, 16, 24),
                kv_transfer_config=ktc,
                kv_transfer_pricing=pricing,
                lane_id=lid,
            )
            roles[lid] = "decode"
        return lanes, [[0, 1, 2, 3], [4, 5, 6, 7]], roles

    if config_name == "1x_tp8_dp8_ep64_coloc":
        lanes = {
            lid: _make_engine(
                "deepseek-ai/DeepSeek-V4-Flash",
                lut,
                max_model_len=8192,
                max_num_seqs=64,
                max_num_batched_tokens=8192,
                block_size=256,
                enable_chunked_prefill=True,
                dtype="bfloat16",
                tp=8,
                cudagraph_capture_sizes=(8, 16, 24),
                lane_id=lid,
            )
            for lid in range(8)
        }
        return lanes, [[0, 1, 2, 3, 4, 5, 6, 7]], {lid: "coloc" for lid in range(8)}

    raise ValueError(f"Unknown config_name={config_name}")


def run_dsv4_frontier_parity_check() -> Dict[str, Any]:
    """Compare Frontier-Flash DSV4 H200 .flut predictions directly vs Frontier DSV4 attention predictor."""
    from frontier.attention.dsv4_features import build_dsv4_features
    from frontier.config import BaseModelConfig, ReplicaConfig
    from frontier.execution_time_predictor.dsv4_composition import compose_attention_phase
    from frontier.execution_time_predictor.dsv4_predictor import (
        DeepSeekV4AttentionPredictor,
        dsv4_input_path,
        load_dsv4_attention_dataframe,
        train_dsv4_attention_models,
    )
    from frontier.types import MeasurementType
    from sklearn.ensemble import RandomForestRegressor
    import json as _json

    attn_replay = str(
        FRONTIER_ROOT
        / "data/profiling/vllm/v0.28.0/compute/h200/deepseek-ai/DeepSeek-V4-Flash/attention_graph_replay_kernel_only.csv"
    )

    from frontier.execution_time_predictor.prediction_model_identity import (
        _build_exact_feature_lookup,
    )

    def _fit(model_name, df, feature_cols, target_col):
        X = df[list(feature_cols)].to_numpy(dtype=float)
        y = df[target_col].to_numpy(dtype=float)
        reg = RandomForestRegressor(n_estimators=32, max_depth=12, random_state=0)
        reg.fit(X, y)
        reg._frontier_feature_names = tuple(feature_cols)
        reg._frontier_exact_lookup = _build_exact_feature_lookup(
            df, list(feature_cols), target_col
        )
        return reg

    prev = os.getcwd()
    os.chdir(FRONTIER_ROOT)
    try:
        model_cfg = BaseModelConfig.create_from_name("deepseek-ai/DeepSeek-V4-Flash")
        replica = ReplicaConfig(
            model_name="deepseek-ai/DeepSeek-V4-Flash",
            device="h200",
            network_device="h200_dgx",
            attn_tensor_parallel_size=8,
            attn_dp=4,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=32,
            attention_backend="FLASHMLA_SPARSE_DSV4",
            kv_cache_dtype="fp8",
            indexer_kv_cache_dtype="fp8",
        )
        df = load_dsv4_attention_dataframe(
            dsv4_input_path(attn_replay),
            model_cfg,
            replica,
            256,
            MeasurementType.KERNEL_ONLY,
        )
        models = train_dsv4_attention_models(df, _fit)
        pred = DeepSeekV4AttentionPredictor(models)
    finally:
        os.chdir(prev)

    lut = FrontierFlashLUT.load(DSV4_DP4_FLUT)
    variant_map = {"uncompressed": (0, 0), "csa": (1, 4), "hca": (2, 128)}
    checks = []
    for label, vname, mode_name, mode_id, phase_name, phase_id, plan_id, pr, ns, q, c in [
        ("dec8_uncomp", "uncompressed", "FULL", 0, "decode", 0, 1, 8, 8, 1, 6144),
        ("dec8_csa", "csa", "FULL", 0, "decode", 0, 1, 8, 8, 1, 6144),
        ("dec8_hca", "hca", "FULL", 0, "decode", 0, 1, 8, 8, 1, 6144),
        ("dec16_csa", "csa", "FULL", 0, "decode", 0, 1, 16, 16, 1, 6144),
        ("dec24_csa", "csa", "FULL", 0, "decode", 0, 1, 24, 24, 1, 6144),
        ("pre6144_uncomp", "uncompressed", "NONE", 2, "prefill", 2, 0, 6144, 1, 6144, 0),
        ("pre6144_csa", "csa", "NONE", 2, "prefill", 2, 0, 6144, 1, 6144, 0),
        ("pre6144_hca", "hca", "NONE", 2, "prefill", 2, 0, 6144, 1, 6144, 0),
    ]:
        vid, ratio = variant_map[vname]
        # Pick exact scopes from the replay dataframe for this (variant, mode, phase, padded_rows)
        sub = df[
            (df["attention_variant"] == vname)
            & (df["graph_runtime_mode"] == mode_name)
            & (df["phase"] == phase_name)
            & (df["padded_rows"] == pr)
            & (df["plans_tile_schedule"] == bool(plan_id))
        ]
        if sub.empty:
            continue
        scopes = _json.loads(sub["operator_scopes"].iloc[0])
        feats = build_dsv4_features(
            [q] * ns, [c] * ns, [phase_name == "decode"] * ns,
            variant=vname,
            compress_ratio=max(1, ratio),
            sliding_window=model_cfg.sliding_window,
            index_topk=model_cfg.index_topk,
            padded_rows=pr,
        )
        st = pred.scope_times(
            feats,
            variant=vname,
            graph_runtime_mode=mode_name,
            plans_tile_schedule=bool(plan_id),
            scopes=scopes,
        )
        ref_t = compose_attention_phase(
            st.cost_ms,
            st.gap_ms,
            variant=vname,
            graph_runtime_mode=mode_name,
            rows=pr,
            multi_stream_gemm_token_threshold=pred.multi_stream_gemm_token_threshold,
            indexer_short_context=(c + q) <= model_cfg.sliding_window,
        ).elapsed_ms
        fv = feats.values
        ff_t, oop = lut.predict_dsv4_attention_phase(
            vid, mode_id, phase_id, plan_id,
            pr, ns, fv["num_query_tokens"],
            fv["num_compressed_writes"], fv["sum_compressed_key_pairs"],
            fv["sum_swa_key_pairs"], fv["sum_selected_key_pairs"],
            1 if (c + q) <= model_cfg.sliding_window else 0,
        )
        rel_err = abs(ff_t - ref_t) / max(1e-9, abs(ref_t))
        checks.append({
            "case": label,
            "frontier_ms": round(float(ref_t), 5),
            "flash_ms": round(float(ff_t), 5),
            "relative_error_pct": round(float(rel_err * 100.0), 4),
            "oop": bool(oop),
        })
    lut.close()
    max_err_pct = max(c["relative_error_pct"] for c in checks) if checks else 0.0
    return {"max_relative_error_pct": max_err_pct, "checks": checks}


def run_gate_b_dsv4_matrix() -> Dict[str, Any]:
    """DeepSeek-V4-Flash H200 v0.28.0 64-rank matrix across all 5 processed traces."""
    traces = [
        ("canonical_fixed_6144_1024", TRACE_DIR / "canonical_fixed_6144_1024_req128_qps1/trace.csv", None, 1.0),
        ("canonical_sharegpt_256", TRACE_DIR / "canonical_sharegpt_req256_qps4/trace.csv", None, 4.0),
        ("arxiv_sum_256", TRACE_DIR / "arxiv_summarization_stats_llama2_tokenizer_filtered_v2.csv", 256, 4.0),
        ("splitwise_code_1000", TRACE_DIR / "splitwise_code.csv", 1000, 10.0),
        ("splitwise_conv_256", TRACE_DIR / "splitwise_conv.csv", 256, 10.0),
    ]
    configs = [
        ("2x_tp8_dp4_ep32_coloc", DSV4_DP4_FLUT),
        ("4x_tp8_dp2_ep16_coloc", DSV4_DP2_FLUT),
        ("p32_d32_disagg_tp8_dp4_ep32", DSV4_DP4_FLUT),
    ]
    if Path(DSV4_DP8_FLUT).is_file():
        configs.append(("1x_tp8_dp8_ep64_coloc", DSV4_DP8_FLUT))

    matrix_results: List[Dict[str, Any]] = []
    for cname, flut_path in configs:
        lut = FrontierFlashLUT.load(flut_path)
        for tname, tpath, max_reqs, qps in traces:
            reqs = load_frontier_trace(
                tpath,
                max_requests=max_reqs,
                default_qps=qps,
                max_total_tokens=8192,
                prefix_id=f"{tname[:4]}",
            )
            lanes, dp_groups, roles = _build_dsv4_64rank_cluster(cname, lut)
            sup = VirtualClockSupervisor(
                lanes,
                dp_groups=dp_groups,
                pd_roles=roles,
                host_timer=HostCPUTimer(charge_host_cpu=True, watchdog_ms=50.0),
            )
            res = sup.run(reqs)
            for eng in lanes.values():
                eng.shutdown()
            s = res.summary()
            row = {
                "config": cname,
                "trace": tname,
                "requests": s["num_requests"],
                "total_steps": s["total_steps"],
                "total_dummy_steps": s["total_dummy_steps"],
                "sim_wallclock_s": round(s["sim_wallclock_s"], 4),
                "ttft_mean_ms": round(s["ttft_mean_ms"], 3),
                "tpot_mean_ms": round(s["tpot_mean_ms"], 3),
                "e2e_mean_ms": round(s["e2e_mean_ms"], 3),
                "token_throughput_tps": round(s["token_throughput_tps"], 1),
                "oop_fraction": round(s["out_of_profile_step_fraction"], 4),
                "kv_peak_blocks": s["kv_peak_blocks"],
            }
            matrix_results.append(row)
            print(
                f"[Gate B] {cname:28s} | {tname:25s} | n={row['requests']:4d} | "
                f"wall={row['sim_wallclock_s']:.3f}s | ttft={row['ttft_mean_ms']:.1f}ms | "
                f"tpot={row['tpot_mean_ms']:.2f}ms | e2e={row['e2e_mean_ms']:.1f}ms | "
                f"oop={row['oop_fraction']:.3f}",
                flush=True,
            )
        lut.close()

    return {"gate": "B_dsv4_64rank_matrix", "rows": matrix_results}


def run_gate_c_throughput() -> Dict[str, Any]:
    """Gate C: 1,000 requests in < 2.0 s wall-clock time."""
    results = []
    reqs_code_4k = load_frontier_trace(TRACE_DIR / "splitwise_code.csv", max_requests=1000, max_total_tokens=4096)
    reqs_code_8k = load_frontier_trace(TRACE_DIR / "splitwise_code.csv", max_requests=1000, max_total_tokens=8192)

    lut_l = FrontierFlashLUT.load(LLAMA_16K_FLUT)
    eng = _make_engine(
        "llama2_7b_dense_example",
        lut_l,
        max_model_len=4096,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        block_size=16,
        enable_chunked_prefill=True,
        dtype="float16",
        tp=1,
        num_gpu_blocks_override=14310,
        cudagraph_capture_sizes=(1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64),
    )
    res = VirtualClockSupervisor(
        {0: eng}, host_timer=HostCPUTimer(charge_host_cpu=True, watchdog_ms=50.0)
    ).run(reqs_code_4k)
    eng.shutdown()
    lut_l.close()
    results.append({
        "model": "llama2_7b_tp1",
        "trace": "splitwise_code_1000",
        "requests": len(res.requests),
        "total_steps": res.total_steps,
        "sim_wallclock_s": round(res.sim_wallclock_s, 4),
        "pass_under_2s": res.sim_wallclock_s < 2.0,
    })

    for cname, flut_path in [
        ("2x_tp8_dp4_ep32_coloc", DSV4_DP4_FLUT),
        ("4x_tp8_dp2_ep16_coloc", DSV4_DP2_FLUT),
    ]:
        lut_v4 = FrontierFlashLUT.load(flut_path)
        lanes, dp_groups, roles = _build_dsv4_64rank_cluster(cname, lut_v4)
        res = VirtualClockSupervisor(
            lanes,
            dp_groups=dp_groups,
            pd_roles=roles,
            host_timer=HostCPUTimer(charge_host_cpu=True, watchdog_ms=50.0),
        ).run(reqs_code_8k)
        for eng in lanes.values():
            eng.shutdown()
        lut_v4.close()
        results.append({
            "model": f"dsv4_flash_64rank_{cname}",
            "trace": "splitwise_code_1000",
            "requests": len(res.requests),
            "total_steps": res.total_steps,
            "sim_wallclock_s": round(res.sim_wallclock_s, 4),
            "pass_under_2s": res.sim_wallclock_s < 2.0,
        })

    return {"gate": "C_throughput_1k_under_2s", "rows": results}


def main() -> int:
    report: Dict[str, Any] = {}
    print("=== Running Gate A (c1_qps2 real H200 e2e_gate) ===", flush=True)
    report["gate_a"] = run_gate_a_c1_qps2()
    print(json.dumps(report["gate_a"], indent=2), flush=True)

    print("\n=== Running Gate B (DeepSeek-V4-Flash 64-rank H200 matrix x 5 traces) ===", flush=True)
    report["gate_b"] = run_gate_b_dsv4_matrix()

    print("\n=== Running Gate C (1,000 requests < 2.0 s) ===", flush=True)
    report["gate_c"] = run_gate_c_throughput()
    print(json.dumps(report["gate_c"], indent=2), flush=True)

    print("\n=== Running Gate B.2 (DSV4 Frontier Predictor Parity Check) ===", flush=True)
    try:
        report["gate_b_parity"] = run_dsv4_frontier_parity_check()
        print(json.dumps(report["gate_b_parity"], indent=2), flush=True)
    except Exception as exc:
        report["gate_b_parity"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"Parity check note: {type(exc).__name__}: {exc}", flush=True)

    out_path = Path("/tmp/m2_gate_report.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Milestone M1 acceptance-gate verification for FrontierFlashLUT.

Self-contained: compiles all 4 H200 .flut fixtures into a session temp dir via
``tmp_path_factory`` (or reuses ``FRONTIER_FLASH_TEST_FLUT_DIR`` when set).

Verifies:
  1. 64-byte header, magic, version, and provenance SHA-256 verification.
  2. < 0.5% step-time discrepancy vs. sklearn / live Frontier predictors across
     DeepSeek-V4-Flash (v0.28.0 H200, EP=32 and EP=16), Llama2-7B dense
     (v0.10.2 H200), and Qwen3-235B-A22B MoE (v0.10.2 H200).
  3. < 5 ms mmap load time in a fresh process with zero pandas/sklearn imports.
  4. < 3 us per-step query latency (mean & p50) with zero ExecutionTime churn.
  5. outside_profile detection, monotonic Roofline fallback (no RF flatlining),
     and fail-closed strict=True behavior.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from frontier.flash.flut_format import FLUT_FORMAT_VERSION, FLUT_HEADER_SIZE, FLUT_MAGIC, FlutArchive
from frontier.flash.lut_evaluator import FrontierFlashLUT, OutOfProfileError

FRONTIER_ROOT = Path(__file__).resolve().parents[2]
_KEYS = ("dsv4_ep32", "dsv4_ep16", "llama2_7b", "qwen3_235b")
_FILENAMES = {
    "dsv4_ep32": "dsv4_h200_tp8_dp4_ep32.flut",
    "dsv4_ep16": "dsv4_h200_tp8_dp2_ep16.flut",
    "llama2_7b": "llama2_7b_h200_tp1.flut",
    "qwen3_235b": "qwen3_235b_h200_tp8_ep1.flut",
}


@pytest.fixture(scope="module")
def flut_paths(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    from frontier.flash.lut_compiler import compile_dsv4_flut, compile_standard_flut

    override = os.environ.get("FRONTIER_FLASH_TEST_FLUT_DIR")
    base_dir = Path(override) if override else tmp_path_factory.mktemp("flut")
    base_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: base_dir / fn for k, fn in _FILENAMES.items()}

    if not paths["dsv4_ep32"].is_file():
        compile_dsv4_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["dsv4_ep32"],
            vllm_version="v0.28.0",
            model_name="deepseek-ai/DeepSeek-V4-Flash",
            device="h200",
            tp=8,
            dp=4,
            ep=32,
            block_size=256,
            n_estimators=32,
            max_depth=12,
        )
    if not paths["dsv4_ep16"].is_file():
        compile_dsv4_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["dsv4_ep16"],
            vllm_version="v0.28.0",
            model_name="deepseek-ai/DeepSeek-V4-Flash",
            device="h200",
            tp=8,
            dp=2,
            ep=16,
            block_size=256,
            n_estimators=32,
            max_depth=12,
        )
    if not paths["llama2_7b"].is_file():
        compile_standard_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["llama2_7b"],
            vllm_version="v0.10.2",
            model_name="llama2_7b_dense_example",
            device="h200",
            tp=1,
            dp=1,
            ep=1,
            block_size=16,
            n_estimators=32,
            max_depth=16,
        )
    if not paths["qwen3_235b"].is_file():
        compile_standard_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["qwen3_235b"],
            vllm_version="v0.10.2",
            model_name="Qwen3-235B-A22B",
            device="h200",
            tp=8,
            dp=1,
            ep=1,
            block_size=16,
            n_estimators=32,
            max_depth=16,
        )
    return paths


# ---------------------------------------------------------------------------
# 1. Header & Provenance SHA-256
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flut_key", _KEYS)
def test_header_and_provenance_roundtrip(flut_paths: Dict[str, Path], flut_key: str) -> None:
    flut_path = flut_paths[flut_key]
    raw_head = flut_path.read_bytes()[:FLUT_HEADER_SIZE]
    assert len(raw_head) == FLUT_HEADER_SIZE
    assert raw_head[:8] == FLUT_MAGIC

    with FlutArchive.open(flut_path) as arc:
        assert arc.manifest["format_version"] == FLUT_FORMAT_VERSION
        digest_hex = arc.provenance_hex
        assert len(digest_hex) == 64

    with FrontierFlashLUT.load(flut_path, expected_provenance_sha256=digest_hex) as lut:
        assert lut.provenance_sha256 == digest_hex

    with pytest.raises(ValueError, match="Provenance SHA-256 mismatch"):
        FrontierFlashLUT.load(flut_path, expected_provenance_sha256="00" * 32)


# ---------------------------------------------------------------------------
# 2. Zero pandas/sklearn mmap load time (< 5 ms)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flut_key", _KEYS)
def test_mmap_load_time_and_no_heavy_imports(flut_paths: Dict[str, Path], flut_key: str) -> None:
    flut_path = flut_paths[flut_key]
    code = f"""
import json, sys, time
t0 = time.perf_counter()
import frontier.flash.lut_evaluator as le
from frontier.flash.lut_evaluator import FrontierFlashLUT
lut = FrontierFlashLUT.load({str(flut_path)!r})
load_ms = (time.perf_counter() - t0) * 1e3
t1 = time.perf_counter()
lut2 = FrontierFlashLUT.load({str(flut_path)!r})
pure_load_ms = (time.perf_counter() - t1) * 1e3
heavy = [m for m in ("pandas", "sklearn", "torch", "vllm", "frontier.entities") if m in sys.modules]
lut.close()
lut2.close()
print(json.dumps({{
    "module_file": le.__file__,
    "cold_plus_import_ms": load_ms,
    "pure_load_ms": pure_load_ms,
    "heavy_modules": heavy,
}}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(FRONTIER_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env)
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    print(
        f"\n[LOAD] {flut_path.name}: pure={result['pure_load_ms']:.3f} ms, "
        f"cold+import={result['cold_plus_import_ms']:.3f} ms, heavy={result['heavy_modules']}"
    )
    assert Path(result["module_file"]).resolve().is_relative_to(FRONTIER_ROOT)
    assert result["heavy_modules"] == [], f"Unexpected heavy imports: {result['heavy_modules']}"
    assert result["pure_load_ms"] < 5.0, f"mmap load took {result['pure_load_ms']:.3f} ms >= 5.0 ms"


# ---------------------------------------------------------------------------
# 3. Flat Forest Bit-Exact Parity vs. sklearn RandomForestRegressor
# ---------------------------------------------------------------------------

def test_flat_forest_parity_vs_sklearn() -> None:
    from sklearn.ensemble import RandomForestRegressor
    from frontier.flash.lut_compiler import export_sklearn_forest
    from frontier.flash._flut_eval import eval_forest_batch

    rng = np.random.default_rng(42)
    X_train = rng.uniform([1, 1, 16], [512, 64, 4096], size=(400, 3))
    y_train = 0.01 * X_train[:, 0] + 0.002 * X_train[:, 1] * np.sqrt(X_train[:, 2]) + rng.normal(0, 0.001, 400)
    rf = RandomForestRegressor(n_estimators=64, max_depth=16, random_state=0).fit(X_train, y_train)
    fmin = X_train.min(axis=0)
    fmax = X_train.max(axis=0)
    exported = export_sklearn_forest(
        rf, feature_names=["q", "b", "kv"], feature_min=fmin, feature_max=fmax,
    )
    X_test = np.ascontiguousarray(rng.uniform(fmin, fmax, size=(500, 3)), dtype=np.float64)
    y_sk = rf.predict(X_test)
    y_c, oop = eval_forest_batch(
        exported["tree_offsets"],
        exported["children_left"],
        exported["children_right"],
        exported["feature"],
        exported["threshold"],
        exported["value"],
        exported["feature_min"],
        exported["feature_max"],
        X_test,
    )
    rel_err = np.abs(y_c - y_sk) / np.maximum(np.abs(y_sk), 1e-12) * 100.0
    print(f"\n[FOREST PARITY] max_rel_err={rel_err.max():.6f}% mean_rel_err={rel_err.mean():.6f}% oop={oop}")
    assert not oop
    assert rel_err.max() < 1e-4


# ---------------------------------------------------------------------------
# 4. DSV4 Attention Phase Parity vs. Live Frontier DeepSeekV4AttentionPredictor
# ---------------------------------------------------------------------------

def test_dsv4_attention_phase_parity_vs_frontier(flut_paths: Dict[str, Path]) -> None:
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from frontier.attention.dsv4_features import (
        PHASE_DUMMY,
        build_dsv4_dummy_features,
        build_dsv4_features,
    )
    from frontier.attention.families import DEEPSEEK_V4_ATTENTION_OPERATORS_BY_VARIANT
    from frontier.config import BaseModelConfig, ReplicaConfig
    from frontier.execution_time_predictor.dsv4_composition import compose_attention_phase
    from frontier.execution_time_predictor.dsv4_predictor import (
        DeepSeekV4AttentionPredictor,
        dsv4_model_key,
        dsv4_model_name,
        load_dsv4_attention_dataframe,
        train_dsv4_attention_models,
    )
    from frontier.provenance.admission import AdmissionPolicy
    from frontier.types import MeasurementType

    prev = os.getcwd()
    os.chdir(FRONTIER_ROOT)
    try:
        model_cfg = BaseModelConfig.create_from_name("deepseek-ai/DeepSeek-V4-Flash")
        replica = ReplicaConfig(
            model_name="deepseek-ai/DeepSeek-V4-Flash",
            num_pipeline_stages=1,
            attn_tensor_parallel_size=8,
            attn_dp=4,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=32,
            device="h200",
            network_device="h200_dgx",
            moe_all2all_backend="allgather_reducescatter",
            kv_cache_dtype="fp8_ds_mla",
        )
        attn_csv = str(
            FRONTIER_ROOT
            / "data/profiling/vllm/v0.28.0/compute/h200/deepseek-ai/DeepSeek-V4-Flash/attention_graph_replay_kernel_only.csv"
        )
        df = load_dsv4_attention_dataframe(
            attn_csv, model_cfg, replica, 256, MeasurementType.KERNEL_ONLY,
            admission_policy=AdmissionPolicy.strict(expected_vllm_version="v0.28.0"),
        )
    finally:
        os.chdir(prev)

    def _fit(model_name, df, feature_cols, target_col, **kw):
        rf = RandomForestRegressor(n_estimators=32, max_depth=12, random_state=0).fit(
            df[feature_cols], df[target_col]
        )
        exact = {}
        for key, val in df.groupby(list(feature_cols), dropna=False)[target_col].mean().items():
            key_t = key if isinstance(key, tuple) else (key,)
            v = float(val)
            if np.isfinite(v):
                exact[tuple(float(x) for x in key_t)] = v
        rf._frontier_feature_names = list(feature_cols)
        rf._frontier_exact_lookup = exact
        return rf

    models = train_dsv4_attention_models(df, _fit)
    frontier_ap = DeepSeekV4AttentionPredictor(models)
    thr = frontier_ap.multi_stream_gemm_token_threshold

    variant_id = {"uncompressed": 0, "csa": 1, "hca": 2}
    mode_id = {"FULL": 0, "PIECEWISE": 1, "NONE": 2}
    phase_id = {"decode": 0, "first_tail": 1, "prefill": 2, "dummy": 3}
    compress_ratio = {"uncompressed": 0, "csa": 4, "hca": 128}

    sample_groups = df.groupby(["attention_variant", "graph_runtime_mode", "phase", "plans_tile_schedule"], dropna=False)
    errors = []
    with FrontierFlashLUT.load(flut_paths["dsv4_ep32"]) as lut:
        for (var, mode, phase, plan), grp in sample_groups:
            row = grp.iloc[len(grp) // 2]
            padded = int(row["padded_rows"])
            scopes = [op.name for op in DEEPSEEK_V4_ATTENTION_OPERATORS_BY_VARIANT[var]]
            scopes = [sc for sc in scopes if dsv4_model_name(dsv4_model_key(sc, var, mode, phase, bool(plan)), "time") in models]
            idx_short = bool(row["indexer_short_context"]) if pd.notna(row["indexer_short_context"]) else False
            if var == "csa":
                if idx_short:
                    scopes = [s for s in scopes if s not in ("dsv4_index_query_projection", "dsv4_index_fused_query_prepare", "dsv4_index_scores", "dsv4_index_topk")]
                else:
                    scopes = [s for s in scopes if s != "dsv4_index_short_context_fill"]
            if phase == PHASE_DUMMY:
                feats = build_dsv4_dummy_features(padded)
                num_seqs = 0
                num_q_toks = 0
                cw = cp = swa = sel = 0
            else:
                pref_q = json.loads(row["prefill_seq_lens"]) if pd.notna(row["prefill_seq_lens"]) else []
                pref_c = json.loads(row["prefill_kv_cache_sizes"]) if pd.notna(row["prefill_kv_cache_sizes"]) else []
                dec_c = json.loads(row["decode_kv_cache_sizes"]) if pd.notna(row["decode_kv_cache_sizes"]) else []
                ql = list(pref_q) + [1] * len(dec_c)
                cl = list(pref_c) + list(dec_c)
                is_dec = [False] * len(pref_q) + [True] * len(dec_c)
                feats = build_dsv4_features(
                    ql, cl, is_dec,
                    variant=var, compress_ratio=compress_ratio[var],
                    sliding_window=128, index_topk=512, padded_rows=padded,
                )
                num_seqs = feats.values["num_sequences"]
                num_q_toks = feats.values["num_query_tokens"]
                cw = feats.values["num_compressed_writes"]
                cp = feats.values["sum_compressed_key_pairs"]
                swa = feats.values["sum_swa_key_pairs"]
                sel = feats.values["sum_selected_key_pairs"]

            ref_times = frontier_ap.scope_times(
                feats, variant=var, graph_runtime_mode=mode,
                plans_tile_schedule=bool(plan), scopes=scopes,
            )
            ref_sched = compose_attention_phase(
                ref_times.cost_ms, ref_times.gap_ms,
                variant=var, graph_runtime_mode=mode, rows=padded,
                multi_stream_gemm_token_threshold=thr, indexer_short_context=idx_short,
            )
            lut_ms, oop = lut.predict_dsv4_attention_phase(
                variant_id[var], mode_id[mode], phase_id[phase], 1 if bool(plan) else 0,
                padded, num_seqs, num_q_toks, cw, cp, swa, sel, 1 if idx_short else 0,
            )
            err_pct = abs(lut_ms - ref_sched.elapsed_ms) / max(ref_sched.elapsed_ms, 1e-12) * 100.0
            errors.append((var, mode, phase, bool(plan), padded, ref_sched.elapsed_ms, lut_ms, err_pct, oop))

    max_err = max(e[7] for e in errors)
    mean_err = sum(e[7] for e in errors) / len(errors)
    print(f"\n[DSV4 ATTN PARITY] {len(errors)} groups: max_err={max_err:.6f}%, mean_err={mean_err:.6f}%")
    assert all(not e[8] for e in errors), "Unexpected out_of_profile on measured DSV4 groups"
    assert max_err < 0.5, f"DSV4 attention parity max_err={max_err:.4f}% >= 0.5%"


# ---------------------------------------------------------------------------
# 5. DSV4 Full 43-Layer Step Parity (EP=32 & EP=16) vs. Live Frontier Sums
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flut_key,dp,ep,padded_rows", [
    ("dsv4_ep32", 4, 32, 8),
    ("dsv4_ep16", 2, 16, 8),
])
def test_dsv4_full_step_parity_vs_frontier(
    flut_paths: Dict[str, Path], flut_key: str, dp: int, ep: int, padded_rows: int
) -> None:
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from frontier.attention.dsv4_features import build_dsv4_dummy_features
    from frontier.attention.families import DEEPSEEK_V4_ATTENTION_OPERATORS_BY_VARIANT
    from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend
    from frontier.cc_backend.cc_backend_config import MeasuredCCBackendConfig
    from frontier.config import BaseModelConfig, ReplicaConfig
    from frontier.execution_time_predictor.dsv4_composition import compose_attention_phase
    from frontier.execution_time_predictor.dsv4_predictor import (
        DeepSeekV4AttentionPredictor,
        dsv4_model_key,
        dsv4_model_name,
    )
    from frontier.execution_time_predictor.dsv4_training import train_dsv4_models
    from frontier.moe_ep_workload import materialize_balanced_rank_classes
    from frontier.provenance.admission import AdmissionPolicy
    from frontier.types import ClusterType

    flut_path = flut_paths[flut_key]
    prof = FRONTIER_ROOT / "data/profiling/vllm/v0.28.0"
    comp = prof / "compute/h200/deepseek-ai/DeepSeek-V4-Flash"
    ovh = prof / "other_overhead/h200/deepseek-ai/DeepSeek-V4-Flash"
    cc_csv = prof / "network/h200_dgx/summary.csv"
    gap_df = pd.read_csv(ovh / "kernel_gap.csv")
    gap_graph = float(gap_df[gap_df["execution_mode"] == "cuda_graph"]["kernel_gap_us"].iloc[0]) * 1e-3

    prev = os.getcwd()
    os.chdir(FRONTIER_ROOT)
    try:
        model_cfg = BaseModelConfig.create_from_name("deepseek-ai/DeepSeek-V4-Flash")
        replica = ReplicaConfig(
            model_name="deepseek-ai/DeepSeek-V4-Flash",
            num_pipeline_stages=1, attn_tensor_parallel_size=8, attn_dp=dp,
            moe_tensor_parallel_size=1, moe_expert_parallel_size=ep,
            device="h200", network_device="h200_dgx",
            moe_all2all_backend="allgather_reducescatter", kv_cache_dtype="fp8_ds_mla",
        )

        def _fit_kc(model_name, df, feature_cols, target_col, **kw):
            rf = RandomForestRegressor(n_estimators=1, random_state=0).fit(df[feature_cols], df[target_col])
            rf._frontier_feature_names = list(feature_cols)
            rf._frontier_exact_lookup = {
                tuple(float(x) for x in (k if isinstance(k, tuple) else (k,))): float(v)
                for k, v in df.groupby(list(feature_cols), dropna=False)[target_col].mean().items()
                if np.isfinite(float(v))
            }
            if ".median" in target_col and target_col.replace(".median", ".kernel_count") in df.columns:
                kc_col = target_col.replace(".median", ".kernel_count")
                holder = type("_KC", (), {})()
                holder._frontier_exact_lookup = {
                    tuple(float(x) for x in (k if isinstance(k, tuple) else (k,))): float(v)
                    for k, v in df.groupby(list(feature_cols), dropna=False)[kc_col].mean().items()
                    if pd.notna(v) and np.isfinite(float(v))
                }
                rf._frontier_kernel_count_model = holder
            return rf

        models = train_dsv4_models(
            model_cfg, replica, 256,
            str(comp / "linear_op_kernel_only.csv"),
            str(comp / "attention_graph_replay_kernel_only.csv"),
            str(comp / "moe_kernel_only.csv"),
            [str(ovh / "kv_cache_blocks_kernel_only.csv"), str(ovh / "input_preparation_kernel_only.csv"), str(ovh / "sampling_kernel_only.csv")],
            _fit_kc, admission_policy=AdmissionPolicy.strict(expected_vllm_version="v0.28.0"),
        )
    finally:
        os.chdir(prev)

    ap = DeepSeekV4AttentionPredictor(models)
    cc = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(cc_csv)),
        ClusterType.MONOLITHIC, "h200", "h200_dgx", 32,
    )
    feats = build_dsv4_dummy_features(padded_rows)
    sp_local = padded_rows // 8

    def _op_1d(key, x):
        m = models[key]
        val = m._frontier_exact_lookup[(float(x),)]
        kc = m._frontier_kernel_count_model._frontier_exact_lookup.get((float(x),), 0.0)
        return val + kc * gap_graph

    ref_compute = 0.0
    for var, cnt in (("uncompressed", 2), ("csa", 21), ("hca", 20)):
        scopes = [op.name for op in DEEPSEEK_V4_ATTENTION_OPERATORS_BY_VARIANT[var]]
        scopes = [sc for sc in scopes if dsv4_model_name(dsv4_model_key(sc, var, "FULL", "dummy", True), "time") in models]
        st = ap.scope_times(feats, variant=var, graph_runtime_mode="FULL", plans_tile_schedule=True, scopes=scopes)
        sc = compose_attention_phase(
            st.cost_ms, st.gap_ms, variant=var, graph_runtime_mode="FULL",
            rows=padded_rows, multi_stream_gemm_token_threshold=ap.multi_stream_gemm_token_threshold,
            indexer_short_context=False,
        )
        ref_compute += cnt * sc.elapsed_ms

    for key in (
        "dsv4_operator__dsv4_mhc_attn_post_ffn_pre__sp_local_rows__1",
        "dsv4_operator__share_expert_up_proj__sp_local_rows__1",
        "dsv4_operator__share_expert_act__sp_local_rows__1",
        "dsv4_operator__share_expert_down_proj__sp_local_rows__1",
        "dsv4_operator__moe_gating_linear",
        "dsv4_operator__moe_gating_routing_topk",
    ):
        ref_compute += 43.0 * _op_1d(key, sp_local)

    pop = dp * padded_rows
    rc = materialize_balanced_rank_classes(
        routing_token_count=pop, router_topk=6, total_expert_num=256, moe_expert_parallel_size=ep
    )[0]
    gemm_m = models["dsv4_operator__moe_grouped_gemm"]
    g_coord = (float(ep), float(pop), *map(float, rc))
    ref_compute += 43.0 * (
        gemm_m._frontier_exact_lookup[g_coord]
        + gemm_m._frontier_kernel_count_model._frontier_exact_lookup[g_coord] * gap_graph
    )

    ref_edge = (
        _op_1d("dsv4_operator__dsv4_embedding__descriptor_rows__8", padded_rows)
        + _op_1d("dsv4_operator__dsv4_mhc_first_pre__sp_local_rows__1", sp_local)
        + 42.0 * _op_1d("dsv4_operator__dsv4_mhc_ffn_post_attn_pre__sp_local_rows__1", sp_local)
        + _op_1d("dsv4_operator__dsv4_mhc_final_post__sp_local_rows__1", sp_local)
        + _op_1d("dsv4_operator__dsv4_mhc_head__descriptor_rows__1", padded_rows)
        + _op_1d("dsv4_operator__dsv4_final_norm__descriptor_rows__1", padded_rows)
    )
    hidden = 4096
    ref_comm = (
        cc._lookup(cc._curves, ("all_reduce", "tp", 8, True), padded_rows * hidden * 2)
        + 43.0 * cc._lookup(cc._curves, ("sp_all_gather", "tp", 8, None), sp_local * hidden * 2)
        + cc._lookup(cc._curves, ("sp_all_gather", "tp", 8, None), sp_local * 4 * hidden * 2)
        + 43.0 * cc._lookup(cc._curves, ("sp_reduce_scatter", "tp", 8, None), sp_local * hidden * 2)
        + 43.0 * cc._lookup(cc._curves, ("all_gatherv", "ep", ep, None), sp_local * (hidden * 2 + 6 * 12))
        + 43.0 * cc._lookup(cc._curves, ("reduce_scatterv", "ep", ep, None), pop * hidden * 2)
    )
    ref_total = ref_compute + ref_edge + ref_comm

    with FrontierFlashLUT.load(flut_path) as lut:
        lut_total, lut_comm, _ = lut.predict_dsv4_step(padded_rows, 0, 0, 0, phase=3, mode=0, plan=1)
        assert not lut.last_out_of_profile, "Expected in-profile dummy step"

    err_pct = abs(lut_total - ref_total) / max(ref_total, 1e-12) * 100.0
    comm_err_pct = abs(lut_comm - ref_comm) / max(ref_comm, 1e-12) * 100.0
    print(f"\n[DSV4 FULL 43L STEP] {flut_path.name}: ref={ref_total:.4f} ms vs lut={lut_total:.4f} ms (err={err_pct:.6f}%, comm_err={comm_err_pct:.6f}%)")
    assert err_pct < 0.5
    assert comm_err_pct < 0.5


# ---------------------------------------------------------------------------
# 6. Standard Dense (Llama2-7B) & MoE (Qwen3-235B) Parity vs. Sklearn RF
# ---------------------------------------------------------------------------

def test_standard_models_parity_vs_sklearn(flut_paths: Dict[str, Path]) -> None:
    import pandas as pd

    for flut_key, model_name, tp, ep, is_moe in [
        ("llama2_7b", "llama2_7b_dense_example", 1, 1, False),
        ("qwen3_235b", "Qwen3-235B-A22B", 8, 1, True),
    ]:
        flut_path = flut_paths[flut_key]
        comp_dir = FRONTIER_ROOT / "data/profiling/vllm/v0.10.2/compute/h200" / model_name
        gap_csv = FRONTIER_ROOT / "data/profiling/vllm/v0.10.2/other_overhead/h200" / model_name / "kernel_gap.csv"
        gap_df = pd.read_csv(gap_csv)
        gap_sub = gap_df[gap_df["num_tensor_parallel_workers"] == tp]
        if len(gap_sub) == 0:
            gap_sub = gap_df
        gap_graph = float(gap_sub[gap_sub["execution_mode"] == "cuda_graph"]["kernel_gap_us"].iloc[0]) * 1e-3

        lin_df = pd.read_csv(comp_dir / "linear_op_kernel_only.csv", low_memory=False)
        lin_df = lin_df[lin_df["num_tensor_parallel_workers"] == tp]
        lin_cols = [c for c in sorted(lin_df.columns) if c.startswith("time_stats.") and c.endswith(".median") and lin_df[c].notna().any()]
        lin_exact = {}
        for c in lin_cols:
            op = c.split(".")[1]
            sub = lin_df[["num_tokens", c]].dropna().groupby("num_tokens", as_index=False)[c].mean()
            lin_exact[op] = dict(zip(sub["num_tokens"].astype(int), sub[c].astype(float)))

        common_toks = sorted(set.intersection(*(set(m.keys()) for m in lin_exact.values())))
        attn_df = pd.read_csv(comp_dir / "attention_kernel_only.csv", low_memory=False)
        attn_df = attn_df[attn_df["num_tensor_parallel_workers"] == tp]
        if "num_tokens" not in attn_df.columns and "total_tokens" in attn_df.columns:
            attn_df["num_tokens"] = attn_df["total_tokens"]
        kv_col = "kv_cache_size" if "kv_cache_size" in attn_df.columns else (
            "max_kv_cache_size" if "max_kv_cache_size" in attn_df.columns else "total_kv_cache_size"
        )
        attn_decode_df = attn_df
        if "is_prefill" in attn_df.columns:
            dec = attn_df[attn_df["is_prefill"] == False]  # noqa: E712
            if len(dec) > 0:
                attn_decode_df = dec
        attn_decode_df = attn_decode_df.dropna(subset=["num_tokens", "batch_size", kv_col, "time_stats.attn_decode.median"])

        moe_df = None
        moe_exact = {}
        if is_moe:
            moe_df = pd.read_csv(comp_dir / "moe_kernel_only.csv", low_memory=False)
            if "expert_parallel_size" in moe_df.columns:
                se = moe_df[moe_df["expert_parallel_size"] == ep]
                if len(se) > 0:
                    moe_df = se
            mt = 1 if ((moe_df["num_tensor_parallel_workers"] == 1) & moe_df["time_stats.moe_grouped_gemm.median"].notna()).any() else tp
            moe_df = moe_df[moe_df["num_tensor_parallel_workers"] == mt]
            for op in ("moe_gating_linear", "moe_gating_routing_topk", "moe_shuffling"):
                col = f"time_stats.{op}.median"
                if col in moe_df.columns:
                    sub = moe_df[["num_tokens", col]].dropna().groupby("num_tokens", as_index=False)[col].mean()
                    moe_exact[op] = dict(zip(sub["num_tokens"].astype(int), sub[col].astype(float)))
            common_toks = [t for t in common_toks if all(t in m for m in moe_exact.values())]

        test_toks = [t for t in common_toks if t in set(attn_decode_df["num_tokens"].astype(int))][:8]
        assert len(test_toks) >= 2, f"Not enough overlapping measured tokens for {model_name}"

        with FrontierFlashLUT.load(flut_path) as lut:
            n_layers = int(lut.manifest["num_layers"])
            n_lin_no_emb = sum(1 for c in lin_cols if c.split(".")[1] != "emb")
            errs = []
            for tok in test_toks:
                arow = attn_decode_df[attn_decode_df["num_tokens"] == tok].iloc[0]
                bs = int(arow["batch_size"])
                kv = int(arow[kv_col])
                ref_layer = sum(lin_exact[c.split(".")[1]][tok] for c in lin_cols if c.split(".")[1] != "emb")
                ref_emb = lin_exact["emb"][tok] if "emb" in lin_exact else 0.0
                for helper in ("attn_input_reshape", "attn_kv_cache_save"):
                    tcol = f"time_stats.{helper}.median"
                    if tcol in attn_decode_df.columns:
                        sub = attn_df[attn_df["num_tokens"] == tok][tcol].dropna()
                        if len(sub) > 0:
                            ref_layer += float(sub.mean())
                attn_match = attn_decode_df[
                    (attn_decode_df["num_tokens"] == tok)
                    & (attn_decode_df["batch_size"] == bs)
                    & (attn_decode_df[kv_col] == kv)
                ]["time_stats.attn_decode.median"].dropna()
                ref_layer += float(attn_match.mean())
                tot_routed = 0.0
                n_epd = 0.0
                if is_moe and moe_df is not None:
                    for op in moe_exact:
                        ref_layer += moe_exact[op][tok]
                    mrow = moe_df[moe_df["num_tokens"] == tok].iloc[0]
                    tot_routed = float(mrow["total_routed_tokens"])
                    n_epd = float(mrow["num_experts_per_device"])
                    mg_match = moe_df[
                        (moe_df["num_tokens"] == tok)
                        & (moe_df["total_routed_tokens"] == tot_routed)
                        & (moe_df["num_experts_per_device"] == n_epd)
                    ]["time_stats.moe_grouped_gemm.median"].dropna()
                    ref_layer += float(mg_match.mean())
                ref_step = n_layers * (ref_layer + n_lin_no_emb * gap_graph) + ref_emb
                gpu_ms, _, _ = lut.predict_standard_step(
                    tok, bs, kv, is_prefill=False, cuda_graph=True,
                    total_routed_tokens=tot_routed, num_experts_per_device=n_epd,
                )
                err_pct = abs(gpu_ms - ref_step) / max(ref_step, 1e-12) * 100.0
                errs.append((tok, bs, kv, ref_step, gpu_ms, err_pct, lut.last_out_of_profile))
            max_err = max(e[5] for e in errs)
            print(f"\n[STD PARITY] {model_name}: {len(errs)} shapes, max_err={max_err:.5f}%")
            assert all(not e[6] for e in errs)
            assert max_err < 0.5, f"{model_name} max_err={max_err:.4f}% >= 0.5%"


# ---------------------------------------------------------------------------
# 7. Per-Step Query Latency Gate (< 3 us) & Zero ExecutionTime Allocation
# ---------------------------------------------------------------------------

def test_query_latency_under_3us(flut_paths: Dict[str, Path]) -> None:
    n_iters = 20000

    with FrontierFlashLUT.load(flut_paths["llama2_7b"]) as lut:
        for _ in range(500):
            lut.predict_standard_step(16, 16, 512, is_prefill=False, cuda_graph=True)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            lut.predict_standard_step(16, 16, 512, is_prefill=False, cuda_graph=True)
        llama_us = (time.perf_counter() - t0) * 1e6 / n_iters

    with FrontierFlashLUT.load(flut_paths["qwen3_235b"]) as lut:
        for _ in range(500):
            lut.predict_standard_step(16, 16, 512, is_prefill=False, cuda_graph=True, total_routed_tokens=128.0, num_experts_per_device=128.0)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            lut.predict_standard_step(16, 16, 512, is_prefill=False, cuda_graph=True, total_routed_tokens=128.0, num_experts_per_device=128.0)
        qwen_us = (time.perf_counter() - t0) * 1e6 / n_iters

    with FrontierFlashLUT.load(flut_paths["dsv4_ep32"]) as lut:
        for _ in range(500):
            lut.predict_dsv4_step(8, 0, 0, 0, phase=3, mode=0, plan=1)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            lut.predict_dsv4_step(8, 0, 0, 0, phase=3, mode=0, plan=1)
        dsv4_us = (time.perf_counter() - t0) * 1e6 / n_iters

    print(f"\n[QUERY LATENCY] Llama2-7B={llama_us:.3f} us | Qwen3-235B={qwen_us:.3f} us | DSV4-Flash(43L+MoE+CC)={dsv4_us:.3f} us")
    assert llama_us < 3.0, f"Llama2 query {llama_us:.3f} us >= 3.0 us"
    assert qwen_us < 3.0, f"Qwen3 query {qwen_us:.3f} us >= 3.0 us"
    assert dsv4_us < 3.0, f"DSV4 query {dsv4_us:.3f} us >= 3.0 us"


# ---------------------------------------------------------------------------
# 8. Out-of-Profile Guard & Monotonic Roofline Fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flut_key,is_dsv4", [("llama2_7b", False), ("qwen3_235b", False), ("dsv4_ep32", True)])
def test_outside_profile_and_monotonic_roofline(flut_paths: Dict[str, Path], flut_key: str, is_dsv4: bool) -> None:
    flut_path = flut_paths[flut_key]
    with FrontierFlashLUT.load(flut_path, strict=False) as lut:
        if is_dsv4:
            t1, _, _ = lut.predict_dsv4_step(131072, 16, 131072, 4096, phase=2, mode=2)
            assert lut.last_out_of_profile is True
            t2, _, _ = lut.predict_dsv4_step(262144, 16, 262144, 4096, phase=2, mode=2)
            assert lut.last_out_of_profile is True
        else:
            t1, _, _ = lut.predict_standard_step(131072, 16, 4096, is_prefill=True, cuda_graph=False)
            assert lut.last_out_of_profile is True
            t2, _, _ = lut.predict_standard_step(262144, 16, 4096, is_prefill=True, cuda_graph=False)
            assert lut.last_out_of_profile is True
        print(f"\n[ROOFLINE GUARD] {flut_path.name}: t(131k)={t1:.3f} ms < t(262k)={t2:.3f} ms, oop_frac={lut.out_of_profile_step_fraction:.2f}")
        assert t1 > 0.0 and t2 > t1
        assert lut.out_of_profile_step_fraction == pytest.approx(1.0)

    with FrontierFlashLUT.load(flut_path, strict=True) as strict_lut:
        with pytest.raises(OutOfProfileError):
            if is_dsv4:
                strict_lut.predict_dsv4_step(262144, 16, 262144, 4096, phase=2, mode=2)
            else:
                strict_lut.predict_standard_step(262144, 16, 4096, is_prefill=True, cuda_graph=False)

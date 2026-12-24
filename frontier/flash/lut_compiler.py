"""Offline compiler from Frontier profiling datasets / predictors to immutable .flut archives.

This module intentionally imports Frontier training, pandas, and scikit-learn.
Runtime evaluation via ``frontier.flash.lut_evaluator`` never imports this module.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from contextlib import contextmanager
import os

@contextmanager
def _in_dir(path: Path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

from frontier.flash.flut_format import (
    FLAG_HAS_CC_CURVES,
    FLAG_HAS_DENSE,
    FLAG_HAS_DSV4,
    FLAG_HAS_KERNEL_GAP,
    FLAG_HAS_MOE,
    FLAG_HAS_ROOFLINE,
    FlutBuilder,
    compute_provenance_sha256,
)

# Default GPU peak specs aligned with Frontier data/config/device/*.json
_DEVICE_SPECS: Dict[str, Dict[str, float]] = {
    "h200": {"fp16_tflops": 1979.0, "hbm_bw_gb_s": 4800.0, "total_memory_gb": 141.0},
    "h800": {"fp16_tflops": 1979.0, "hbm_bw_gb_s": 3350.0, "total_memory_gb": 80.0},
    "h20": {"fp16_tflops": 296.0, "hbm_bw_gb_s": 4000.0, "total_memory_gb": 96.0},
    "mi355x": {"fp16_tflops": 2500.0, "hbm_bw_gb_s": 8000.0, "total_memory_gb": 288.0},
}


def export_sklearn_forest(
    estimator: Any,
    *,
    feature_names: Sequence[str],
    feature_min: Sequence[float],
    feature_max: Sequence[float],
    exact_lookup: Optional[Mapping[Tuple[float, ...], float]] = None,
    ratio_scale_col: int = -1,
) -> Dict[str, Any]:
    """Flatten a fitted sklearn RandomForestRegressor or DecisionTreeRegressor.

    Node indices inside each tree remain local (0-based relative to
    ``tree_offsets[t]``), matching ``sklearn.tree._tree.Tree`` directly.
    Features are cast to float32 inside the C evaluator before ``<= threshold``
    to reproduce sklearn split decisions bit-for-bit.
    """
    if isinstance(estimator, RandomForestRegressor):
        trees = [e.tree_ for e in estimator.estimators_]
    elif isinstance(estimator, DecisionTreeRegressor):
        trees = [estimator.tree_]
    else:
        raise TypeError(
            f"Unsupported estimator type for flat forest export: {type(estimator).__name__}"
        )

    offsets = [0]
    c_left: List[np.ndarray] = []
    c_right: List[np.ndarray] = []
    feat: List[np.ndarray] = []
    thresh: List[np.ndarray] = []
    vals: List[np.ndarray] = []

    for tree in trees:
        n = tree.node_count
        offsets.append(offsets[-1] + n)
        c_left.append(np.asarray(tree.children_left, dtype=np.int32))
        c_right.append(np.asarray(tree.children_right, dtype=np.int32))
        feat.append(np.asarray(tree.feature, dtype=np.int32))
        thresh.append(np.asarray(tree.threshold, dtype=np.float32))
        vals.append(np.asarray(tree.value[:, 0, 0], dtype=np.float32))

    ek_keys = None
    ek_vals = None
    if exact_lookup:
        n_f = len(feature_names)
        rows_k = []
        rows_v = []
        for k, v in exact_lookup.items():
            if len(k) == n_f and np.isfinite(v):
                rows_k.append([float(x) for x in k])
                rows_v.append(float(v))
        if rows_k:
            ek_keys = np.asarray(rows_k, dtype=np.float64)
            ek_vals = np.asarray(rows_v, dtype=np.float32)

    return {
        "tree_offsets": np.asarray(offsets, dtype=np.int32),
        "children_left": np.concatenate(c_left) if c_left else np.empty(0, dtype=np.int32),
        "children_right": np.concatenate(c_right) if c_right else np.empty(0, dtype=np.int32),
        "feature": np.concatenate(feat) if feat else np.empty(0, dtype=np.int32),
        "threshold": np.concatenate(thresh) if thresh else np.empty(0, dtype=np.float32),
        "value": np.concatenate(vals) if vals else np.empty(0, dtype=np.float32),
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "feature_min": np.asarray(feature_min, dtype=np.float64),
        "feature_max": np.asarray(feature_max, dtype=np.float64),
        "exact_kv_keys": ek_keys,
        "exact_kv_values": ek_vals,
        "ratio_scale_col": int(ratio_scale_col),
    }


def _extract_kernel_gap_ms(kernel_gap_csv: Path, tp: int) -> Dict[str, float]:
    """Read Frontier kernel_gap.csv (us) and return ms per segment class."""
    if not kernel_gap_csv.is_file():
        return {}
    df = pd.read_csv(kernel_gap_csv)
    if "num_tensor_parallel_workers" in df.columns:
        sub = df[df["num_tensor_parallel_workers"] == tp]
        if len(sub) > 0:
            df = sub
    result: Dict[str, float] = {}
    for _, row in df.iterrows():
        mode = str(row["execution_mode"])
        result[mode] = float(row["kernel_gap_us"]) * 1e-3
    return result


def _extract_cc_backend(builder: FlutBuilder, summary_csv: Path) -> Dict[str, Any]:
    """Extract MeasuredCCBackend curves and exact SP rows into .flut sections."""
    from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend
    from frontier.cc_backend.cc_backend_config import MeasuredCCBackendConfig
    from frontier.types import ClusterType

    cc = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(summary_csv)),
        ClusterType.MONOLITHIC,
        "h200",
        "h200_dgx",
        32,
    )
    curve_index: Dict[str, str] = {}
    for key, curve in sorted(cc._curves.items(), key=lambda kv: str(kv[0])):
        op, domain, size, graph = key
        sec_name = f"cc__{op}__{domain}__{size}__{graph}"
        builder.add_cc_curve(
            sec_name,
            np.asarray(curve.sizes, dtype=np.int64),
            np.asarray(curve.times_us, dtype=np.float64),
            meta={
                "op": str(op),
                "domain": str(domain),
                "group_size": int(size),
                "cuda_graph": None if graph is None else bool(graph),
                "calls": list(curve.calls),
            },
        )
        curve_index[f"{op}|{domain}|{size}|{graph}"] = sec_name

    exact_sp_index: Dict[str, float] = {}
    for (key, rows, data_bytes), time_us in cc._exact_sp_times.items():
        op, domain, size, graph = key
        rows_str = ",".join(str(int(r)) for r in rows)
        exact_sp_index[f"{op}|{domain}|{size}|{graph}|{rows_str}|{int(data_bytes)}"] = float(time_us)

    return {
        "curve_index": curve_index,
        "exact_sp_times_us": exact_sp_index,
    }


def _fit_frontier_rf(
    model_name: str,
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    *,
    num_estimators: Tuple[int, ...] = (32,),
    max_depth: Tuple[int, ...] = (12,),
    min_samples_split: Tuple[int, ...] = (2,),
    k_fold_cv_splits: int = 5,
    n_jobs: int = 4,
    **_: Any,
) -> RandomForestRegressor:
    """Train a RandomForestRegressor matching Frontier SklearnExecutionTimePredictor."""
    X = df[feature_cols]
    y = df[target_col]
    if len(df) == 1:
        est = RandomForestRegressor(n_estimators=1, random_state=0).fit(X, y)
    elif len(num_estimators) == 1 and len(max_depth) == 1 and len(min_samples_split) == 1:
        est = RandomForestRegressor(
            n_estimators=num_estimators[0],
            max_depth=max_depth[0],
            min_samples_split=min_samples_split[0],
            random_state=0,
            n_jobs=n_jobs,
        ).fit(X, y)
    else:
        cv = 2 if len(df) < k_fold_cv_splits else k_fold_cv_splits
        gs = GridSearchCV(
            estimator=RandomForestRegressor(random_state=0),
            param_grid={
                "n_estimators": list(num_estimators),
                "max_depth": list(max_depth),
                "min_samples_split": list(min_samples_split),
            },
            scoring="neg_mean_absolute_percentage_error",
            cv=cv,
            n_jobs=n_jobs,
        )
        gs.fit(X, y)
        est = gs.best_estimator_

    # Match upstream Frontier _build_exact_feature_lookup (grouped mean across duplicates)
    exact: Dict[Tuple[float, ...], float] = {}
    if not df.empty:
        grouped = df.groupby(list(feature_cols), dropna=False)[target_col].mean()
        for key, val in grouped.items():
            key_t = key if isinstance(key, tuple) else (key,)
            fval = float(val)
            if np.isfinite(fval):
                exact[tuple(float(v) for v in key_t)] = fval

    est._frontier_feature_names = list(feature_cols)
    est._frontier_exact_lookup = exact
    return est


def _export_dsv4_model_table(
    builder: FlutBuilder,
    table_name: str,
    model: Any,
    df_fallback_cols: Sequence[str],
    *,
    kernel_count_model: Any = None,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Export a single DSV4 operator or attention model (exact_kv or flat_forest)."""
    feature_names = list(getattr(model, "_frontier_feature_names", df_fallback_cols))
    exact: Mapping[Tuple[float, ...], float] = getattr(model, "_frontier_exact_lookup", {})
    kc_exact: Mapping[Tuple[float, ...], float] = (
        getattr(kernel_count_model, "_frontier_exact_lookup", {})
        if kernel_count_model is not None
        else {}
    )
    if exact:
        keys = np.asarray([[float(x) for x in k] for k in exact.keys()], dtype=np.float64)
        vals = np.asarray([float(v) for v in exact.values()], dtype=np.float32)
        kc_arr = None
        if kc_exact:
            kc_arr = np.asarray([float(kc_exact.get(k, 0.0)) for k in exact.keys()], dtype=np.float32)
        fmin = keys.min(axis=0)
        fmax = keys.max(axis=0)
    else:
        keys = np.empty((0, len(feature_names)), dtype=np.float64)
        vals = np.empty(0, dtype=np.float32)
        kc_arr = None
        fmin = np.zeros(len(feature_names), dtype=np.float64)
        fmax = np.zeros(len(feature_names), dtype=np.float64)

    if isinstance(model, (RandomForestRegressor, DecisionTreeRegressor)) and meta and meta.get("export_forest"):
        ff = export_sklearn_forest(
            model,
            feature_names=feature_names,
            feature_min=fmin,
            feature_max=fmax,
            exact_lookup=exact,
        )
        builder.add_flat_forest(table_name, **ff, meta=meta)
    else:
        builder.add_exact_kv(
            table_name,
            keys,
            vals,
            kernel_counts=kc_arr,
            feature_names=feature_names,
            meta=meta,
        )


def compile_dsv4_flut(
    *,
    frontier_root: Path,
    output_path: Path,
    vllm_version: str = "v0.28.0",
    model_name: str = "deepseek-ai/DeepSeek-V4-Flash",
    device: str = "h200",
    tp: int = 8,
    dp: int = 4,
    ep: int = 32,
    pp: int = 1,
    block_size: int = 256,
    network_device: str = "h200_dgx",
    kv_cache_dtype: str = "fp8_ds_mla",
    n_estimators: int = 32,
    max_depth: int = 12,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """Compile DeepSeek-V4-Flash H200 v0.28.0 profiling tables into a .flut archive."""
    from frontier.config import BaseModelConfig, ReplicaConfig
    from frontier.execution_time_predictor.dsv4_training import train_dsv4_models
    from frontier.provenance.admission import AdmissionPolicy

    prof_root = frontier_root / "data" / "profiling" / "vllm" / vllm_version
    comp_dir = prof_root / "compute" / device / model_name
    ovh_dir = prof_root / "other_overhead" / device / model_name
    cc_csv = prof_root / "network" / network_device / "summary.csv"

    linear_f = comp_dir / "linear_op_kernel_only.csv"
    attn_f = comp_dir / "attention_graph_replay_kernel_only.csv"
    moe_f = comp_dir / "moe_kernel_only.csv"
    kv_blocks_f = ovh_dir / "kv_cache_blocks_kernel_only.csv"
    input_prep_f = ovh_dir / "input_preparation_kernel_only.csv"
    sampling_f = ovh_dir / "sampling_kernel_only.csv"
    gap_f = ovh_dir / "kernel_gap.csv"

    input_files: Dict[str, Path] = {
        "linear": linear_f,
        "attention": attn_f,
        "moe": moe_f,
        "kv_cache_blocks": kv_blocks_f,
        "input_preparation": input_prep_f,
        "sampling": sampling_f,
        "kernel_gap": gap_f,
        "cc_summary": cc_csv,
    }
    identity = {
        "model_name": model_name,
        "model_family": "dsv4",
        "device": device,
        "network_device": network_device,
        "vllm_version": vllm_version,
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "pp": pp,
        "block_size": block_size,
        "kv_cache_dtype": kv_cache_dtype,
    }
    prov_digest, per_file_sha = compute_provenance_sha256(input_files, identity)

    with _in_dir(frontier_root):
        model_cfg = BaseModelConfig.create_from_name(model_name)
        replica = ReplicaConfig(
            model_name=model_name,
            num_pipeline_stages=pp,
            attn_tensor_parallel_size=tp,
            attn_dp=dp,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=ep,
            device=device,
            network_device=network_device,
            moe_all2all_backend="allgather_reducescatter",
            kv_cache_dtype=kv_cache_dtype,
        )

    def _fit_with_kc(model_name: str, df: pd.DataFrame, feature_cols: List[str], target_col: str, **kw: Any):
        est = _fit_frontier_rf(
            model_name,
            df,
            feature_cols,
            target_col,
            num_estimators=(n_estimators,),
            max_depth=(max_depth,),
            n_jobs=n_jobs,
        )
        if ".median" in target_col:
            kc_col = target_col.replace(".median", ".kernel_count")
            if kc_col in df.columns:
                kc_map: Dict[Tuple[float, ...], float] = {}
                if not df.empty:
                    kc_grouped = df.groupby(list(feature_cols), dropna=False)[kc_col].mean()
                    for key, val in kc_grouped.items():
                        key_t = key if isinstance(key, tuple) else (key,)
                        if pd.notna(val) and np.isfinite(float(val)):
                            kc_map[tuple(float(v) for v in key_t)] = float(val)

                class _KCHolder:
                    pass

                holder = _KCHolder()
                holder._frontier_exact_lookup = kc_map
                est._frontier_kernel_count_model = holder
        return est

    policy = AdmissionPolicy.strict(expected_vllm_version=vllm_version)
    with _in_dir(frontier_root):
        models = train_dsv4_models(
            model_cfg,
            replica,
            block_size,
            str(linear_f),
            str(attn_f),
            str(moe_f),
            [str(kv_blocks_f), str(input_prep_f), str(sampling_f)],
            _fit_with_kc,
            admission_policy=policy,
        )

    builder = FlutBuilder()
    flags = FLAG_HAS_DSV4 | FLAG_HAS_ROOFLINE

    kernel_gap_ms = _extract_kernel_gap_ms(gap_f, tp)
    if kernel_gap_ms:
        flags |= FLAG_HAS_KERNEL_GAP

    cc_meta = _extract_cc_backend(builder, cc_csv)
    flags |= FLAG_HAS_CC_CURVES

    multi_stream_threshold = 1024
    attn_table_count = 0
    op_table_names: List[str] = []

    _DSV4_VARIANTS = {"uncompressed": 0, "csa": 1, "hca": 2}
    _DSV4_MODES = {"FULL": 0, "PIECEWISE": 1, "NONE": 2}
    _DSV4_PHASES = {"decode": 0, "first_tail": 1, "prefill": 2, "dummy": 3}
    _DSV4_SCOPES = {
        "dsv4_fused_qkv_projection": 0,
        "dsv4_fused_qkv_rmsnorm": 1,
        "dsv4_q_projection": 2,
        "dsv4_fused_q_kv_prepare": 3,
        "dsv4_compressor_projection": 4,
        "dsv4_compressor_save_partial_states": 5,
        "dsv4_compressor_fused_compress_store": 6,
        "dsv4_index_weights_projection": 7,
        "dsv4_index_compressor_projection": 8,
        "dsv4_index_compressor_save_partial_states": 9,
        "dsv4_index_compressor_fused_compress_store": 10,
        "dsv4_index_query_projection": 11,
        "dsv4_index_fused_query_prepare": 12,
        "dsv4_index_short_context_fill": 13,
        "dsv4_index_scores": 14,
        "dsv4_index_topk": 15,
        "dsv4_sparse_attention": 16,
        "dsv4_query_padding": 17,
        "dsv4_attention_output_zero": 18,
        "dsv4_output_inv_rope_quant": 19,
        "dsv4_grouped_output_projection": 20,
        "dsv4_output_projection": 21,
    }

    descriptors = np.zeros((72, 24, 2, 10), dtype=np.int64)
    p_tree_offsets: List[np.ndarray] = []
    p_c_left: List[np.ndarray] = []
    p_c_right: List[np.ndarray] = []
    p_feat: List[np.ndarray] = []
    p_thresh: List[np.ndarray] = []
    p_val: List[np.ndarray] = []
    p_fmin: List[np.ndarray] = []
    p_fmax: List[np.ndarray] = []
    p_ek: List[np.ndarray] = []
    p_ev: List[np.ndarray] = []
    cur_tree_off = 0
    cur_node = 0
    cur_fbound = 0
    cur_ek_f64 = 0
    cur_ev = 0

    for name in sorted(models):
        m = models[name]
        feats = list(getattr(m, "_frontier_feature_names", []))
        if name.startswith("dsv4_attention__"):
            thr = getattr(m, "_frontier_dsv4_multi_stream_gemm_token_threshold", None)
            if thr is not None:
                multi_stream_threshold = int(thr)
            parts = name.split("__")
            # dsv4_attention__{scope}__{variant}__{mode}__{phase}__[{plan}__]{cost|gap}
            sc_name, v_name, md_name, ph_name = parts[1], parts[2], parts[3], parts[4]
            if len(parts) == 7:
                pl_idx = 1 if parts[5] == "True" else 0
                tgt_idx = 0 if parts[6] == "time" else 1
            else:
                pl_idx = 0
                tgt_idx = 0 if parts[5] == "time" else 1
            v_idx = _DSV4_VARIANTS[v_name]
            md_idx = _DSV4_MODES[md_name]
            ph_idx = _DSV4_PHASES[ph_name]
            sc_idx = _DSV4_SCOPES[sc_name]
            bidx = (((v_idx * 3 + md_idx) * 4) + ph_idx) * 2 + pl_idx

            exact = getattr(m, "_frontier_exact_lookup", {})
            n_f = len(feats)
            if exact:
                keys = np.asarray([[float(x) for x in k] for k in exact.keys()], dtype=np.float64)
                vals = np.asarray([float(v) for v in exact.values()], dtype=np.float32)
                fmin = keys.min(axis=0)
                fmax = keys.max(axis=0)
            else:
                keys = np.empty((0, n_f), dtype=np.float64)
                vals = np.empty(0, dtype=np.float32)
                fmin = np.zeros(n_f, dtype=np.float64)
                fmax = np.zeros(n_f, dtype=np.float64)

            is_forest = 1 if isinstance(m, (RandomForestRegressor, DecisionTreeRegressor)) else 0
            if is_forest:
                ff = export_sklearn_forest(
                    m, feature_names=feats, feature_min=fmin, feature_max=fmax, exact_lookup=exact
                )
                to = ff["tree_offsets"] + cur_node
                n_trees = int(len(to) - 1)
                n_nodes = int(len(ff["children_left"]))
                # Drop trailing sentinel so tree_offsets stays flat per-tree start
                p_tree_offsets.append(to[:-1].astype(np.int32))
                p_c_left.append(ff["children_left"])
                p_c_right.append(ff["children_right"])
                p_feat.append(ff["feature"])
                p_thresh.append(ff["threshold"])
                p_val.append(ff["value"])
                p_fmin.append(ff["feature_min"])
                p_fmax.append(ff["feature_max"])
                ek_arr = ff["exact_kv_keys"]
                ev_arr = ff["exact_kv_values"]
                n_exact = int(len(ev_arr)) if ev_arr is not None else 0
                if n_exact > 0:
                    if n_exact > 1:
                        order = np.lexsort(ek_arr[:, ::-1].T)
                        ek_arr = np.ascontiguousarray(ek_arr[order])
                        ev_arr = np.ascontiguousarray(ev_arr[order])
                    p_ek.append(ek_arr.reshape(-1))
                    p_ev.append(ev_arr)
                slots = [bidx]
                # Mirror non-plan fallback when pl_idx == 0 and plan slot empty
                descriptors[bidx, sc_idx, tgt_idx] = [
                    1, 1, cur_tree_off, n_trees, cur_node, cur_fbound, n_f, cur_ek_f64, cur_ev, n_exact
                ]
                cur_tree_off += n_trees
                cur_node += n_nodes
                cur_fbound += n_f
                if n_exact > 0:
                    cur_ek_f64 += n_exact * n_f
                    cur_ev += n_exact
            else:
                if len(keys) > 1:
                    order = np.lexsort(keys[:, ::-1].T)
                    keys = np.ascontiguousarray(keys[order])
                    vals = np.ascontiguousarray(vals[order])
                n_exact = int(len(vals))
                if n_exact > 0:
                    p_ek.append(keys.reshape(-1))
                    p_ev.append(vals)
                descriptors[bidx, sc_idx, tgt_idx] = [
                    1, 0, 0, 0, 0, 0, n_f, cur_ek_f64, cur_ev, n_exact
                ]
                if n_exact > 0:
                    cur_ek_f64 += n_exact * n_f
                    cur_ev += n_exact
            attn_table_count += 1
        elif name.startswith("dsv4_operator__"):
            kc_model = getattr(m, "_frontier_kernel_count_model", None)
            _export_dsv4_model_table(
                builder,
                name,
                m,
                feats,
                kernel_count_model=kc_model,
                meta={
                    "export_forest": False,
                    "kind_group": "dsv4_operator",
                    "absent_coordinates": list(getattr(m, "_frontier_dsv4_absent_coordinates", ())),
                    "new_row_entries": list(getattr(m, "_frontier_dsv4_new_row_entries", ())),
                },
            )
            op_table_names.append(name)

    # Emit the 11 compact binary arrays for all 554 DSV4 attention models
    builder.add_array("dsv4_attn_packed.descriptors", descriptors, dtype=np.int64)
    builder.add_array("dsv4_attn_packed.tree_offsets", np.concatenate(p_tree_offsets) if p_tree_offsets else np.empty(0, dtype=np.int32), dtype=np.int32)
    builder.add_array("dsv4_attn_packed.children_left", np.concatenate(p_c_left) if p_c_left else np.empty(0, dtype=np.int32), dtype=np.int32)
    builder.add_array("dsv4_attn_packed.children_right", np.concatenate(p_c_right) if p_c_right else np.empty(0, dtype=np.int32), dtype=np.int32)
    builder.add_array("dsv4_attn_packed.feature", np.concatenate(p_feat) if p_feat else np.empty(0, dtype=np.int32), dtype=np.int32)
    builder.add_array("dsv4_attn_packed.threshold", np.concatenate(p_thresh) if p_thresh else np.empty(0, dtype=np.float32), dtype=np.float32)
    builder.add_array("dsv4_attn_packed.value", np.concatenate(p_val) if p_val else np.empty(0, dtype=np.float32), dtype=np.float32)
    builder.add_array("dsv4_attn_packed.feat_min", np.concatenate(p_fmin) if p_fmin else np.empty(0, dtype=np.float64), dtype=np.float64)
    builder.add_array("dsv4_attn_packed.feat_max", np.concatenate(p_fmax) if p_fmax else np.empty(0, dtype=np.float64), dtype=np.float64)
    builder.add_array("dsv4_attn_packed.exact_keys", np.concatenate(p_ek) if p_ek else np.empty(0, dtype=np.float64), dtype=np.float64)
    builder.add_array("dsv4_attn_packed.exact_values", np.concatenate(p_ev) if p_ev else np.empty(0, dtype=np.float32), dtype=np.float32)

    specs = [model_cfg.get_layer_attention_spec(i) for i in range(model_cfg.num_layers)]
    variant_counts = dict(Counter(s.variant_id for s in specs))
    layer_variants = [s.variant_id for s in specs]

    dev_spec = _DEVICE_SPECS.get(device, _DEVICE_SPECS["h200"])
    roofline_params = {
        "fp16_tflops": dev_spec["fp16_tflops"],
        "hbm_bw_gb_s": dev_spec["hbm_bw_gb_s"],
        "total_memory_gb": dev_spec["total_memory_gb"],
        "compute_efficiency": 0.55,
        "memory_efficiency": 0.65,
        "kernel_launch_ms": kernel_gap_ms.get("eager", 0.0005),
        "num_layers": int(model_cfg.num_layers),
        "hidden_size": int(model_cfg.embedding_dim),
        "num_q_heads": int(model_cfg.num_q_heads),
        "head_dim": int(model_cfg.head_dim),
        "num_experts": int(model_cfg.num_experts),
        "topk_experts": int(replica.router_topk),
        "topk_ids_bytes": 8,
        "moe_intermediate_size": int(getattr(model_cfg, "moe_intermediate_size", 2048)),
        "shared_expert_dim": int(getattr(model_cfg, "share_expert_dim", 2048)),
        "vocab_size": int(model_cfg.vocab_size),
        "sliding_window": int(getattr(model_cfg, "sliding_window", 128)),
        "index_topk": int(getattr(model_cfg, "index_topk", 512)),
        "tp": int(tp),
        "dp": int(dp),
        "ep": int(ep),
        "pp": int(pp),
        "weight_bytes": 1.0,
        "kv_bytes_per_token_per_layer": float(model_cfg.head_dim + 64),
    }

    manifest_extra: Dict[str, Any] = {
        **identity,
        "num_layers": int(model_cfg.num_layers),
        "layer_variants": layer_variants,
        "layer_archetypes": variant_counts,
        "multi_stream_gemm_token_threshold": multi_stream_threshold,
        "compress_ratios": {"csa": 4, "hca": 128, "uncompressed": 0},
        "sliding_window": int(getattr(model_cfg, "sliding_window", 128)),
        "index_topk": int(getattr(model_cfg, "index_topk", 512)),
        "hc_mult": int(getattr(model_cfg, "hc_mult", 4)),
        "hidden_size": int(model_cfg.embedding_dim),
        "vocab_size": int(model_cfg.vocab_size),
        "share_expert_dim": int(getattr(model_cfg, "share_expert_dim", 2048)),
        "num_experts": int(model_cfg.num_experts),
        "topk_experts": int(replica.router_topk),
        "topk_ids_bytes": 8,
        "kernel_gap_ms": kernel_gap_ms,
        "cc": cc_meta,
        "n_attn_tables": attn_table_count,
        "dsv4_attn_packed": True,
        "dsv4_op_tables": op_table_names,
        "roofline_params": roofline_params,
        "provenance_inputs": per_file_sha,
    }

    out = builder.write(
        output_path,
        flags=flags,
        provenance_sha256=prov_digest,
        manifest_extra=manifest_extra,
    )
    return {
        "output": str(out),
        "size_bytes": out.stat().st_size,
        "provenance_sha256": prov_digest.hex(),
        "n_attn_tables": attn_table_count,
        "n_op_tables": len(op_table_names),
        "layer_archetypes": variant_counts,
    }


def compile_standard_flut(
    *,
    frontier_root: Path,
    output_path: Path,
    vllm_version: str = "v0.10.2",
    model_name: str = "llama2_7b_dense_example",
    device: str = "h200",
    tp: int = 1,
    dp: int = 1,
    ep: int = 1,
    pp: int = 1,
    block_size: int = 16,
    max_num_batched_tokens: int = 4096,
    n_estimators: int = 64,
    max_depth: int = 16,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """Compile v0.10.2 dense or MoE H200 profiling tables into a .flut archive."""
    from frontier.config import BaseModelConfig

    prof_root = frontier_root / "data" / "profiling" / "vllm" / vllm_version
    comp_dir = prof_root / "compute" / device / model_name
    ovh_dir = prof_root / "other_overhead" / device / model_name
    linear_f = comp_dir / "linear_op_kernel_only.csv"
    attn_f = comp_dir / "attention_kernel_only.csv"
    moe_f = comp_dir / "moe_kernel_only.csv"
    gap_f = ovh_dir / "kernel_gap.csv"

    with _in_dir(frontier_root):
        model_cfg = BaseModelConfig.create_from_name(model_name)
    is_moe = bool(getattr(model_cfg, "is_moe", False))
    family = "moe" if is_moe else "dense"

    input_files: Dict[str, Path] = {"linear": linear_f, "attention": attn_f}
    if is_moe and moe_f.is_file():
        input_files["moe"] = moe_f
    if gap_f.is_file():
        input_files["kernel_gap"] = gap_f

    identity = {
        "model_name": model_name,
        "model_family": family,
        "device": device,
        "vllm_version": vllm_version,
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "pp": pp,
        "block_size": block_size,
    }
    prov_digest, per_file_sha = compute_provenance_sha256(input_files, identity)

    builder = FlutBuilder()
    flags = FLAG_HAS_ROOFLINE | (FLAG_HAS_MOE if is_moe else FLAG_HAS_DENSE)

    kernel_gap_ms = _extract_kernel_gap_ms(gap_f, tp)
    if kernel_gap_ms:
        flags |= FLAG_HAS_KERNEL_GAP

    # 1. Linear ops -> DENSE_1D arrays over 1..max_num_batched_tokens
    lin_df = pd.read_csv(linear_f, low_memory=False)
    lin_df = lin_df[lin_df["num_tensor_parallel_workers"] == tp].copy()
    if len(lin_df) == 0:
        raise ValueError(f"No linear_op rows for {model_name} at TP={tp} in {linear_f}")

    linear_ops: List[str] = []
    linear_bounds: Dict[str, List[float]] = {}
    token_grid = np.arange(1, max_num_batched_tokens + 1, dtype=np.float64)
    token_df = pd.DataFrame({"num_tokens": token_grid})
    lin_token_min = float(lin_df["num_tokens"].min())
    lin_token_max = float(lin_df["num_tokens"].max())

    for col in sorted(lin_df.columns):
        if not (col.startswith("time_stats.") and col.endswith(".median")):
            continue
        op_name = col.split(".")[1]
        sub = lin_df[["num_tokens", col]].dropna()
        if len(sub) == 0:
            continue
        rf = _fit_frontier_rf(
            op_name,
            sub,
            ["num_tokens"],
            col,
            num_estimators=(n_estimators,),
            max_depth=(max_depth,),
            n_jobs=n_jobs,
        )
        preds = np.asarray(rf.predict(token_df), dtype=np.float32)
        for (tok,), val in rf._frontier_exact_lookup.items():
            idx = int(round(tok)) - 1
            if 0 <= idx < len(preds) and abs(tok - round(tok)) < 1e-9:
                preds[idx] = float(val)
        builder.add_dense_1d(f"linear__{op_name}", preds, x_min=1, meta={"op": op_name})
        linear_ops.append(op_name)
        linear_bounds[op_name] = [float(sub["num_tokens"].min()), float(sub["num_tokens"].max())]

    # 2. Attention ops -> DENSE_1D (1D helpers) + FLAT_FOREST (prefill/decode)
    attn_df = pd.read_csv(attn_f, low_memory=False)
    attn_df = attn_df[attn_df["num_tensor_parallel_workers"] == tp].copy()
    if len(attn_df) == 0:
        raise ValueError(f"No attention rows for {model_name} at TP={tp} in {attn_f}")

    if "num_tokens" not in attn_df.columns and "total_tokens" in attn_df.columns:
        attn_df["num_tokens"] = attn_df["total_tokens"]
    if "kv_cache_size" in attn_df.columns:
        kv_col = "kv_cache_size"
    elif "max_kv_cache_size" in attn_df.columns:
        kv_col = "max_kv_cache_size"
    elif "total_kv_cache_size" in attn_df.columns:
        kv_col = "total_kv_cache_size"
    else:
        kv_col = None

    attn_ops: Dict[str, List[str]] = {}
    for op_name, feat_cols in [
        ("attn_input_reshape", ["num_tokens"]),
        ("attn_kv_cache_save", ["num_tokens"]),
        ("attn_prefill", [c for c in ["num_tokens", "batch_size", kv_col] if c and c in attn_df.columns]),
        ("attn_decode", [c for c in ["num_tokens", "batch_size", kv_col] if c and c in attn_df.columns]),
    ]:
        tcol = f"time_stats.{op_name}.median"
        if tcol not in attn_df.columns:
            continue
        sub = attn_df[feat_cols + [tcol]].dropna()
        if len(sub) == 0:
            continue
        if op_name == "attn_prefill" and "is_prefill" in attn_df.columns:
            pref = attn_df[attn_df["is_prefill"] == True][feat_cols + [tcol]].dropna()  # noqa: E712
            if len(pref) > 0:
                sub = pref
        elif op_name == "attn_decode" and "is_prefill" in attn_df.columns:
            dec = attn_df[attn_df["is_prefill"] == False][feat_cols + [tcol]].dropna()  # noqa: E712
            if len(dec) > 0:
                sub = dec
        if len(feat_cols) == 1 and feat_cols[0] == "num_tokens":
            rf = _fit_frontier_rf(
                op_name, sub, feat_cols, tcol,
                num_estimators=(n_estimators,), max_depth=(max_depth,), n_jobs=n_jobs,
            )
            preds = np.asarray(rf.predict(token_df), dtype=np.float32)
            for (tok,), val in rf._frontier_exact_lookup.items():
                idx = int(round(tok)) - 1
                if 0 <= idx < len(preds) and abs(tok - round(tok)) < 1e-9:
                    preds[idx] = float(val)
            builder.add_dense_1d(f"attn__{op_name}", preds, x_min=1, meta={"op": op_name, "features": feat_cols})
        else:
            rf = _fit_frontier_rf(
                op_name, sub, feat_cols, tcol,
                num_estimators=(n_estimators,), max_depth=(max_depth,), n_jobs=n_jobs,
            )
            fmin = [float(sub[c].min()) for c in feat_cols]
            fmax = [float(sub[c].max()) for c in feat_cols]
            ff = export_sklearn_forest(
                rf,
                feature_names=feat_cols,
                feature_min=fmin,
                feature_max=fmax,
                exact_lookup=rf._frontier_exact_lookup,
            )
            builder.add_flat_forest(f"attn__{op_name}", **ff, meta={"op": op_name})
        attn_ops[op_name] = feat_cols

    # 3. MoE ops -> DENSE_1D (gating/shuffling) + FLAT_FOREST (grouped_gemm)
    moe_ops: Dict[str, List[str]] = {}
    if is_moe and moe_f.is_file():
        moe_df = pd.read_csv(moe_f, low_memory=False)
        if "expert_parallel_size" in moe_df.columns:
            sub_ep = moe_df[moe_df["expert_parallel_size"] == ep]
            if len(sub_ep) > 0:
                moe_df = sub_ep
        moe_tp_target = 1 if (moe_df["num_tensor_parallel_workers"] == 1).any() else tp
        moe_df = moe_df[moe_df["num_tensor_parallel_workers"] == moe_tp_target].copy()

        for op_name in ("moe_gating_linear", "moe_gating_routing_topk", "moe_shuffling", "moe_grouped_gemm"):
            tcol = f"time_stats.{op_name}.median"
            if tcol not in moe_df.columns:
                continue
            if op_name == "moe_grouped_gemm":
                feat_cols = [c for c in ["num_tokens", "total_routed_tokens", "num_experts_per_device"] if c in moe_df.columns]
            else:
                feat_cols = ["num_tokens"]
            sub = moe_df[feat_cols + [tcol]].dropna()
            if len(sub) == 0:
                continue
            rf = _fit_frontier_rf(
                op_name, sub, feat_cols, tcol,
                num_estimators=(n_estimators,), max_depth=(max_depth,), n_jobs=n_jobs,
            )
            if len(feat_cols) == 1 and feat_cols[0] == "num_tokens":
                preds = np.asarray(rf.predict(token_df), dtype=np.float32)
                for (tok,), val in rf._frontier_exact_lookup.items():
                    idx = int(round(tok)) - 1
                    if 0 <= idx < len(preds) and abs(tok - round(tok)) < 1e-9:
                        preds[idx] = float(val)
                builder.add_dense_1d(f"moe__{op_name}", preds, x_min=1, meta={"op": op_name})
            else:
                fmin = [float(sub[c].min()) for c in feat_cols]
                fmax = [float(sub[c].max()) for c in feat_cols]
                ff = export_sklearn_forest(
                    rf,
                    feature_names=feat_cols,
                    feature_min=fmin,
                    feature_max=fmax,
                    exact_lookup=rf._frontier_exact_lookup,
                )
                builder.add_flat_forest(f"moe__{op_name}", **ff, meta={"op": op_name})
            moe_ops[op_name] = feat_cols

    dev_spec = _DEVICE_SPECS.get(device, _DEVICE_SPECS["h200"])
    roofline_params = {
        "fp16_tflops": dev_spec["fp16_tflops"],
        "hbm_bw_gb_s": dev_spec["hbm_bw_gb_s"],
        "total_memory_gb": dev_spec["total_memory_gb"],
        "compute_efficiency": 0.55,
        "memory_efficiency": 0.65,
        "kernel_launch_ms": kernel_gap_ms.get("eager", 0.0005),
        "num_layers": int(model_cfg.num_layers),
        "hidden_size": int(model_cfg.embedding_dim),
        "intermediate_size": int(getattr(model_cfg, "mlp_hidden_dim", None) or (getattr(model_cfg, "embedding_dim", 4096) * 4)),
        "num_q_heads": int(model_cfg.num_q_heads),
        "num_kv_heads": int(getattr(model_cfg, "num_kv_heads", None) or model_cfg.num_q_heads),
        "head_dim": int(getattr(model_cfg, "head_dim", None) or (model_cfg.embedding_dim // model_cfg.num_q_heads)),
        "num_experts": int(getattr(model_cfg, "num_experts", 0) or 0),
        "topk_experts": int(getattr(model_cfg, "num_experts_per_tok", 0) or 0),
        "vocab_size": int(getattr(model_cfg, "vocab_size", 32000)),
        "tp": int(tp),
        "dp": int(dp),
        "ep": int(ep),
        "pp": int(pp),
        "weight_bytes": 2.0,
        "kv_bytes_per_token_per_layer": float(
            2 * getattr(model_cfg, "num_kv_heads", model_cfg.num_q_heads)
            * (getattr(model_cfg, "head_dim", None) or (model_cfg.embedding_dim // model_cfg.num_q_heads)) * 2
        ),
    }

    manifest_extra: Dict[str, Any] = {
        **identity,
        "num_layers": int(model_cfg.num_layers),
        "layer_archetypes": {family: int(model_cfg.num_layers)},
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "linear_ops": linear_ops,
        "linear_bounds": linear_bounds,
        "linear_token_bounds": [lin_token_min, lin_token_max],
        "attn_ops": attn_ops,
        "moe_ops": moe_ops,
        "kernel_gap_ms": kernel_gap_ms,
        "roofline_params": roofline_params,
        "provenance_inputs": per_file_sha,
    }

    out = builder.write(
        output_path,
        flags=flags,
        provenance_sha256=prov_digest,
        manifest_extra=manifest_extra,
    )
    return {
        "output": str(out),
        "size_bytes": out.stat().st_size,
        "provenance_sha256": prov_digest.hex(),
        "linear_ops": linear_ops,
        "attn_ops": list(attn_ops.keys()),
        "moe_ops": list(moe_ops.keys()),
        "layer_archetypes": {family: int(model_cfg.num_layers)},
    }

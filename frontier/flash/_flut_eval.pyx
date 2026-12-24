# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""Pure-C/Cython zero-allocation evaluators over mmap-backed .flut arrays.

Compiled with -O3 -march=native -fno-math-errno (NO -ffast-math so IEEE-754
NaN/Inf checks and sklearn float32 split thresholds match bit-for-bit).
"""

from libc.math cimport exp, log, isfinite
from libc.stdint cimport int32_t, int64_t, uintptr_t
from libc.stdlib cimport calloc, free
import numpy as np


# =============================================================================
# Core table primitives (nogil, raw const pointers straight into mmap)
# =============================================================================

cdef struct Dense1DView:
    const float* values
    const float* kernel_counts
    int32_t x_min
    int32_t length
    int32_t has_kc


cdef struct ExactKVView:
    const double* keys
    const float* values
    const float* kernel_counts
    int32_t n_rows
    int32_t n_features
    int32_t has_kc


cdef struct FlatForestView:
    const int32_t* tree_offsets
    const int32_t* children_left
    const int32_t* children_right
    const int32_t* feature
    const float* threshold
    const float* value
    const double* feat_min
    const double* feat_max
    const double* exact_keys
    const float* exact_values
    int32_t n_trees
    int32_t n_features
    int32_t n_exact


cdef struct CCCurveView:
    const int64_t* sizes
    const double* times_us
    int32_t length


cdef inline double c_eval_dense_1d(const Dense1DView* t, int32_t x, int32_t* oop) nogil:
    cdef int32_t idx = x - t.x_min
    if t.values == NULL or idx < 0 or idx >= t.length:
        oop[0] = 1
        return 0.0
    return <double>t.values[idx]


cdef inline double c_eval_dense_1d_kc(const Dense1DView* t, int32_t x) nogil:
    cdef int32_t idx = x - t.x_min
    if t.has_kc == 0 or t.kernel_counts == NULL or idx < 0 or idx >= t.length:
        return 0.0
    return <double>t.kernel_counts[idx]


cdef inline int c_compare_row(const double* row, const double* query, int32_t d) nogil:
    cdef int32_t j
    for j in range(d):
        if row[j] < query[j]:
            return -1
        if row[j] > query[j]:
            return 1
    return 0


cdef inline int32_t c_find_exact_row(
    const double* keys, int32_t n_rows, int32_t d, const double* query
) nogil:
    cdef int32_t lo = 0
    cdef int32_t hi = n_rows - 1
    cdef int32_t mid, cmp
    while lo <= hi:
        mid = lo + ((hi - lo) >> 1)
        cmp = c_compare_row(keys + (<int64_t>mid * d), query, d)
        if cmp == 0:
            return mid
        if cmp < 0:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


cdef inline double c_eval_exact_kv(
    const ExactKVView* t, const double* query, double* out_kc, int32_t* found
) nogil:
    cdef int32_t idx
    if t.n_rows <= 0 or t.keys == NULL:
        found[0] = 0
        out_kc[0] = 0.0
        return 0.0
    idx = c_find_exact_row(t.keys, t.n_rows, t.n_features, query)
    if idx < 0:
        found[0] = 0
        out_kc[0] = 0.0
        return 0.0
    found[0] = 1
    if t.has_kc and t.kernel_counts != NULL:
        out_kc[0] = <double>t.kernel_counts[idx]
    else:
        out_kc[0] = 0.0
    return <double>t.values[idx]


cdef inline double c_eval_flat_forest(
    const FlatForestView* t, const double* query, int32_t* oop
) nogil:
    cdef int32_t j, ti, base, node, feat_idx, left, idx
    cdef double acc = 0.0
    cdef float x_f32[16]

    if t.n_trees <= 0:
        oop[0] = 1
        return 0.0

    # Check exact KV overlay first (matches Frontier _frontier_exact_lookup)
    if t.n_exact > 0 and t.exact_keys != NULL:
        idx = c_find_exact_row(t.exact_keys, t.n_exact, t.n_features, query)
        if idx >= 0:
            return <double>t.exact_values[idx]

    # Bounds check against training min/max
    for j in range(t.n_features):
        if query[j] < t.feat_min[j] or query[j] > t.feat_max[j]:
            oop[0] = 1
        x_f32[j] = <float>query[j]

    # Branch-tight tree walk casting query features to float32 (exact sklearn parity)
    for ti in range(t.n_trees):
        base = t.tree_offsets[ti]
        node = 0
        while True:
            left = t.children_left[base + node]
            if left == -1:
                acc += <double>t.value[base + node]
                break
            feat_idx = t.feature[base + node]
            if x_f32[feat_idx] <= t.threshold[base + node]:
                node = left
            else:
                node = t.children_right[base + node]
    return acc / <double>t.n_trees


cdef inline double c_eval_cc_curve_ms(
    const CCCurveView* c, int64_t size_bytes, int32_t* oop
) nogil:
    cdef int32_t lo = 0
    cdef int32_t hi = c.length - 1
    cdef int32_t mid
    cdef double w, low_us, high_us, lower, upper
    if c.length <= 0 or c.sizes == NULL:
        oop[0] = 1
        return 0.0
    if size_bytes < c.sizes[0] or size_bytes > c.sizes[c.length - 1]:
        oop[0] = 1
        return 0.0
    while lo < hi:
        mid = lo + ((hi - lo) >> 1)
        if c.sizes[mid] < size_bytes:
            lo = mid + 1
        else:
            hi = mid
    if c.sizes[lo] == size_bytes:
        return c.times_us[lo] * 1e-3
    lower = <double>c.sizes[lo - 1]
    upper = <double>c.sizes[lo]
    low_us = c.times_us[lo - 1]
    high_us = c.times_us[lo]
    w = log(<double>size_bytes / lower) / log(upper / lower)
    return exp(log(low_us) + w * log(high_us / low_us)) * 1e-3


# =============================================================================
# Analytical Roofline fallback (monotonic outside_profile penalty envelope)
# =============================================================================

cdef inline double c_roofline_step_ms(
    double total_tokens,
    double total_kv_tokens,
    double num_layers,
    double hidden_size,
    double inter_size,
    double num_q_heads,
    double head_dim,
    double num_experts,
    double topk_experts,
    double tp,
    double ep,
    double fp16_tflops,
    double hbm_bw_gb_s,
    double weight_bytes,
    double kv_bytes_per_tok_per_layer,
    double compute_eff,
    double mem_eff,
    double launch_ms,
) nogil:
    cdef double eff_flops = fp16_tflops * 1e12 * compute_eff
    cdef double eff_bw = hbm_bw_gb_s * 1e9 * mem_eff
    cdef double q_dim = num_q_heads * head_dim
    cdef double active_params_per_layer
    cdef double attn_flops, ffn_flops, flops_per_layer, bytes_per_layer
    cdef double t_comp_s, t_mem_s, layer_ms
    if total_tokens <= 0.0:
        return 0.0
    if num_experts > 0.0 and topk_experts > 0.0:
        ffn_flops = 6.0 * total_tokens * hidden_size * inter_size * topk_experts / (tp if tp > 0.0 else 1.0)
        active_params_per_layer = (
            4.0 * hidden_size * hidden_size / (tp if tp > 0.0 else 1.0)
            + 3.0 * hidden_size * inter_size * (num_experts / (ep if ep > 0.0 else 1.0))
        )
    else:
        ffn_flops = 6.0 * total_tokens * hidden_size * inter_size / (tp if tp > 0.0 else 1.0)
        active_params_per_layer = (
            4.0 * hidden_size * hidden_size + 3.0 * hidden_size * inter_size
        ) / (tp if tp > 0.0 else 1.0)
    attn_flops = 4.0 * total_tokens * (total_kv_tokens / (tp if tp > 0.0 else 1.0)) * head_dim / (num_q_heads if num_q_heads > 0.0 else 1.0) * (num_q_heads / (tp if tp > 0.0 else 1.0))
    if attn_flops < 0.0:
        attn_flops = 0.0
    flops_per_layer = (8.0 * total_tokens * hidden_size * hidden_size / (tp if tp > 0.0 else 1.0)) + ffn_flops + attn_flops
    bytes_per_layer = active_params_per_layer * weight_bytes + total_kv_tokens * kv_bytes_per_tok_per_layer / (tp if tp > 0.0 else 1.0)
    t_comp_s = flops_per_layer / eff_flops
    t_mem_s = bytes_per_layer / eff_bw
    layer_ms = (t_comp_s if t_comp_s > t_mem_s else t_mem_s) * 1e3 + 6.0 * launch_ms
    return num_layers * layer_ms


# =============================================================================
# Closed-form DeepSeek-V4 feature math (mirrors dsv4_features.py exactly)
# =============================================================================

cdef inline int64_t c_floor_sum(int64_t n, int64_t ratio) nogil:
    cdef int64_t m = n // ratio
    return ratio * m * (m - 1) // 2 + m * (n - ratio * m + 1)


cdef inline int64_t c_clipped_floor_sum(int64_t n, int64_t ratio, int64_t topk) nogil:
    cdef int64_t boundary = ratio * topk
    cdef int64_t clamped = n if n < boundary else boundary
    cdef int64_t tail = n - boundary
    if tail < 0:
        tail = 0
    return c_floor_sum(clamped, ratio) + tail * topk


cdef inline int64_t c_swa_sum(int64_t n, int64_t window) nogil:
    cdef int64_t unclipped = n if n < window else window
    cdef int64_t tail = n - window
    if tail < 0:
        tail = 0
    return unclipped * (unclipped + 1) // 2 + tail * window


cdef inline double c_max2(double a, double b) nogil:
    return a if a >= b else b


cdef inline double c_max3(double a, double b, double c) nogil:
    cdef double m = a if a >= b else b
    return m if m >= c else c


# =============================================================================
# Helpers to bind NumPy read-only mmap views into C structs
# =============================================================================

cdef inline const int32_t* _ptr_i32(object arr):
    if arr is None or arr.size == 0:
        return NULL
    return <const int32_t*><uintptr_t>arr.ctypes.data

cdef inline const int64_t* _ptr_i64(object arr):
    if arr is None or arr.size == 0:
        return NULL
    return <const int64_t*><uintptr_t>arr.ctypes.data

cdef inline const float* _ptr_f32(object arr):
    if arr is None or arr.size == 0:
        return NULL
    return <const float*><uintptr_t>arr.ctypes.data

cdef inline const double* _ptr_f64(object arr):
    if arr is None or arr.size == 0:
        return NULL
    return <const double*><uintptr_t>arr.ctypes.data


cdef void _bind_dense_1d(Dense1DView* dst, object archive, dict tbl):
    if tbl is None:
        dst.values = NULL
        dst.kernel_counts = NULL
        dst.x_min = 0
        dst.length = 0
        dst.has_kc = 0
        return
    vals = archive.array(tbl["values"])
    dst.values = _ptr_f32(vals)
    dst.x_min = int(tbl["x_min"])
    dst.length = int(vals.shape[0])
    if "kernel_counts" in tbl:
        dst.kernel_counts = _ptr_f32(archive.array(tbl["kernel_counts"]))
        dst.has_kc = 1
    else:
        dst.kernel_counts = NULL
        dst.has_kc = 0


cdef void _bind_exact_kv(ExactKVView* dst, object archive, dict tbl):
    if tbl is None:
        dst.keys = NULL
        dst.values = NULL
        dst.kernel_counts = NULL
        dst.n_rows = 0
        dst.n_features = 0
        dst.has_kc = 0
        return
    keys = archive.array(tbl["keys"])
    vals = archive.array(tbl["values"])
    dst.keys = _ptr_f64(keys)
    dst.values = _ptr_f32(vals)
    dst.n_rows = int(tbl["n_rows"])
    dst.n_features = int(tbl["n_features"])
    if "kernel_counts" in tbl:
        dst.kernel_counts = _ptr_f32(archive.array(tbl["kernel_counts"]))
        dst.has_kc = 1
    else:
        dst.kernel_counts = NULL
        dst.has_kc = 0


cdef void _bind_flat_forest(FlatForestView* dst, object archive, dict tbl):
    if tbl is None:
        dst.tree_offsets = NULL
        dst.n_trees = 0
        dst.n_features = 0
        dst.n_exact = 0
        return
    dst.tree_offsets = _ptr_i32(archive.array(tbl["tree_offsets"]))
    dst.children_left = _ptr_i32(archive.array(tbl["children_left"]))
    dst.children_right = _ptr_i32(archive.array(tbl["children_right"]))
    dst.feature = _ptr_i32(archive.array(tbl["feature"]))
    dst.threshold = _ptr_f32(archive.array(tbl["threshold"]))
    dst.value = _ptr_f32(archive.array(tbl["value"]))
    dst.feat_min = _ptr_f64(archive.array(tbl["feature_min"]))
    dst.feat_max = _ptr_f64(archive.array(tbl["feature_max"]))
    dst.n_trees = int(tbl["n_trees"])
    dst.n_features = int(tbl["n_features"])
    if "exact_keys" in tbl and "exact_values" in tbl:
        ek = archive.array(tbl["exact_keys"])
        ev = archive.array(tbl["exact_values"])
        dst.exact_keys = _ptr_f64(ek)
        dst.exact_values = _ptr_f32(ev)
        dst.n_exact = int(ev.shape[0])
    else:
        dst.exact_keys = NULL
        dst.exact_values = NULL
        dst.n_exact = 0


cdef void _bind_cc_curve(CCCurveView* dst, object archive, dict tbl):
    if tbl is None:
        dst.sizes = NULL
        dst.times_us = NULL
        dst.length = 0
        return
    s = archive.array(tbl["sizes"])
    t = archive.array(tbl["times_us"])
    dst.sizes = _ptr_i64(s)
    dst.times_us = _ptr_f64(t)
    dst.length = int(s.shape[0])


# =============================================================================
# Direct Python-callable flat primitives (for unit tests & verification)
# =============================================================================

def eval_forest_batch(
    tree_offsets, children_left, children_right, feature, threshold, value,
    feature_min, feature_max, queries,
    exact_keys=None, exact_values=None,
):
    """Evaluate a flat forest over a 2D float64 array of queries."""
    cdef FlatForestView view
    cdef int32_t n_q = queries.shape[0]
    cdef int32_t d = queries.shape[1]
    cdef int32_t i, oop = 0
    cdef const double* qptr = _ptr_f64(queries)
    out = np.empty(n_q, dtype=np.float64)
    cdef double* optr = <double*><uintptr_t>out.ctypes.data

    view.tree_offsets = _ptr_i32(tree_offsets)
    view.children_left = _ptr_i32(children_left)
    view.children_right = _ptr_i32(children_right)
    view.feature = _ptr_i32(feature)
    view.threshold = _ptr_f32(threshold)
    view.value = _ptr_f32(value)
    view.feat_min = _ptr_f64(feature_min)
    view.feat_max = _ptr_f64(feature_max)
    view.n_trees = int(tree_offsets.shape[0] - 1)
    view.n_features = d
    if exact_keys is not None and exact_values is not None and exact_values.size > 0:
        view.exact_keys = _ptr_f64(exact_keys)
        view.exact_values = _ptr_f32(exact_values)
        view.n_exact = int(exact_values.shape[0])
    else:
        view.exact_keys = NULL
        view.exact_values = NULL
        view.n_exact = 0

    for i in range(n_q):
        optr[i] = c_eval_flat_forest(&view, qptr + (<int64_t>i * d), &oop)
    return out, bool(oop)


# =============================================================================
# Compiled Standard (Dense & MoE v0.10.2) Step Evaluator
# =============================================================================

cdef class CompiledStandardEvaluator:
    cdef list _refs  # keeps mmap-backed numpy arrays alive
    cdef Dense1DView* _linear_tables
    cdef int32_t _n_linear
    cdef Dense1DView _attn_reshape
    cdef Dense1DView _attn_kv_save
    cdef FlatForestView _attn_prefill
    cdef FlatForestView _attn_decode
    cdef int32_t _has_attn_reshape
    cdef int32_t _has_attn_kv_save
    cdef int32_t _has_attn_prefill
    cdef int32_t _has_attn_decode
    cdef int32_t _attn_prefill_nfeat
    cdef int32_t _attn_decode_nfeat
    cdef Dense1DView _moe_gate_lin
    cdef Dense1DView _moe_gate_topk
    cdef Dense1DView _moe_shuffle
    cdef FlatForestView _moe_grouped
    cdef int32_t _has_moe_gate_lin
    cdef int32_t _has_moe_gate_topk
    cdef int32_t _has_moe_shuffle
    cdef int32_t _has_moe_grouped
    cdef int32_t _moe_grouped_nfeat
    cdef int32_t _is_moe
    cdef int32_t _num_layers
    cdef double _lin_tok_min
    cdef double _lin_tok_max
    cdef double _gap_graph_ms
    cdef double _gap_eager_ms
    cdef double _rf_fp16_tflops
    cdef double _rf_hbm_bw
    cdef double _rf_comp_eff
    cdef double _rf_mem_eff
    cdef double _rf_launch_ms
    cdef double _rf_hidden
    cdef double _rf_inter
    cdef double _rf_q_heads
    cdef double _rf_head_dim
    cdef double _rf_num_experts
    cdef double _rf_topk
    cdef double _rf_tp
    cdef double _rf_ep
    cdef double _rf_wbytes
    cdef double _rf_kv_bytes
    cdef double _emb_present
    cdef Dense1DView _emb_table

    def __cinit__(self):
        self._refs = []
        self._linear_tables = NULL
        self._n_linear = 0

    def __dealloc__(self):
        if self._linear_tables != NULL:
            free(self._linear_tables)
            self._linear_tables = NULL

    def bind(self, object archive):
        cdef dict m = archive.manifest
        cdef dict tables = archive.tables
        cdef dict gap = m.get("kernel_gap_ms", {})
        cdef dict rf = m.get("roofline_params", {})
        cdef list lin_ops = [op for op in m.get("linear_ops", []) if op != "emb"]
        cdef int32_t i
        self._refs.append(archive)
        self._is_moe = 1 if m.get("model_family") == "moe" else 0
        self._num_layers = int(m["num_layers"])
        bounds = m.get("linear_token_bounds", [1.0, 4096.0])
        self._lin_tok_min = float(bounds[0])
        self._lin_tok_max = float(bounds[1])

        self._n_linear = len(lin_ops)
        self._linear_tables = <Dense1DView*>calloc(max(1, self._n_linear), sizeof(Dense1DView))
        for i in range(self._n_linear):
            _bind_dense_1d(&self._linear_tables[i], archive, tables.get(f"linear__{lin_ops[i]}"))

        if "linear__emb" in tables:
            _bind_dense_1d(&self._emb_table, archive, tables["linear__emb"])
            self._emb_present = 1.0
        else:
            self._emb_present = 0.0

        t_r = tables.get("attn__attn_input_reshape")
        self._has_attn_reshape = 1 if t_r is not None else 0
        _bind_dense_1d(&self._attn_reshape, archive, t_r)

        t_s = tables.get("attn__attn_kv_cache_save")
        self._has_attn_kv_save = 1 if t_s is not None else 0
        _bind_dense_1d(&self._attn_kv_save, archive, t_s)

        t_p = tables.get("attn__attn_prefill")
        self._has_attn_prefill = 1 if t_p is not None else 0
        _bind_flat_forest(&self._attn_prefill, archive, t_p)
        self._attn_prefill_nfeat = int(t_p["n_features"]) if t_p is not None else 0

        t_d = tables.get("attn__attn_decode")
        self._has_attn_decode = 1 if t_d is not None else 0
        _bind_flat_forest(&self._attn_decode, archive, t_d)
        self._attn_decode_nfeat = int(t_d["n_features"]) if t_d is not None else 0

        t_mg = tables.get("moe__moe_gating_linear")
        self._has_moe_gate_lin = 1 if t_mg is not None else 0
        _bind_dense_1d(&self._moe_gate_lin, archive, t_mg)

        t_mt = tables.get("moe__moe_gating_routing_topk")
        self._has_moe_gate_topk = 1 if t_mt is not None else 0
        _bind_dense_1d(&self._moe_gate_topk, archive, t_mt)

        t_ms = tables.get("moe__moe_shuffling")
        self._has_moe_shuffle = 1 if t_ms is not None else 0
        _bind_dense_1d(&self._moe_shuffle, archive, t_ms)

        t_mm = tables.get("moe__moe_grouped_gemm")
        self._has_moe_grouped = 1 if t_mm is not None else 0
        _bind_flat_forest(&self._moe_grouped, archive, t_mm)
        self._moe_grouped_nfeat = int(t_mm["n_features"]) if t_mm is not None else 0

        self._gap_graph_ms = float(gap.get("cuda_graph", 0.0))
        self._gap_eager_ms = float(gap.get("eager", 0.0))

        self._rf_fp16_tflops = float(rf.get("fp16_tflops", 1979.0))
        self._rf_hbm_bw = float(rf.get("hbm_bw_gb_s", 4800.0))
        self._rf_comp_eff = float(rf.get("compute_efficiency", 0.55))
        self._rf_mem_eff = float(rf.get("memory_efficiency", 0.65))
        self._rf_launch_ms = float(rf.get("kernel_launch_ms", 0.0005))
        self._rf_hidden = float(rf.get("hidden_size", 4096.0))
        self._rf_inter = float(rf.get("intermediate_size", 11008.0))
        self._rf_q_heads = float(rf.get("num_q_heads", 32.0))
        self._rf_head_dim = float(rf.get("head_dim", 128.0))
        self._rf_num_experts = float(rf.get("num_experts", 0.0))
        self._rf_topk = float(rf.get("topk_experts", 0.0))
        self._rf_tp = float(rf.get("tp", 1.0))
        self._rf_ep = float(rf.get("ep", 1.0))
        self._rf_wbytes = float(rf.get("weight_bytes", 2.0))
        self._rf_kv_bytes = float(rf.get("kv_bytes_per_token_per_layer", 0.0))

    cpdef tuple predict_step(
        self,
        int32_t num_tokens,
        int32_t batch_size,
        int32_t kv_cache_size,
        int32_t is_prefill,
        int32_t cuda_graph,
        double total_routed_tokens,
        double num_experts_per_device,
    ):
        """Return (gpu_step_ms, comm_ms, kv_transfer_ms, out_of_profile)."""
        cdef int32_t i, oop = 0
        cdef double layer_ms = 0.0
        cdef double emb_ms = 0.0
        cdef double q[4]
        cdef double gap_ms = self._gap_graph_ms if cuda_graph else self._gap_eager_ms
        cdef double step_ms

        if <double>num_tokens < self._lin_tok_min or <double>num_tokens > self._lin_tok_max:
            oop = 1
        else:
            for i in range(self._n_linear):
                layer_ms += c_eval_dense_1d(&self._linear_tables[i], num_tokens, &oop)
            if self._emb_present > 0.0:
                emb_ms = c_eval_dense_1d(&self._emb_table, num_tokens, &oop)

            if self._has_attn_reshape:
                layer_ms += c_eval_dense_1d(&self._attn_reshape, num_tokens, &oop)
            if self._has_attn_kv_save:
                layer_ms += c_eval_dense_1d(&self._attn_kv_save, num_tokens, &oop)

            if is_prefill and self._has_attn_prefill:
                q[0] = <double>num_tokens
                q[1] = <double>batch_size
                q[2] = <double>kv_cache_size
                layer_ms += c_eval_flat_forest(&self._attn_prefill, q, &oop)
            elif (not is_prefill) and self._has_attn_decode:
                # Padding slots have kv_len=0 and do not attend to KV cache;
                # price attn_decode at the unpadded active decode batch size.
                q[0] = <double>batch_size
                q[1] = <double>batch_size
                q[2] = <double>kv_cache_size
                layer_ms += c_eval_flat_forest(&self._attn_decode, q, &oop)

            if self._is_moe:
                if self._has_moe_gate_lin:
                    layer_ms += c_eval_dense_1d(&self._moe_gate_lin, num_tokens, &oop)
                if self._has_moe_gate_topk:
                    layer_ms += c_eval_dense_1d(&self._moe_gate_topk, num_tokens, &oop)
                if self._has_moe_shuffle:
                    layer_ms += c_eval_dense_1d(&self._moe_shuffle, num_tokens, &oop)
                if self._has_moe_grouped:
                    q[0] = <double>num_tokens
                    q[1] = total_routed_tokens
                    q[2] = num_experts_per_device
                    layer_ms += c_eval_flat_forest(&self._moe_grouped, q, &oop)

        if oop:
            step_ms = c_roofline_step_ms(
                <double>num_tokens,
                <double>kv_cache_size * <double>batch_size if kv_cache_size > 0 else <double>num_tokens,
                <double>self._num_layers,
                self._rf_hidden,
                self._rf_inter,
                self._rf_q_heads,
                self._rf_head_dim,
                self._rf_num_experts,
                self._rf_topk,
                self._rf_tp,
                self._rf_ep,
                self._rf_fp16_tflops,
                self._rf_hbm_bw,
                self._rf_wbytes,
                self._rf_kv_bytes,
                self._rf_comp_eff,
                self._rf_mem_eff,
                self._rf_launch_ms,
            )
            return (step_ms, 0.0, 0.0, 1)

        step_ms = <double>self._num_layers * (layer_ms + (<double>self._n_linear * gap_ms)) + emb_ms
        return (step_ms, 0.0, 0.0, 0)


# =============================================================================
# Compiled DeepSeek-V4-Flash (v0.28.0 H200) Archetype-Vectorized Evaluator
# =============================================================================

# Variant IDs: 0 = uncompressed, 1 = csa, 2 = hca
# Mode IDs:    0 = FULL, 1 = PIECEWISE, 2 = NONE
# Phase IDs:   0 = decode, 1 = first_tail, 2 = prefill, 3 = dummy

cdef int32_t MAX_DSV4_SCOPES = 24


cdef struct DSV4ScopePair:
    ExactKVView cost_tbl
    ExactKVView gap_tbl
    FlatForestView cost_rf
    FlatForestView gap_rf
    int32_t has_cost
    int32_t has_gap
    int32_t is_forest


cdef struct DSV4PhaseBucket:
    # Indexed by scope_id (0..21)
    DSV4ScopePair scopes[24]


cdef struct DSV4OpView:
    ExactKVView tbl
    int32_t present


cdef class CompiledDSV4Evaluator:
    """Zero-allocation Cython evaluator for DeepSeek-V4-Flash (43 layers, 3 archetypes)."""

    cdef list _refs
    # [variant 0..2][mode 0..2][phase 0..3][plan 0..1] = 72 buckets
    cdef DSV4PhaseBucket* _buckets
    cdef DSV4OpView _ops[24]
    cdef CCCurveView _cc_curves[12]
    cdef int32_t _cc_present[12]
    cdef double _gap_ms[4]  # 0=cuda_graph, 1=cuda_graph_piecewise, 2=eager, 3=eager_preparation
    cdef int32_t _multi_stream_thr
    cdef int32_t _sliding_window
    cdef int32_t _index_topk
    cdef int32_t _n_uncompressed
    cdef int32_t _n_csa
    cdef int32_t _n_hca
    cdef int32_t _tp
    cdef int32_t _dp
    cdef int32_t _ep
    cdef int32_t _hidden_size
    cdef int32_t _vocab_size
    cdef int32_t _num_experts
    cdef int32_t _topk_experts
    cdef int32_t _hc_mult
    cdef int32_t _topk_ids_bytes
    cdef double _rf_fp16_tflops
    cdef double _rf_hbm_bw
    cdef double _rf_comp_eff
    cdef double _rf_mem_eff
    cdef double _rf_launch_ms
    cdef double _rf_inter
    cdef double _rf_q_heads
    cdef double _rf_head_dim
    cdef double _rf_wbytes
    cdef double _rf_kv_bytes
    cdef dict _exact_sp_us

    def __cinit__(self):
        self._refs = []
        self._buckets = <DSV4PhaseBucket*>calloc(72, sizeof(DSV4PhaseBucket))

    def __dealloc__(self):
        if self._buckets != NULL:
            free(self._buckets)
            self._buckets = NULL

    def bind(self, object archive):
        cdef dict m = archive.manifest
        cdef dict tables = archive.tables
        cdef dict gap = m.get("kernel_gap_ms", {})
        cdef dict arch = m.get("layer_archetypes", {})
        cdef dict rf = m.get("roofline_params", {})
        cdef int32_t v, md, ph, pl, sc, bidx, i
        cdef str vname, mname, phname, sname, key_c, key_g

        self._refs.append(archive)
        self._multi_stream_thr = int(m.get("multi_stream_gemm_token_threshold", 1024))
        self._sliding_window = int(m.get("sliding_window", 128))
        self._index_topk = int(m.get("index_topk", 512))
        self._n_uncompressed = int(arch.get("uncompressed", 2))
        self._n_csa = int(arch.get("csa", 21))
        self._n_hca = int(arch.get("hca", 20))
        self._tp = int(m.get("tp", 8))
        self._dp = int(m.get("dp", 4))
        self._ep = int(m.get("ep", 32))
        self._hidden_size = int(m.get("hidden_size", 4096))
        self._vocab_size = int(m.get("vocab_size", 129280))
        self._num_experts = int(m.get("num_experts", 256))
        self._topk_experts = int(m.get("topk_experts", 6))

        self._gap_ms[0] = float(gap.get("cuda_graph", 0.0))
        self._gap_ms[1] = float(gap.get("cuda_graph_piecewise", 0.0))
        self._gap_ms[2] = float(gap.get("eager", 0.0))
        self._gap_ms[3] = float(gap.get("eager_preparation", 0.0))

        self._hc_mult = int(m.get("hc_mult", 4))
        self._topk_ids_bytes = int(m.get("topk_ids_bytes", 8))

        # Fast path: bind all 554 DSV4 attention models from 11 contiguous mmap arrays
        cdef const int64_t* desc_ptr
        cdef const int32_t* p_to_ptr
        cdef const int32_t* p_cl_ptr
        cdef const int32_t* p_cr_ptr
        cdef const int32_t* p_ft_ptr
        cdef const float* p_th_ptr
        cdef const float* p_vl_ptr
        cdef const double* p_fm_ptr
        cdef const double* p_fx_ptr
        cdef const double* p_ek_ptr
        cdef const float* p_ev_ptr
        cdef int64_t d_off, present, is_for, to_start, n_trees, f_start, n_feat, ek_off, ev_start, n_exact
        cdef int32_t tgt, eff_bidx

        desc_arr = archive.array("dsv4_attn_packed.descriptors")
        to_arr = archive.array("dsv4_attn_packed.tree_offsets")
        cl_arr = archive.array("dsv4_attn_packed.children_left")
        cr_arr = archive.array("dsv4_attn_packed.children_right")
        ft_arr = archive.array("dsv4_attn_packed.feature")
        th_arr = archive.array("dsv4_attn_packed.threshold")
        vl_arr = archive.array("dsv4_attn_packed.value")
        fm_arr = archive.array("dsv4_attn_packed.feat_min")
        fx_arr = archive.array("dsv4_attn_packed.feat_max")
        ek_arr = archive.array("dsv4_attn_packed.exact_keys")
        ev_arr = archive.array("dsv4_attn_packed.exact_values")

        desc_ptr = _ptr_i64(desc_arr)
        p_to_ptr = _ptr_i32(to_arr)
        p_cl_ptr = _ptr_i32(cl_arr)
        p_cr_ptr = _ptr_i32(cr_arr)
        p_ft_ptr = _ptr_i32(ft_arr)
        p_th_ptr = _ptr_f32(th_arr)
        p_vl_ptr = _ptr_f32(vl_arr)
        p_fm_ptr = _ptr_f64(fm_arr)
        p_fx_ptr = _ptr_f64(fx_arr)
        p_ek_ptr = _ptr_f64(ek_arr)
        p_ev_ptr = _ptr_f32(ev_arr)

        for bidx in range(72):
            for sc in range(24):
                for tgt in range(2):
                    d_off = (((bidx * 24) + sc) * 2 + tgt) * 10
                    present = desc_ptr[d_off]
                    eff_bidx = bidx
                    if not present and (bidx & 1) == 1:
                        eff_bidx = bidx - 1
                        d_off = (((eff_bidx * 24) + sc) * 2 + tgt) * 10
                        present = desc_ptr[d_off]
                    if not present:
                        continue
                    is_for = desc_ptr[d_off + 1]
                    to_start = desc_ptr[d_off + 2]
                    n_trees = desc_ptr[d_off + 3]
                    f_start = desc_ptr[d_off + 5]
                    n_feat = desc_ptr[d_off + 6]
                    ek_off = desc_ptr[d_off + 7]
                    ev_start = desc_ptr[d_off + 8]
                    n_exact = desc_ptr[d_off + 9]
                    if tgt == 0:
                        self._buckets[bidx].scopes[sc].has_cost = 1
                        self._buckets[bidx].scopes[sc].is_forest = <int32_t>is_for
                        if is_for:
                            self._buckets[bidx].scopes[sc].cost_rf.tree_offsets = p_to_ptr + to_start
                            self._buckets[bidx].scopes[sc].cost_rf.children_left = p_cl_ptr
                            self._buckets[bidx].scopes[sc].cost_rf.children_right = p_cr_ptr
                            self._buckets[bidx].scopes[sc].cost_rf.feature = p_ft_ptr
                            self._buckets[bidx].scopes[sc].cost_rf.threshold = p_th_ptr
                            self._buckets[bidx].scopes[sc].cost_rf.value = p_vl_ptr
                            self._buckets[bidx].scopes[sc].cost_rf.feat_min = p_fm_ptr + f_start
                            self._buckets[bidx].scopes[sc].cost_rf.feat_max = p_fx_ptr + f_start
                            self._buckets[bidx].scopes[sc].cost_rf.n_trees = <int32_t>n_trees
                            self._buckets[bidx].scopes[sc].cost_rf.n_features = <int32_t>n_feat
                            self._buckets[bidx].scopes[sc].cost_rf.exact_keys = (p_ek_ptr + ek_off) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].cost_rf.exact_values = (p_ev_ptr + ev_start) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].cost_rf.n_exact = <int32_t>n_exact
                        else:
                            self._buckets[bidx].scopes[sc].cost_tbl.keys = (p_ek_ptr + ek_off) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].cost_tbl.values = (p_ev_ptr + ev_start) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].cost_tbl.kernel_counts = NULL
                            self._buckets[bidx].scopes[sc].cost_tbl.n_rows = <int32_t>n_exact
                            self._buckets[bidx].scopes[sc].cost_tbl.n_features = <int32_t>n_feat
                            self._buckets[bidx].scopes[sc].cost_tbl.has_kc = 0
                    else:
                        self._buckets[bidx].scopes[sc].has_gap = 1
                        if is_for:
                            self._buckets[bidx].scopes[sc].gap_rf.tree_offsets = p_to_ptr + to_start
                            self._buckets[bidx].scopes[sc].gap_rf.children_left = p_cl_ptr
                            self._buckets[bidx].scopes[sc].gap_rf.children_right = p_cr_ptr
                            self._buckets[bidx].scopes[sc].gap_rf.feature = p_ft_ptr
                            self._buckets[bidx].scopes[sc].gap_rf.threshold = p_th_ptr
                            self._buckets[bidx].scopes[sc].gap_rf.value = p_vl_ptr
                            self._buckets[bidx].scopes[sc].gap_rf.feat_min = p_fm_ptr + f_start
                            self._buckets[bidx].scopes[sc].gap_rf.feat_max = p_fx_ptr + f_start
                            self._buckets[bidx].scopes[sc].gap_rf.n_trees = <int32_t>n_trees
                            self._buckets[bidx].scopes[sc].gap_rf.n_features = <int32_t>n_feat
                            self._buckets[bidx].scopes[sc].gap_rf.exact_keys = (p_ek_ptr + ek_off) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].gap_rf.exact_values = (p_ev_ptr + ev_start) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].gap_rf.n_exact = <int32_t>n_exact
                        else:
                            self._buckets[bidx].scopes[sc].gap_tbl.keys = (p_ek_ptr + ek_off) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].gap_tbl.values = (p_ev_ptr + ev_start) if n_exact > 0 else NULL
                            self._buckets[bidx].scopes[sc].gap_tbl.kernel_counts = NULL
                            self._buckets[bidx].scopes[sc].gap_tbl.n_rows = <int32_t>n_exact
                            self._buckets[bidx].scopes[sc].gap_tbl.n_features = <int32_t>n_feat
                            self._buckets[bidx].scopes[sc].gap_tbl.has_kc = 0

        # Standalone / MoE / Engine-step operator tables
        op_table_names = (
            f"dsv4_operator__dsv4_embedding__descriptor_rows__{self._tp}",         # 0
            "dsv4_operator__dsv4_mhc_first_pre__sp_local_rows__1",                 # 1
            "dsv4_operator__dsv4_mhc_ffn_post_attn_pre__sp_local_rows__1",         # 2
            "dsv4_operator__dsv4_mhc_attn_post_ffn_pre__sp_local_rows__1",         # 3
            "dsv4_operator__dsv4_mhc_final_post__sp_local_rows__1",                # 4
            "dsv4_operator__dsv4_mhc_head__descriptor_rows__1",                    # 5
            "dsv4_operator__dsv4_final_norm__descriptor_rows__1",                  # 6
            f"dsv4_operator__dsv4_lm_head__logits_rows__{self._tp}",               # 7
            "dsv4_operator__share_expert_up_proj__sp_local_rows__1",               # 8
            "dsv4_operator__share_expert_act__sp_local_rows__1",                   # 9
            "dsv4_operator__share_expert_down_proj__sp_local_rows__1",             # 10
            "dsv4_operator__moe_gating_linear",                                    # 11
            "dsv4_operator__moe_gating_routing_topk",                              # 12
            "dsv4_operator__moe_grouped_gemm",                                     # 13
            "dsv4_operator__kv_cache_block_zero__engine_step__1",                  # 14
            "dsv4_operator__dsv4_block_table_write__engine_step__1",               # 15
            "dsv4_operator__dsv4_sampling__engine_step__1",                        # 16
            "dsv4_operator__dsv4_input_preparation__decode_FULL__1",               # 17
            "dsv4_operator__dsv4_input_preparation__decode_PIECEWISE__1",          # 18
            "dsv4_operator__dsv4_input_preparation__dummy_FULL__1",                # 19
            "dsv4_operator__dsv4_input_preparation__first_tail_PIECEWISE__1",       # 20
            "dsv4_operator__dsv4_input_preparation__prefill_NONE__1",               # 21
            "dsv4_operator__dsv4_input_preparation__dummy_NONE__1",                 # 22
            "dsv4_operator__dsv4_input_preparation__dummy_PIECEWISE__1",            # 23
        )
        for i in range(len(op_table_names)):
            t_op = tables.get(op_table_names[i])
            if t_op is not None:
                _bind_exact_kv(&self._ops[i].tbl, archive, t_op)
                self._ops[i].present = 1
            else:
                self._ops[i].present = 0

        # Measured CC curves
        cc_info = m.get("cc", {})
        curve_idx = cc_info.get("curve_index", {})
        self._exact_sp_us = cc_info.get("exact_sp_times_us", {})
        cc_keys = (
            f"all_reduce|tp|{self._tp}|True",           # 0
            f"all_reduce|tp|{self._tp}|False",          # 1
            f"sp_all_gather|tp|{self._tp}|None",        # 2
            f"sp_reduce_scatter|tp|{self._tp}|None",    # 3
            f"logits_all_gather|tp|{self._tp}|None",    # 4
            f"all_gatherv|ep|{self._ep}|None",          # 5
            f"reduce_scatterv|ep|{self._ep}|None",      # 6
        )
        for i in range(len(cc_keys)):
            sec = curve_idx.get(cc_keys[i])
            if sec is not None and sec in tables:
                _bind_cc_curve(&self._cc_curves[i], archive, tables[sec])
                self._cc_present[i] = 1
            else:
                self._cc_present[i] = 0

        self._rf_fp16_tflops = float(rf.get("fp16_tflops", 1979.0))
        self._rf_hbm_bw = float(rf.get("hbm_bw_gb_s", 4800.0))
        self._rf_comp_eff = float(rf.get("compute_efficiency", 0.55))
        self._rf_mem_eff = float(rf.get("memory_efficiency", 0.65))
        self._rf_launch_ms = float(rf.get("kernel_launch_ms", 0.0005))
        self._rf_inter = float(rf.get("moe_intermediate_size", 2048.0))
        self._rf_q_heads = float(rf.get("num_q_heads", 64.0))
        self._rf_head_dim = float(rf.get("head_dim", 512.0))
        self._rf_wbytes = float(rf.get("weight_bytes", 1.0))
        self._rf_kv_bytes = float(rf.get("kv_bytes_per_token_per_layer", 576.0))

    cdef inline double _eval_scope_weight(
        self,
        const DSV4PhaseBucket* bucket,
        int32_t sc,
        const double* q,
        int32_t* oop,
    ) noexcept nogil:
        cdef const DSV4ScopePair* sp = &bucket.scopes[sc]
        cdef double cost = 0.0, gap = 0.0
        cdef double kc = 0.0
        cdef int32_t found = 0
        if not sp.has_cost:
            return 0.0
        if sp.is_forest:
            cost = c_eval_flat_forest(&sp.cost_rf, q, oop)
        else:
            cost = c_eval_exact_kv(&sp.cost_tbl, q, &kc, &found)
            if not found:
                oop[0] = 1
        if sp.has_gap:
            if sp.is_forest:
                gap = c_eval_flat_forest(&sp.gap_rf, q, oop)
            else:
                gap = c_eval_exact_kv(&sp.gap_tbl, q, &kc, &found)
                if not found:
                    oop[0] = 1
        return cost + gap

    cdef double _eval_variant_attn(
        self,
        int32_t variant,
        int32_t mode,
        int32_t phase,
        int32_t plan,
        int32_t padded_rows,
        int32_t num_seqs,
        int32_t num_q_tokens,
        int64_t comp_writes,
        int64_t comp_pairs,
        int64_t swa_pairs,
        int64_t sel_pairs,
        int32_t indexer_short_ctx,
        int32_t* oop,
    ) noexcept nogil:
        """Evaluate one DSV4 attention variant using exact stream graph S1."""
        cdef int32_t bidx = (((variant * 3 + mode) * 4) + phase) * 2 + plan
        cdef const DSV4PhaseBucket* b = &self._buckets[bidx]
        cdef double q_row[4]
        cdef double q_cw[4]
        cdef double q_cmp[4]
        cdef double q_idx[4]
        cdef double q_att[4]
        cdef double t_main = 0.0, t_aux0 = 0.0, t_aux1 = 0.0, t_aux2 = 0.0
        cdef double t_qkv, t_outer, t_join, t_idx_q, t_idx_c, t_comp, t_query
        cdef int32_t multi_gemm = 1 if padded_rows <= self._multi_stream_thr else 0
        cdef int32_t is_piecewise = 1 if mode == 1 else 0

        q_row[0] = <double>padded_rows
        if phase == 3:
            q_cw[0] = q_cmp[0] = q_idx[0] = q_att[0] = <double>padded_rows
        else:
            q_cw[0] = <double>padded_rows
            q_cw[1] = <double>num_q_tokens
            q_cmp[0] = <double>padded_rows
            q_cmp[1] = <double>num_seqs
            q_cmp[2] = <double>comp_writes
            q_idx[0] = <double>padded_rows
            q_idx[1] = <double>num_seqs
            q_idx[2] = <double>comp_pairs
            q_att[0] = <double>padded_rows
            q_att[1] = <double>num_seqs
            q_att[2] = <double>swa_pairs
            q_att[3] = <double>sel_pairs

        # Exact mirror of Frontier dsv4_composition._layer_program (stream graph S1):
        # _QUERY = (q_proj=2, fused_q_kv_prepare=3, query_padding=17)
        # _COMPRESSOR = (save_partial=5, fused_compress_store=6)
        # _INDEX_QUERY = (idx_q_proj=11, idx_fused_q_prep=12)
        # _INDEX_COMPRESSOR = (idx_save_partial=9, idx_fused_compress_store=10)
        # _SPARSE = (idx_scores=14, idx_topk=15, sparse_attn=16, attn_out_zero=18)
        # _SUFFIX = (inv_rope_quant=19, grouped_out_proj=20, out_proj=21)
        # _OUTER_AUX: hca=(AUX0: comp_proj=4), csa=(AUX0: comp_proj=4, AUX1: idx_w=7, AUX2: idx_comp_proj=8)

        # 1. Outer input projections vs fused_qkv_projection (scope 0)
        t_qkv = self._eval_scope_weight(b, 0, q_row, oop)
        if variant == 1:  # csa: 3 independent aux streams
            t_outer = c_max3(
                self._eval_scope_weight(b, 4, q_row, oop),
                self._eval_scope_weight(b, 7, q_row, oop),
                self._eval_scope_weight(b, 8, q_row, oop),
            )
            t_main += c_max2(t_qkv, t_outer) if multi_gemm else (
                t_qkv
                + self._eval_scope_weight(b, 4, q_row, oop)
                + self._eval_scope_weight(b, 7, q_row, oop)
                + self._eval_scope_weight(b, 8, q_row, oop)
            )
        elif variant == 2:  # hca: 1 aux stream
            t_outer = self._eval_scope_weight(b, 4, q_row, oop)
            t_main += c_max2(t_qkv, t_outer) if multi_gemm else (t_qkv + t_outer)
        else:
            t_main += t_qkv

        # 2. fused_qkv_rmsnorm (scope 1)
        t_main += self._eval_scope_weight(b, 1, q_row, oop)

        # 3. _QUERY + _COMPRESSOR + indexer fork/join
        t_query = (
            self._eval_scope_weight(b, 2, q_row, oop)
            + self._eval_scope_weight(b, 3, q_cw, oop)
            + self._eval_scope_weight(b, 17, q_row, oop)
        )
        if variant == 1:  # csa: execute_in_parallel forks in EVERY mode
            t_aux0 = t_main
            t_aux1 = t_main
            t_idx_c = (
                self._eval_scope_weight(b, 9, q_cw, oop)
                + self._eval_scope_weight(b, 10, q_cmp, oop)
            )
            if indexer_short_ctx:
                t_aux0 += t_idx_c + self._eval_scope_weight(b, 13, q_row, oop)
            else:
                t_idx_q = (
                    self._eval_scope_weight(b, 11, q_row, oop)
                    + self._eval_scope_weight(b, 12, q_row, oop)
                )
                if is_piecewise:
                    # maybe_execute_in_parallel runs serially under PIECEWISE
                    t_aux0 += t_idx_q + t_idx_c
                else:
                    t_aux2 = t_aux0 + t_idx_c
                    t_aux0 = c_max2(t_aux0 + t_idx_q, t_aux2)
            t_comp = (
                self._eval_scope_weight(b, 5, q_cw, oop)
                + self._eval_scope_weight(b, 6, q_cmp, oop)
            )
            t_aux1 += t_comp
            t_main += t_query
            t_main = c_max3(t_main, t_aux0, t_aux1)
        elif variant == 2:  # hca
            t_comp = (
                self._eval_scope_weight(b, 5, q_cw, oop)
                + self._eval_scope_weight(b, 6, q_cmp, oop)
            )
            if is_piecewise:
                t_main += t_query + t_comp
            else:
                t_main += c_max2(t_query, t_comp)
        else:
            t_main += t_query

        # 4. _SPARSE (all on MAIN after join)
        t_main += self._eval_scope_weight(b, 14, q_idx, oop)
        t_main += self._eval_scope_weight(b, 15, q_idx, oop)
        t_main += self._eval_scope_weight(b, 16, q_att, oop)
        t_main += self._eval_scope_weight(b, 18, q_row, oop)

        # 5. _SUFFIX
        t_main += self._eval_scope_weight(b, 19, q_row, oop)
        t_main += self._eval_scope_weight(b, 20, q_row, oop)
        t_main += self._eval_scope_weight(b, 21, q_row, oop)
        return t_main

    cdef inline double _eval_op_1d(self, int32_t op_idx, double x, int32_t seg_cls, int32_t* oop) noexcept nogil:
        cdef double q[1]
        cdef double kc = 0.0, val
        cdef int32_t found = 0
        if not self._ops[op_idx].present:
            return 0.0
        q[0] = x
        val = c_eval_exact_kv(&self._ops[op_idx].tbl, q, &kc, &found)
        if not found:
            oop[0] = 1
            return 0.0
        return val + kc * self._gap_ms[seg_cls]

    cpdef tuple predict_step(
        self,
        int32_t padded_rows,
        int32_t num_seqs,
        int32_t num_q_tokens,
        int32_t max_context_len,
        int32_t phase,
        int32_t mode,
        int32_t plan,
        int32_t selected_logits_rows,
        int32_t cache_zero_blocks,
        int32_t block_table_wc,
        int32_t block_table_r,
    ):
        """Archetype-vectorized DeepSeek-V4-Flash 43-layer step prediction.

        Returns (gpu_step_ms, comm_ms, kv_transfer_ms, out_of_profile).
        """
        cdef int32_t oop = 0
        cdef int32_t seg_cls = 0 if mode == 0 else (1 if mode == 1 else 2)
        cdef int32_t sp_local = padded_rows // self._tp if self._tp > 0 else padded_rows
        cdef int64_t comp_writes_csa = 0, comp_pairs_csa = 0
        cdef int64_t comp_writes_hca = 0, comp_pairs_hca = 0
        cdef int64_t swa_pairs = 0, sel_pairs_csa = 0, sel_pairs_hca = 0
        cdef int32_t q_per_seq = num_q_tokens // num_seqs if num_seqs > 0 else 1
        cdef int32_t c_len = max_context_len
        cdef int32_t idx_short = 0 if phase == 3 else (1 if (c_len + q_per_seq) <= self._sliding_window else 0)
        cdef double t_uncomp, t_csa, t_hca
        cdef double compute_ms = 0.0, comm_ms = 0.0, edge_ms = 0.0, ffn_per_layer = 0.0
        cdef double step_ms, kc = 0.0, val
        cdef int32_t found = 0
        cdef int64_t sp_bytes, ar_bytes, ep_dispatch_bytes, ep_combine_bytes, logits_bytes
        cdef double q2[2]

        if phase != 3 and num_seqs > 0:
            comp_writes_csa = <int64_t>num_seqs * ((c_len + q_per_seq) // 4 - c_len // 4)
            comp_writes_hca = <int64_t>num_seqs * ((c_len + q_per_seq) // 128 - c_len // 128)
            comp_pairs_csa = <int64_t>num_seqs * (c_floor_sum(c_len + q_per_seq, 4) - c_floor_sum(c_len, 4))
            comp_pairs_hca = <int64_t>num_seqs * (c_floor_sum(c_len + q_per_seq, 128) - c_floor_sum(c_len, 128))
            swa_pairs = <int64_t>num_seqs * (c_swa_sum(c_len + q_per_seq, self._sliding_window) - c_swa_sum(c_len, self._sliding_window))
            sel_pairs_csa = <int64_t>num_seqs * (c_clipped_floor_sum(c_len + q_per_seq, 4, self._index_topk) - c_clipped_floor_sum(c_len, 4, self._index_topk))
            sel_pairs_hca = comp_pairs_hca

        # Evaluate each of the 3 attention archetypes ONCE instead of 43x!
        t_uncomp = self._eval_variant_attn(
            0, mode, phase, plan, padded_rows, num_seqs, num_q_tokens,
            0, 0, swa_pairs, 0, 1, &oop,
        )
        t_csa = self._eval_variant_attn(
            1, mode, phase, plan, padded_rows, num_seqs, num_q_tokens,
            comp_writes_csa, comp_pairs_csa, swa_pairs, sel_pairs_csa, idx_short, &oop,
        )
        t_hca = self._eval_variant_attn(
            2, mode, phase, plan, padded_rows, num_seqs, num_q_tokens,
            comp_writes_hca, comp_pairs_hca, swa_pairs, sel_pairs_hca, 1, &oop,
        )
        compute_ms = (
            <double>self._n_uncompressed * t_uncomp
            + <double>self._n_csa * t_csa
            + <double>self._n_hca * t_hca
        )

        # Shared per-layer mHC + shared expert + gate (43 layers)
        ffn_per_layer += self._eval_op_1d(3, <double>sp_local, seg_cls, &oop)  # mhc_attn_post_ffn_pre
        ffn_per_layer += self._eval_op_1d(8, <double>sp_local, seg_cls, &oop)  # share_expert_up_proj
        ffn_per_layer += self._eval_op_1d(9, <double>sp_local, seg_cls, &oop)  # share_expert_act
        ffn_per_layer += self._eval_op_1d(10, <double>sp_local, seg_cls, &oop) # share_expert_down_proj
        ffn_per_layer += self._eval_op_1d(11, <double>sp_local, seg_cls, &oop) # moe_gating_linear
        ffn_per_layer += self._eval_op_1d(12, <double>sp_local, seg_cls, &oop) # moe_gating_routing_topk
        compute_ms += 43.0 * ffn_per_layer

        # Layer-0 and layer-1..42 mHC + edge ops
        edge_ms += self._eval_op_1d(0, <double>padded_rows, seg_cls, &oop)   # embedding
        edge_ms += self._eval_op_1d(1, <double>sp_local, seg_cls, &oop)      # mhc_first_pre
        edge_ms += 42.0 * self._eval_op_1d(2, <double>sp_local, seg_cls, &oop)  # mhc_ffn_post_attn_pre
        edge_ms += self._eval_op_1d(4, <double>sp_local, seg_cls, &oop)      # mhc_final_post
        edge_ms += self._eval_op_1d(5, <double>padded_rows, seg_cls, &oop)   # mhc_head
        edge_ms += self._eval_op_1d(6, <double>padded_rows, seg_cls, &oop)   # final_norm
        if selected_logits_rows > 0:
            edge_ms += self._eval_op_1d(7, <double>selected_logits_rows, 3, &oop)  # lm_head (eager_prep)
        if cache_zero_blocks > 0:
            edge_ms += self._eval_op_1d(14, <double>cache_zero_blocks, 3, &oop)
        if block_table_wc > 0 or block_table_r > 0:
            q2[0] = <double>block_table_wc
            q2[1] = <double>block_table_r
            val = c_eval_exact_kv(&self._ops[15].tbl, q2, &kc, &found)
            if found:
                edge_ms += val + kc * self._gap_ms[3]
            else:
                oop = 1

        # Balanced EP MoE grouped GEMM (op 13, 43 layers)
        cdef int64_t pop = <int64_t>self._dp * <int64_t>padded_rows
        cdef int64_t total_routed, local_experts, base_rows, extra_experts, extra_local, local_routed
        cdef double q5[5]
        cdef double q6[6]
        cdef int64_t mhc_ag_bytes
        if self._ops[13].present and self._ep > 0 and self._num_experts > 0:
            total_routed = pop * <int64_t>self._topk_experts
            local_experts = self._num_experts // self._ep
            base_rows = total_routed // self._num_experts
            extra_experts = total_routed % self._num_experts
            extra_local = extra_experts if extra_experts < local_experts else local_experts
            local_routed = local_experts * base_rows + extra_local
            q5[0] = <double>self._ep
            q5[1] = <double>pop
            q5[2] = <double>local_routed
            q5[3] = <double>extra_local
            q5[4] = <double>base_rows
            val = c_eval_exact_kv(&self._ops[13].tbl, q5, &kc, &found)
            if found:
                compute_ms += 43.0 * (val + kc * self._gap_ms[seg_cls])
            else:
                oop = 1

        # Sampling (op 16, eager_preparation gap) for non-dummy steps
        if phase != 3 and num_seqs > 0 and self._ops[16].present:
            q2[0] = 1.0  # MONOLITHIC/DECODE logits processing ON
            q2[1] = <double>num_seqs
            val = c_eval_exact_kv(&self._ops[16].tbl, q2, &kc, &found)
            if found:
                edge_ms += val + kc * self._gap_ms[3]
            else:
                oop = 1

        # Collectives via CC curves (zero-copy mmap breakpoints)
        ar_bytes = <int64_t>padded_rows * self._hidden_size * 2
        sp_bytes = <int64_t>sp_local * self._hidden_size * 2
        mhc_ag_bytes = <int64_t>sp_local * self._hc_mult * self._hidden_size * 2
        ep_dispatch_bytes = <int64_t>sp_local * (self._hidden_size * 2 + self._topk_experts * (4 + self._topk_ids_bytes))
        ep_combine_bytes = pop * self._hidden_size * 2
        if self._cc_present[0 if mode != 2 else 1]:
            comm_ms += c_eval_cc_curve_ms(&self._cc_curves[0 if mode != 2 else 1], ar_bytes, &oop)
        if self._cc_present[2]:
            comm_ms += 43.0 * c_eval_cc_curve_ms(&self._cc_curves[2], sp_bytes, &oop)
            comm_ms += c_eval_cc_curve_ms(&self._cc_curves[2], mhc_ag_bytes, &oop)
        if self._cc_present[3]:
            comm_ms += 43.0 * c_eval_cc_curve_ms(&self._cc_curves[3], sp_bytes, &oop)
        if self._cc_present[5]:
            comm_ms += 43.0 * c_eval_cc_curve_ms(&self._cc_curves[5], ep_dispatch_bytes, &oop)
        if self._cc_present[6]:
            comm_ms += 43.0 * c_eval_cc_curve_ms(&self._cc_curves[6], ep_combine_bytes, &oop)
        if selected_logits_rows > 0 and self._cc_present[4]:
            logits_bytes = <int64_t>selected_logits_rows * (self._vocab_size // self._tp) * 2
            comm_ms += c_eval_cc_curve_ms(&self._cc_curves[4], logits_bytes, &oop)

        if oop:
            step_ms = c_roofline_step_ms(
                <double>padded_rows,
                <double>max_context_len * <double>num_seqs if num_seqs > 0 else <double>padded_rows,
                <double>(self._n_uncompressed + self._n_csa + self._n_hca),
                <double>self._hidden_size,
                self._rf_inter,
                self._rf_q_heads,
                self._rf_head_dim,
                <double>self._num_experts,
                <double>self._topk_experts,
                <double>self._tp,
                <double>self._ep,
                self._rf_fp16_tflops,
                self._rf_hbm_bw,
                self._rf_wbytes,
                self._rf_kv_bytes,
                self._rf_comp_eff,
                self._rf_mem_eff,
                self._rf_launch_ms,
            )
            return (step_ms, 0.0, 0.0, 1)

        return (compute_ms + edge_ms + comm_ms, comm_ms, 0.0, 0)

    def predict_attention_only(
        self,
        int32_t variant,
        int32_t mode,
        int32_t phase,
        int32_t plan,
        int32_t padded_rows,
        int32_t num_seqs,
        int32_t num_q_tokens,
        int64_t comp_writes,
        int64_t comp_pairs,
        int64_t swa_pairs,
        int64_t sel_pairs,
        int32_t indexer_short_ctx,
    ):
        """Exact single-variant attention phase query (for parity testing)."""
        cdef int32_t oop = 0
        cdef double elapsed = self._eval_variant_attn(
            variant, mode, phase, plan, padded_rows, num_seqs, num_q_tokens,
            comp_writes, comp_pairs, swa_pairs, sel_pairs, indexer_short_ctx, &oop,
        )
        return (elapsed, bool(oop))

import type { RawPublishedReadings, RawScenarioMatrix } from "../data/types";

/**
 * Fixed calibration fixture with stable, deterministic metrics for exact-value tests.
 * Live repo readings in tests/comparison/e2e_gate/cases/ are verified separately
 * against their own source JSON so calibration updates never break exact-value unit tests.
 */
export const FIXED_SCENARIO_MATRIX: RawScenarioMatrix = {
  description: "Fixed unit-test calibration matrix",
  platform: "H200",
  cases: {
    e2e_c1_dense_coloc: {
      architecture: "co-location",
      model: { name: "Llama-3.1-8B", frontier_model_name: "Llama-3.1-8B" },
      devices: "1x H200",
      parallel: { vllm_topology: "TP1" },
    },
    e2e_c2p_moe_coloc_ep2_tp1_dp2_pp2: {
      architecture: "co-location",
      model: { name: "Qwen3-30B-A3B-tiny", frontier_model_name: "Qwen3-30B-A3B-tiny" },
      devices: "4x H200",
      parallel: { vllm_topology: "DP2xPP2 EP2" },
    },
    e2e_c4_moe_pdd: {
      architecture: "pd-disaggregation",
      model: { name: "Qwen3-30B-A3B-tiny", frontier_model_name: "Qwen3-30B-A3B-tiny" },
      devices: "2x H200 (1P+1D)",
      parallel: { vllm_topology: "1P+1D" },
    },
  },
  cells: [
    { cell_id: "e2e_c1_dense_coloc/qps2", case_id: "e2e_c1_dense_coloc", cell: "qps2", status: "claimed", gate: "single" },
    { cell_id: "e2e_c1_dense_coloc/qps6.5_mixed_warm", case_id: "e2e_c1_dense_coloc", cell: "qps6.5_mixed_warm", status: "claimed", gate: "single" },
    { cell_id: "e2e_c1_dense_coloc/qps12.5", case_id: "e2e_c1_dense_coloc", cell: "qps12.5", status: "claimed", gate: "single" },
    { cell_id: "e2e_c2p_moe_coloc_ep2_tp1_dp2_pp2/qps17", case_id: "e2e_c2p_moe_coloc_ep2_tp1_dp2_pp2", cell: "qps17", status: "claimed", gate: "dp_pp_pairs" },
    { cell_id: "e2e_c4_moe_pdd/qps2", case_id: "e2e_c4_moe_pdd", cell: "qps2", status: "claimed", gate: "pd_s33" },
    { cell_id: "e2e_c4_moe_pdd/qps75", case_id: "e2e_c4_moe_pdd", cell: "qps75", status: "claimed", gate: "pd_s33" },
    { cell_id: "e2e_c4_moe_pdd/qps_excl", case_id: "e2e_c4_moe_pdd", cell: "qps_excl", status: "excluded", reason: "oom_reference" },
  ],
};

export const FIXED_PUBLISHED_READINGS: RawPublishedReadings = {
  description: "Fixed unit-test calibration readings",
  cells: [
    {
      cell_id: "e2e_c1_dense_coloc/qps2",
      gate: "single",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "PASS",
      gated: {
        ttft_ms: { relative_error: 0.012, status: "PASS" },
        tpot_ms: { relative_error: 0.008, status: "PASS" },
        request_e2e_time_ms: { relative_error: 0.01, status: "PASS" },
      },
    },
    {
      cell_id: "e2e_c1_dense_coloc/qps6.5_mixed_warm",
      gate: "single",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "outside_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "PASS",
      gated: {
        ttft_ms: { relative_error: 0.015, status: "PASS" },
        tpot_ms: { relative_error: 0.011, status: "PASS" },
      },
    },
    {
      cell_id: "e2e_c1_dense_coloc/qps12.5",
      gate: "single",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "PASS",
      gated: {
        ttft_ms: { relative_error: 0.0539, status: "PASS" },
        tpot_ms: { relative_error: 0.0148, status: "PASS" },
      },
    },
    {
      cell_id: "e2e_c2p_moe_coloc_ep2_tp1_dp2_pp2/qps17",
      gate: "dp_pp_pairs",
      routing_status: "MATCH",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "FAIL",
      gated: {
        "in_phase.ttft_ms": { relative_error: 0.041, status: "PASS", pairs_n: 30, requests_n: 60 },
        "split.tpot_ms": { relative_error: 0.1425, status: "FAIL", pairs_n: 28, requests_n: 56 },
      },
      mode_outcome: "paired",
      reference_modes: ["in_phase", "split"],
      reference_modes_without_gated_pairs: [],
      vllm_window_share: { in_phase: 0.55, split: 0.45 },
    },
    {
      cell_id: "e2e_c4_moe_pdd/qps2",
      gate: "pd_s33",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "FAIL",
      gated: {
        ttft_ms: { relative_error: 0.125, status: "FAIL" },
        tpot_ms: { relative_error: 0.02, status: "PASS" },
      },
    },
    {
      cell_id: "e2e_c4_moe_pdd/qps75",
      gate: "pd_s33",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "FAIL",
      gated: {
        ttft_ms: { relative_error: 0.208, status: "FAIL" },
        tpot_ms: { relative_error: 0.032, status: "PASS" },
      },
    },
  ],
};

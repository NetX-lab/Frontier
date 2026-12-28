import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  classifyErrorBand,
  parseCalibrationDataset,
} from "../data/parser";
import { diffDatasets } from "../data/diff";
import type { RawPublishedReadings, RawScenarioMatrix } from "../data/types";
import { FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX } from "./fixtures";

const CASES_DIR = path.resolve(
  __dirname,
  "../../../../tests/comparison/e2e_gate/cases",
);

function loadRealFixtures(): {
  readings: RawPublishedReadings;
  matrix: RawScenarioMatrix;
} {
  const readings = JSON.parse(
    fs.readFileSync(path.join(CASES_DIR, "published_readings.json"), "utf8"),
  ) as RawPublishedReadings;
  const matrix = JSON.parse(
    fs.readFileSync(path.join(CASES_DIR, "scenario_matrix.json"), "utf8"),
  ) as RawScenarioMatrix;
  return { readings, matrix };
}

describe("calibration parser on fixed fixture and live source JSON", () => {
  it("parses exact KPIs, DPxPP mode pools, and coverage from fixed fixture", () => {
    const dataset = parseCalibrationDataset(FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX);

    expect(dataset.cells).toHaveLength(6);
    expect(dataset.excludedCells).toHaveLength(1);
    expect(dataset.cases).toHaveLength(3);
    expect(dataset.summary.passCount).toBe(3);
    expect(dataset.summary.failCount).toBe(3);
    expect(dataset.summary.inProfileCount).toBe(5);
    expect(dataset.summary.outsideProfileCount).toBe(1);
    expect(dataset.summary.peakCellId).toBe("e2e_c4_moe_pdd/qps75");
    expect(dataset.summary.peakMetric).toBe("ttft_ms");
    expect(dataset.summary.peakError).toBeCloseTo(0.208, 4);

    const outsideIds = dataset.cells
      .filter((c) => c.coverageClass === "outside_profile")
      .map((c) => c.cellId);
    expect(outsideIds).toEqual(["e2e_c1_dense_coloc/qps6.5_mixed_warm"]);

    const c2p17 = dataset.cells.find(
      (c) => c.cellId === "e2e_c2p_moe_coloc_ep2_tp1_dp2_pp2/qps17",
    );
    expect(c2p17).toBeDefined();
    expect(c2p17?.gate).toBe("dp_pp_pairs");
    expect(c2p17?.verdict).toBe("FAIL");
    expect(c2p17?.dpPp?.modePools.length).toBe(2);
    expect(c2p17?.tpotErr).toBeCloseTo(0.1425, 4);
  });

  it("matches live published_readings.json and scenario_matrix.json dynamically against source JSON", () => {
    const { readings, matrix } = loadRealFixtures();
    const dataset = parseCalibrationDataset(readings, matrix);

    const expectedPass = readings.cells.filter((c) => c.verdict === "PASS").length;
    const expectedFail = readings.cells.filter((c) => c.verdict === "FAIL").length;
    const expectedInProfile = readings.cells.filter((c) => c.coverage?.class === "in_profile").length;
    const expectedOutside = readings.cells.filter((c) => c.coverage?.class === "outside_profile").length;
    const expectedExcluded = matrix.cells.filter((c) => c.status === "excluded").length;

    let expectedPeakErr = 0;
    let expectedPeakCell = "";
    let expectedPeakMetric = "";
    for (const cell of readings.cells) {
      for (const [metric, entry] of Object.entries(cell.gated ?? {})) {
        if (typeof entry?.relative_error === "number" && entry.relative_error > expectedPeakErr) {
          expectedPeakErr = entry.relative_error;
          expectedPeakCell = cell.cell_id;
          expectedPeakMetric = metric;
        }
      }
    }

    expect(dataset.cells).toHaveLength(readings.cells.length);
    expect(dataset.excludedCells).toHaveLength(expectedExcluded);
    expect(dataset.summary.passCount).toBe(expectedPass);
    expect(dataset.summary.failCount).toBe(expectedFail);
    expect(dataset.summary.inProfileCount).toBe(expectedInProfile);
    expect(dataset.summary.outsideProfileCount).toBe(expectedOutside);
    expect(dataset.summary.peakCellId).toBe(expectedPeakCell);
    expect(dataset.summary.peakMetric).toBe(expectedPeakMetric);
    expect(dataset.summary.peakError).toBeCloseTo(expectedPeakErr, 6);
  });

  it("classifies 10%-gate error bands accurately", () => {
    expect(classifyErrorBand(null)).toBe("none");
    expect(classifyErrorBand(0.01)).toBe("green");
    expect(classifyErrorBand(0.0499)).toBe("green");
    expect(classifyErrorBand(0.05)).toBe("amber");
    expect(classifyErrorBand(0.1)).toBe("amber");
    expect(classifyErrorBand(0.1001)).toBe("crimson");
  });

  it("handles synthetic edge cases: INSUFFICIENT_EVIDENCE, MISMATCH, empty_pair_set, gaps", () => {
    const synthetic: RawPublishedReadings = {
      description: "synthetic edge cases",
      cells: [
        {
          cell_id: "e2e_c6_moe_coloc_ep4_tp2_dp2_pp2/qps_edge",
          gate: "dp_pp_pairs",
          routing_status: "MISMATCH",
          coverage: {
            class: "outside_profile",
            gaps: [
              {
                run: "x4_edge",
                model: "MONOLITHIC/event/moe",
                kinds: ["range", "sparse"],
                formal_batches_out_of_range: 5,
                formal_batches_sparse: 2,
                formal_time_ms_out_of_range: 120.5,
                formal_time_ms_sparse: 14.2,
              },
            ],
            checked_runs: ["x4_edge"],
          },
          verdict: "INSUFFICIENT_EVIDENCE",
          gated: {},
          mode_outcome: "empty_pair_set",
          vllm_window_share: { split: 0.6, in_phase: 0.4 },
          reference_modes: ["split", "in_phase"],
          reference_modes_without_gated_pairs: ["split", "in_phase"],
          cell_metrics_reported: { ttft_ms: 0.08, tpot_ms: 0.04 },
        },
      ],
    };

    const parsed = parseCalibrationDataset(synthetic);
    expect(parsed.cells).toHaveLength(1);
    const cell = parsed.cells[0];
    expect(cell.verdict).toBe("INSUFFICIENT_EVIDENCE");
    expect(cell.routingStatus).toBe("MISMATCH");
    expect(cell.coverageClass).toBe("outside_profile");
    expect(cell.coverageGaps).toHaveLength(1);
    expect(cell.dpPp?.modeOutcome).toBe("empty_pair_set");
    expect(cell.dpPp?.hasUngatedReferenceModes).toBe(true);
    expect(parsed.summary.insufficientCount).toBe(1);
  });
});

describe("calibration diff engine", () => {
  it("classifies REGRESSION, STATUS_CHANGE, DRIFT, GAIN, CELL_ADDED, CELL_REMOVED and sorts regressions first", () => {
    const base = parseCalibrationDataset(FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX);

    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    // 1. REGRESSION: PASS -> FAIL on c1/qps2
    mutated.cells[0].verdict = "FAIL";
    mutated.cells[0].gated.ttft_ms = { relative_error: 0.145, status: "FAIL" };
    // 2. DRIFT: c1/qps6.5 stays PASS but error rises +2%
    mutated.cells[1].gated.ttft_ms = { relative_error: 0.035, status: "PASS" };
    // 3. GAIN: c1/qps12.5 stays PASS and error drops >1%
    mutated.cells[2].gated.ttft_ms = { relative_error: 0.02, status: "PASS" };
    // 4. STATUS_CHANGE: FAIL -> PASS on c4/qps2
    const c4 = mutated.cells.find((c) => c.cell_id === "e2e_c4_moe_pdd/qps2")!;
    c4.verdict = "PASS";
    c4.gated.ttft_ms = { relative_error: 0.04, status: "PASS" };
    // 5. CELL_REMOVED: remove last cell
    const removedId = mutated.cells.pop()!.cell_id;
    // 6. CELL_ADDED: add new cell
    mutated.cells.push({
      cell_id: "e2e_c7_new_case/qps1",
      gate: "single",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "PASS",
      gated: { ttft_ms: { relative_error: 0.02, status: "PASS" } },
    });

    const head = parseCalibrationDataset(mutated, FIXED_SCENARIO_MATRIX);
    const diff = diffDatasets(base, head);

    expect(diff.rows[0].category).toBe("REGRESSION");
    expect(diff.rows[0].cellId).toBe("e2e_c1_dense_coloc/qps2");
    expect(diff.counts.REGRESSION).toBe(1);
    expect(diff.counts.STATUS_CHANGE).toBe(1);
    expect(diff.counts.DRIFT).toBe(1);
    expect(diff.counts.GAIN).toBe(1);
    expect(diff.counts.CELL_ADDED).toBe(1);
    expect(diff.counts.CELL_REMOVED).toBe(1);
    expect(diff.rows.find((r) => r.cellId === removedId)?.category).toBe("CELL_REMOVED");
    expect(diff.rows.find((r) => r.cellId === "e2e_c7_new_case/qps1")?.category).toBe("CELL_ADDED");
  });

  it("detects DRIFT when a non-peak gated metric degrades while peak stays constant", () => {
    const base = parseCalibrationDataset(FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX);
    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const target = mutated.cells.find((c) => c.cell_id === "e2e_c1_dense_coloc/qps12.5")!;
    target.gated.tpot_ms = { relative_error: 0.05, status: "PASS" };

    const head = parseCalibrationDataset(mutated, FIXED_SCENARIO_MATRIX);
    const diff = diffDatasets(base, head);
    const row = diff.rows.find((r) => r.cellId === "e2e_c1_dense_coloc/qps12.5")!;
    expect(row.category).toBe("DRIFT");
    expect(diff.counts.DRIFT).toBe(1);
  });

  it("flags removing a gated metric or degrading in_profile -> outside_profile instead of UNCHANGED", () => {
    const base = parseCalibrationDataset(FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX);
    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));

    // Remove a gated metric on c1/qps2 while keeping verdict PASS and remaining errors identical
    delete mutated.cells[0].gated.tpot_ms;
    // Degrade coverage from in_profile -> outside_profile on c1/qps12.5 while keeping errors identical
    const covTarget = mutated.cells.find((c) => c.cell_id === "e2e_c1_dense_coloc/qps12.5")!;
    covTarget.coverage = { class: "outside_profile", gaps: [], checked_runs: ["x4"] };

    const head = parseCalibrationDataset(mutated, FIXED_SCENARIO_MATRIX);
    const diff = diffDatasets(base, head);

    const removedRow = diff.rows.find((r) => r.cellId === "e2e_c1_dense_coloc/qps2")!;
    expect(removedRow.category).toBe("REGRESSION");
    expect(removedRow.removedMetrics).toEqual(["tpot_ms"]);

    const covRow = diff.rows.find((r) => r.cellId === "e2e_c1_dense_coloc/qps12.5")!;
    expect(covRow.category).toBe("REGRESSION");
    expect(covRow.coverageChanged).toBe(true);
    expect(covRow.coverageRegressed).toBe(true);
    expect(covRow.baseCoverage).toBe("in_profile");
    expect(covRow.headCoverage).toBe("outside_profile");
    expect(diff.counts.REGRESSION).toBe(2);
  });

  it("classifies per-metric PASS->FAIL on already-FAIL cell with delta < 0.5% as REGRESSION and FAIL->PASS as STATUS_CHANGE", () => {
    const base = parseCalibrationDataset(FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX);
    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const c4Base = FIXED_PUBLISHED_READINGS.cells.find((c) => c.cell_id === "e2e_c4_moe_pdd/qps2")!;
    const c4Head = mutated.cells.find((c) => c.cell_id === "e2e_c4_moe_pdd/qps2")!;
    expect(c4Base.verdict).toBe("FAIL");
    expect(c4Head.verdict).toBe("FAIL");

    // Base tpot_ms is PASS at 9.9%, head crosses gate at 10.1% (delta = +0.2% < DRIFT_THRESHOLD)
    const baseCopy: RawPublishedReadings = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    baseCopy.cells.find((c) => c.cell_id === "e2e_c4_moe_pdd/qps2")!.gated.tpot_ms = {
      relative_error: 0.099,
      status: "PASS",
    };
    c4Head.gated.tpot_ms = { relative_error: 0.101, status: "FAIL" };

    const regDiff = diffDatasets(
      parseCalibrationDataset(baseCopy, FIXED_SCENARIO_MATRIX),
      parseCalibrationDataset(mutated, FIXED_SCENARIO_MATRIX),
    );
    expect(regDiff.rows.find((r) => r.cellId === "e2e_c4_moe_pdd/qps2")?.category).toBe("REGRESSION");

    // Reverse: FAIL -> PASS on a single metric with delta = -0.2% (< DRIFT_THRESHOLD) -> STATUS_CHANGE
    const recDiff = diffDatasets(
      parseCalibrationDataset(mutated, FIXED_SCENARIO_MATRIX),
      parseCalibrationDataset(baseCopy, FIXED_SCENARIO_MATRIX),
    );
    expect(recDiff.rows.find((r) => r.cellId === "e2e_c4_moe_pdd/qps2")?.category).toBe("STATUS_CHANGE");
    expect(base.cells.length).toBeGreaterThan(0);
  });
});

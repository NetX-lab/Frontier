import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  escapeMdCell,
  generatePrDiffMarkdown,
  validateMatrixDocument,
  validateReadingsDocument,
} from "../../scripts/pr-diff-comment.mjs";
import { parseCalibrationDataset } from "../data/parser";
import { FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX } from "./fixtures";

describe("pr-diff-comment.mjs", () => {
  it("reports no regressions for identical snapshots with deep link", () => {
    const md = generatePrDiffMarkdown(FIXED_PUBLISHED_READINGS, FIXED_PUBLISHED_READINGS, {
      prNumber: "101",
      sha: "abcdef1",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-101/e2e-accuracy/",
    });
    expect(md).toContain("No calibration regressions");
    expect(md).toContain("?tab=diff&base=main&head=pr-101&v=abcdef1");
  });

  it("classifies REGRESSION and lists offending cell first", () => {
    const base = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const head = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    head.cells[0].verdict = "FAIL";
    head.cells[0].gated.ttft_ms = { relative_error: 0.15, status: "FAIL" };

    const md = generatePrDiffMarkdown(base, head, {
      prNumber: "102",
      sha: "1234567",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-102/e2e-accuracy/",
    });
    expect(md).toContain("REGRESSION=1");
    expect(md).toContain("e2e_c1_dense_coloc/qps2");
    expect(md).toContain("PASS → FAIL");
  });

  it("detects non-peak metric DRIFT in PR Markdown comment", () => {
    const base = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const head = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const target = head.cells.find(
      (c: { cell_id: string }) => c.cell_id === "e2e_c1_dense_coloc/qps12.5",
    );
    target.gated.tpot_ms = { relative_error: 0.05, status: "PASS" };

    const md = generatePrDiffMarkdown(base, head, {
      prNumber: "103",
      sha: "7654321",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-103/e2e-accuracy/",
    });
    expect(md).toContain("DRIFT=1");
    expect(md).toContain("e2e_c1_dense_coloc/qps12.5");
  });

  it("shows the secondary-metric delta for FAIL->FAIL regressions when peak error is unchanged", () => {
    const base = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const head = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const cellId = "e2e_c4_moe_pdd/qps2";
    const baseCell = base.cells.find((c: { cell_id: string }) => c.cell_id === cellId);
    const headCell = head.cells.find((c: { cell_id: string }) => c.cell_id === cellId);
    expect(baseCell.verdict).toBe("FAIL");
    expect(headCell.verdict).toBe("FAIL");
    baseCell.gated.tpot_ms = { relative_error: 0.02, status: "PASS" };
    headCell.gated.tpot_ms = { relative_error: 0.08, status: "FAIL" };

    const md = generatePrDiffMarkdown(base, head, {
      prNumber: "104",
      sha: "abc1234",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-104/e2e-accuracy/",
    });

    expect(md).toContain("REGRESSION=1");
    expect(md).toContain("| `REGRESSION` | `e2e_c4_moe_pdd/qps2` | FAIL → FAIL |");
    expect(md).toContain("+6.00%");
    expect(md).not.toContain("+0.00%");
  });

  it("flags removed gated metrics and in_profile -> outside_profile transitions instead of reporting no change", () => {
    const base = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const head = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    delete head.cells[0].gated.tpot_ms;
    head.cells[2].coverage = { class: "outside_profile", gaps: [], checked_runs: ["x4"] };

    const md = generatePrDiffMarkdown(base, head, {
      prNumber: "105",
      sha: "deadbee",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-105/e2e-accuracy/",
    });

    expect(md).not.toContain("No calibration regressions");
    expect(md).toContain("REGRESSION=2");
    expect(md).toContain("removed metrics: `tpot_ms`");
    expect(md).toContain("coverage: `in_profile` → `outside_profile`");
  });

  it("marks comparison unavailable when base readings are missing", () => {
    const md = generatePrDiffMarkdown(null, FIXED_PUBLISHED_READINGS, {
      prNumber: "106",
      sha: "cafe123",
      baseRef: "main",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-106/e2e-accuracy/",
    });

    expect(md).toContain("Comparison Status:** Unavailable");
    expect(md).not.toContain("No calibration regressions");
  });

  it("detects sub-0.5% per-metric PASS->FAIL on already-FAIL cells and escapes Markdown pipes/newlines", () => {
    const base = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const head = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const cellId = "e2e_c4_moe_pdd/qps2";
    const baseCell = base.cells.find((c: { cell_id: string }) => c.cell_id === cellId);
    const headCell = head.cells.find((c: { cell_id: string }) => c.cell_id === cellId);
    baseCell.gated.tpot_ms = { relative_error: 0.099, status: "PASS" };
    headCell.gated.tpot_ms = { relative_error: 0.101, status: "FAIL" };
    head.cells.push({
      cell_id: "case|pipe\nnewline/qps1",
      gate: "single",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "PASS",
      gated: { ttft_ms: { relative_error: 0.01, status: "PASS" } },
    });

    const md = generatePrDiffMarkdown(base, head, {
      prNumber: "107",
      sha: "feed123",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-107/e2e-accuracy/",
    });
    expect(md).toContain("REGRESSION=1");
    expect(md).toContain("metric PASS → FAIL: `tpot_ms`");
    expect(md).toContain("`case\\|pipe newline/qps1`");
  });

  it("hardens escapeMdCell against backslashes, emphasis, autolinks, bare CR, links, HTML, pipes, and backticks (R2-P1-5)", () => {
    expect(escapeMdCell("a\\|b\rc\r\nd\ne`f[g](h)<img src=x>**bold**_em_~s~ https://example.org/ www.example.org")).toBe(
      "a\\\\\\|b c d e'f\\[g\\](h)&lt;img src=x&gt;\\*\\*bold\\*\\*\\_em\\_\\~s\\~ https&#58;//example.org/ www&#46;example.org",
    );
    const base = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    const head = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    head.cells[0].gated["**bold**\\|https://evil.example"] = { relative_error: 0.01, status: "PASS" };
    head.cells.push({
      cell_id: "x\\\r[link](https://evil.example)<script>alert(1)</script>",
      gate: "single",
      routing_status: "NOT_APPLICABLE",
      coverage: { class: "in_profile", gaps: [], checked_runs: ["x4"] },
      verdict: "PASS",
      gated: { ttft_ms: { relative_error: 0.01, status: "PASS" } },
    });
    const md = generatePrDiffMarkdown(base, head, {
      prNumber: "108",
      sha: "abcd123",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-108/e2e-accuracy/",
    });
    expect(md).not.toContain("\r");
    expect(md).not.toContain("<script>");
    expect(md).toContain("`x\\\\ \\[link\\](https://evil.example)&lt;script&gt;alert(1)&lt;/script&gt;`");
    // Dynamic metric name in Details is wrapped in an inline code span with escaped backslash + pipe
    expect(md).toContain("added metrics: `**bold**\\\\\\|https://evil.example`");
  });

  it("rejects duplicate cell_id, unsupported verdict, and non-finite relative_error (R2-P1-4)", () => {
    const dup = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    dup.cells.push({ ...dup.cells[0], verdict: "PASS" });
    expect(() => validateReadingsDocument(dup, "head")).toThrow(/duplicate cell_id/i);
    expect(() => generatePrDiffMarkdown(FIXED_PUBLISHED_READINGS, dup)).toThrow(/duplicate cell_id/i);

    const badVerdict = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    badVerdict.cells[0].verdict = "**INJECTED** https://evil.example";
    expect(() => generatePrDiffMarkdown(FIXED_PUBLISHED_READINGS, badVerdict)).toThrow(/unsupported verdict/i);

    const badMetric = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    badMetric.cells[0].gated.ttft_ms.relative_error = Number.NaN;
    expect(() => validateReadingsDocument(badMetric, "head")).toThrow(/finite number/i);
  });

  it("rejects non-string description/platform and duplicate matrix cell_id, and parser guards non-strings (R3-P1-3)", () => {
    const objDesc = { ...JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS)), description: { bad: 1 } };
    expect(() => validateReadingsDocument(objDesc, "head")).toThrow(/'description' must be a string/i);

    const objPlat = { ...JSON.parse(JSON.stringify(FIXED_SCENARIO_MATRIX)), platform: { bad: 1 } };
    expect(() => validateMatrixDocument(objPlat, "matrix")).toThrow(/'platform' must be a string/i);

    const dupMatrix = JSON.parse(JSON.stringify(FIXED_SCENARIO_MATRIX));
    dupMatrix.cells.push({ ...dupMatrix.cells[0] });
    expect(() => validateMatrixDocument(dupMatrix, "matrix")).toThrow(/duplicate matrix cell_id/i);

    // Defensive parser guard ensures non-string description/platform never reach JSX
    const parsed = parseCalibrationDataset(objDesc as never, objPlat as never);
    expect(parsed.description).toBe("");
    expect(parsed.platform).toBe("H200");
  });

  it("rejects malformed nested CellInspector fields in validate-data.mjs (R4-P1-2)", () => {
    const badManifest = JSON.parse(JSON.stringify(FIXED_SCENARIO_MATRIX));
    const firstCase = Object.keys(badManifest.cases)[0];
    badManifest.cases[firstCase].manifest = { path: "m.json", sha256: 42 };
    expect(() => validateMatrixDocument(badManifest, "matrix")).toThrow(/'sha256' must be a string/i);

    const badRequestsN = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    badRequestsN.cells[0].gated.ttft_ms.requests_n = { bad: 1 };
    expect(() => validateReadingsDocument(badRequestsN, "head")).toThrow(/'requests_n' must be a finite number/i);

    const badGaps = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    badGaps.cells[0].coverage = { class: "outside_profile", gaps: [null], checked_runs: ["r1"] };
    expect(() => validateReadingsDocument(badGaps, "head")).toThrow(/coverage gap entry must be a plain object/i);

    const badCheckedRuns = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    badCheckedRuns.cells[0].coverage = { class: "in_profile", gaps: [], checked_runs: [123] };
    expect(() => validateReadingsDocument(badCheckedRuns, "head")).toThrow(/'checked_runs' entries must be strings/i);

    const badShare = JSON.parse(JSON.stringify(FIXED_PUBLISHED_READINGS));
    badShare.cells[0].vllm_window_share = { split: "not-a-number" };
    expect(() => validateReadingsDocument(badShare, "head")).toThrow(/vllm_window_share\.split/i);
  });

  it("omits BASE scenario_matrix.json in sync-data.mjs when EXTRA_BASE_MATRIX is unset in isolated temp copy (R3-P1-2 / R4-P2-2)", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cal-sync-test-"));
    try {
      const headReadings = path.join(tmpDir, "head_readings.json");
      const headMatrix = path.join(tmpDir, "head_matrix.json");
      const baseReadings = path.join(tmpDir, "base_readings.json");
      fs.writeFileSync(headReadings, JSON.stringify(FIXED_PUBLISHED_READINGS));
      fs.writeFileSync(headMatrix, JSON.stringify(FIXED_SCENARIO_MATRIX));
      fs.writeFileSync(baseReadings, JSON.stringify(FIXED_PUBLISHED_READINGS));

      // Run sync-data.mjs from an isolated temp directory so repo ui/calibration/public/data is never mutated.
      const repoCalRoot = path.resolve(__dirname, "..", "..");
      const isolatedCalRoot = path.join(tmpDir, "ui", "calibration");
      const isolatedScriptsDir = path.join(isolatedCalRoot, "scripts");
      fs.mkdirSync(isolatedScriptsDir, { recursive: true });
      fs.copyFileSync(
        path.join(repoCalRoot, "scripts", "sync-data.mjs"),
        path.join(isolatedScriptsDir, "sync-data.mjs"),
      );
      fs.copyFileSync(
        path.join(repoCalRoot, "scripts", "validate-data.mjs"),
        path.join(isolatedScriptsDir, "validate-data.mjs"),
      );

      const baseId = "main";
      const baseDir = path.join(isolatedCalRoot, "public", "data", "history", baseId);
      // Plant a stale scenario_matrix.json to prove sync-data removes it when EXTRA_BASE_MATRIX is absent
      fs.mkdirSync(baseDir, { recursive: true });
      fs.writeFileSync(path.join(baseDir, "scenario_matrix.json"), "{}");

      execFileSync(process.execPath, [path.join(isolatedScriptsDir, "sync-data.mjs")], {
        cwd: isolatedCalRoot,
        env: {
          ...process.env,
          HEAD_READINGS: headReadings,
          HEAD_MATRIX: headMatrix,
          EXTRA_BASE_ID: baseId,
          EXTRA_BASE_READINGS: baseReadings,
          EXTRA_BASE_MATRIX: "",
          FRONTIER_GIT_SHA: "abc1234",
          FRONTIER_GIT_BRANCH: "pr-test",
        },
        stdio: "pipe",
      });
      expect(fs.existsSync(path.join(baseDir, "published_readings.json"))).toBe(true);
      expect(fs.existsSync(path.join(baseDir, "scenario_matrix.json"))).toBe(false);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

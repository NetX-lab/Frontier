import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { generatePrDiffMarkdown } from "../../scripts/pr-diff-comment.mjs";

const CASES_DIR = path.resolve(
  __dirname,
  "../../../../tests/comparison/e2e_gate/cases",
);

describe("pr-diff-comment.mjs", () => {
  it("reports no regressions for identical snapshots with deep link", () => {
    const base = JSON.parse(
      fs.readFileSync(path.join(CASES_DIR, "published_readings.json"), "utf8"),
    );
    const md = generatePrDiffMarkdown(base, base, {
      prNumber: "101",
      sha: "abcdef1",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-101/e2e-accuracy/",
    });
    expect(md).toContain("No calibration regressions");
    expect(md).toContain("?tab=diff&base=main&head=pr-101&v=abcdef1");
  });

  it("classifies REGRESSION and lists offending cell first", () => {
    const base = JSON.parse(
      fs.readFileSync(path.join(CASES_DIR, "published_readings.json"), "utf8"),
    );
    const head = JSON.parse(JSON.stringify(base));
    head.cells[0].verdict = "FAIL";
    head.cells[0].gated.ttft_ms = { relative_error: 0.15, status: "FAIL" };

    const md = generatePrDiffMarkdown(base, head, {
      prNumber: "102",
      sha: "1234567",
      previewUrl: "https://netx-lab.github.io/Frontier/pr-102/e2e-accuracy/",
    });
    expect(md).toContain("REGRESSION");
    expect(md).toContain("e2e_c1_dense_coloc/qps2");
    expect(md).toContain("PASS → FAIL");
  });

  it("detects non-peak metric DRIFT in PR Markdown comment", () => {
    const base = JSON.parse(
      fs.readFileSync(path.join(CASES_DIR, "published_readings.json"), "utf8"),
    );
    const head = JSON.parse(JSON.stringify(base));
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
    const base = JSON.parse(
      fs.readFileSync(path.join(CASES_DIR, "published_readings.json"), "utf8"),
    );
    const head = JSON.parse(JSON.stringify(base));
    const cellId = "e2e_c4_moe_pdd/qps2";
    const baseCell = base.cells.find((c: { cell_id: string }) => c.cell_id === cellId);
    const headCell = head.cells.find((c: { cell_id: string }) => c.cell_id === cellId);
    expect(baseCell.verdict).toBe("FAIL");
    expect(headCell.verdict).toBe("FAIL");
    // Peak (ttft_ms) stays identical, so peak delta is 0. A secondary metric rises by 6%.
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
});

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { parseCalibrationDataset } from "../data/parser";
import { diffDatasets } from "../data/diff";
import { MatrixView } from "../views/MatrixView";
import { CellInspector } from "../views/CellInspector";
import { DiffView } from "../views/DiffView";
import { OverviewView } from "../views/OverviewView";
import { ModePoolsView } from "../views/ModePoolsView";
import type { RawPublishedReadings, RawScenarioMatrix } from "../data/types";
import { FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX } from "./fixtures";

const CASES_DIR = path.resolve(
  __dirname,
  "../../../../tests/comparison/e2e_gate/cases",
);

function loadFixedDataset() {
  return {
    readings: FIXED_PUBLISHED_READINGS,
    matrix: FIXED_SCENARIO_MATRIX,
    dataset: parseCalibrationDataset(FIXED_PUBLISHED_READINGS, FIXED_SCENARIO_MATRIX),
  };
}

function loadLiveDataset() {
  const readings = JSON.parse(
    fs.readFileSync(path.join(CASES_DIR, "published_readings.json"), "utf8"),
  ) as RawPublishedReadings;
  const matrix = JSON.parse(
    fs.readFileSync(path.join(CASES_DIR, "scenario_matrix.json"), "utf8"),
  ) as RawScenarioMatrix;
  return { readings, matrix, dataset: parseCalibrationDataset(readings, matrix) };
}

describe("Track A calibration views", () => {
  it("renders OverviewView exact KPIs and priority failures on fixed fixture", () => {
    const { dataset } = loadFixedDataset();
    const onInspect = vi.fn();
    render(
      <OverviewView
        dataset={dataset}
        history={[]}
        onInspectCell={onInspect}
        resolvedTheme="light"
      />,
    );
    expect(screen.getByText("50.0%")).toBeInTheDocument();
    expect(screen.getAllByText("20.80%").length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/e2e_c4_moe_pdd\/qps75/).length).toBeGreaterThanOrEqual(1);
  });

  it("renders OverviewView KPIs matching live source JSON readings", () => {
    const { readings, dataset } = loadLiveDataset();
    const passCount = readings.cells.filter((c) => c.verdict === "PASS").length;
    const expectedPassRate = `${((passCount / readings.cells.length) * 100).toFixed(1)}%`;
    render(
      <OverviewView
        dataset={dataset}
        history={[]}
        onInspectCell={() => {}}
        resolvedTheme="light"
      />,
    );
    expect(screen.getByText(expectedPassRate)).toBeInTheDocument();
  });

  it("renders MatrixView with case groups, OUT! badges, and verdict filter", () => {
    const { dataset } = loadFixedDataset();
    const onSelect = vi.fn();
    render(
      <MatrixView
        dataset={dataset}
        selectedCellId={null}
        onSelectCell={onSelect}
        filters={{ arch: "ALL", gate: "ALL", coverage: "ALL", verdict: "ALL", search: "" }}
        onFilterChange={() => {}}
        onResetFilters={() => {}}
      />,
    );

    expect(screen.getAllByText("OUT!").length).toBe(1);
    expect(screen.getByText("e2e_c4_moe_pdd")).toBeInTheDocument();
    fireEvent.click(screen.getByText("qps75"));
    expect(onSelect).toHaveBeenCalledWith("e2e_c4_moe_pdd/qps75");
  });

  it("recomputes group header pass counts when verdict filter is active", () => {
    const { dataset } = loadFixedDataset();
    render(
      <MatrixView
        dataset={dataset}
        selectedCellId={null}
        onSelectCell={() => {}}
        filters={{ arch: "ALL", gate: "ALL", coverage: "ALL", verdict: "FAIL", search: "" }}
        onFilterChange={() => {}}
        onResetFilters={() => {}}
      />,
    );

    expect(screen.queryByText("3/3 PASS")).not.toBeInTheDocument();
    expect(screen.getByText("0/2 PASS")).toBeInTheDocument();
  });

  it("renders CellInspector DPxPP Mode-Pool Inspector for fixed c2p/qps17", () => {
    const { dataset } = loadFixedDataset();
    const c2p17 = dataset.cells.find(
      (c) => c.cellId === "e2e_c2p_moe_coloc_ep2_tp1_dp2_pp2/qps17",
    )!;
    render(
      <CellInspector
        cell={c2p17}
        onClose={() => {}}
        resolvedTheme="light"
      />,
    );
    expect(screen.getByText(/DP×PP Mode-Pool Inspector/i)).toBeInTheDocument();
    expect(screen.getByText("split.tpot_ms")).toBeInTheDocument();
    expect(screen.getByText("14.25%")).toBeInTheDocument();
  });

  it("renders ModePoolsView aggregating all dp_pp_pairs cells from live readings", () => {
    const { readings, dataset } = loadLiveDataset();
    const dpCount = readings.cells.filter((c) => c.gate === "dp_pp_pairs").length;
    render(
      <ModePoolsView
        dataset={dataset}
        onInspectCell={() => {}}
        resolvedTheme="light"
      />,
    );
    expect(screen.getByText(new RegExp(`${dpCount} DP×PP Cells`, "i"))).toBeInTheDocument();
  });

  it("renders DiffView flagging removed gated metrics and in_profile -> outside_profile changes", () => {
    const { readings, matrix, dataset: base } = loadFixedDataset();
    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(readings));
    delete mutated.cells[0].gated.tpot_ms;
    mutated.cells[2].coverage = { class: "outside_profile", gaps: [], checked_runs: ["x4"] };
    const head = parseCalibrationDataset(mutated, matrix);
    const diff = diffDatasets(base, head);

    render(
      <DiffView
        baseLabel="main"
        headLabel="pr-99"
        diff={diff}
        snapshots={[]}
        baseId="latest"
        headId="uploaded"
        onChangeBase={() => {}}
        onChangeHead={() => {}}
        onUploadFile={() => {}}
        uploadError={null}
      />,
    );
    expect(screen.getByText("removed metric: tpot_ms")).toBeInTheDocument();
    expect(screen.getByText("in_profile → outside_profile")).toBeInTheDocument();
    expect(screen.queryByText("No calibration differences detected")).not.toBeInTheDocument();
  });

  it("marks comparison unavailable when base snapshot is missing or fails to load", () => {
    const { rerender } = render(
      <DiffView
        baseLabel="main"
        headLabel="pr-99"
        diff={null}
        snapshots={[]}
        baseId="main"
        headId="pr-99"
        onChangeBase={() => {}}
        onChangeHead={() => {}}
        onUploadFile={() => {}}
        uploadError={null}
      />,
    );
    expect(screen.getByText("Comparison unavailable")).toBeInTheDocument();
    expect(screen.queryByText("No calibration differences detected")).not.toBeInTheDocument();

    rerender(
      <DiffView
        baseLabel="main"
        headLabel="uploaded.json"
        diff={null}
        snapshots={[]}
        baseId="latest"
        headId="uploaded"
        onChangeBase={() => {}}
        onChangeHead={() => {}}
        onUploadFile={() => {}}
        uploadError={null}
        loadError="Unable to load base snapshot 'main': 404"
      />,
    );
    expect(screen.getByText("Comparison unavailable")).toBeInTheDocument();
    expect(screen.getByText(/Unable to load base snapshot 'main'/)).toBeInTheDocument();
    expect(screen.queryByText("No calibration differences detected")).not.toBeInTheDocument();
  });

  it("sorts missing numeric metrics after present values even in ascending order", () => {
    const { readings, matrix } = loadFixedDataset();
    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(readings));
    const c1 = mutated.cells.filter((c) => c.cell_id.startsWith("e2e_c1_dense_coloc/")).slice(0, 3);
    c1[0].gated.request_e2e_time_ms = { relative_error: 0.08, status: "PASS" };
    delete c1[1].gated.request_e2e_time_ms;
    c1[2].gated.request_e2e_time_ms = { relative_error: 0.02, status: "PASS" };
    mutated.cells = c1;
    const ds = parseCalibrationDataset(mutated, matrix);

    const { container } = render(
      <MatrixView
        dataset={ds}
        selectedCellId={null}
        onSelectCell={() => {}}
        filters={{ arch: "ALL", gate: "ALL", coverage: "ALL", verdict: "ALL", search: "" }}
        onFilterChange={() => {}}
        onResetFilters={() => {}}
      />,
    );

    const e2eHeader = screen.getByText("E2E");
    fireEvent.click(e2eHeader);
    fireEvent.click(e2eHeader);

    const bodyRows = Array.from(container.querySelectorAll("tbody tr")).slice(1);
    const labels = bodyRows.map((tr) => tr.textContent || "");
    expect(labels[0]).toContain(c1[2].cell_id.split("/")[1]);
    expect(labels[1]).toContain(c1[0].cell_id.split("/")[1]);
    expect(labels[2]).toContain(c1[1].cell_id.split("/")[1]);
  });
});

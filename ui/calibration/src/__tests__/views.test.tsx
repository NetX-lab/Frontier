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

const CASES_DIR = path.resolve(
  __dirname,
  "../../../../tests/comparison/e2e_gate/cases",
);

function loadRealDataset() {
  const readings = JSON.parse(
    fs.readFileSync(path.join(CASES_DIR, "published_readings.json"), "utf8"),
  ) as RawPublishedReadings;
  const matrix = JSON.parse(
    fs.readFileSync(path.join(CASES_DIR, "scenario_matrix.json"), "utf8"),
  ) as RawScenarioMatrix;
  return { readings, matrix, dataset: parseCalibrationDataset(readings, matrix) };
}

describe("Track A calibration views", () => {
  it("renders OverviewView KPIs and priority failures", () => {
    const { dataset } = loadRealDataset();
    const onInspect = vi.fn();
    render(
      <OverviewView
        dataset={dataset}
        history={[]}
        onInspectCell={onInspect}
        resolvedTheme="light"
      />,
    );
    expect(screen.getByText("81.8%")).toBeInTheDocument();
    expect(screen.getAllByText("20.80%").length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/e2e_c4_moe_pdd\/qps75/).length).toBeGreaterThanOrEqual(1);
  });

  it("renders MatrixView with 6 case groups, OUT! badges, and verdict filter", () => {
    const { dataset } = loadRealDataset();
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

    expect(screen.getAllByText("OUT!").length).toBe(2);
    expect(screen.getByText("e2e_c4_moe_pdd")).toBeInTheDocument();
    fireEvent.click(screen.getByText("qps75"));
    expect(onSelect).toHaveBeenCalledWith("e2e_c4_moe_pdd/qps75");
  });

  it("recomputes group header pass counts when verdict filter is active", () => {
    const { dataset } = loadRealDataset();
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

    expect(screen.queryByText("2/2 PASS")).not.toBeInTheDocument();
    expect(screen.getAllByText("0/2 PASS").length).toBe(2);
  });

  it("renders CellInspector DPxPP Mode-Pool Inspector for c2p/qps17", () => {
    const { dataset } = loadRealDataset();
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

  it("renders ModePoolsView aggregating all 7 dp_pp_pairs cells", () => {
    const { dataset } = loadRealDataset();
    render(
      <ModePoolsView
        dataset={dataset}
        onInspectCell={() => {}}
        resolvedTheme="light"
      />,
    );
    expect(screen.getByText(/7 DP×PP Cells/i)).toBeInTheDocument();
  });

  it("renders DiffView sorting REGRESSION rows first", () => {
    const { readings, matrix, dataset: base } = loadRealDataset();
    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(readings));
    mutated.cells[0].verdict = "FAIL";
    mutated.cells[0].gated.ttft_ms = { relative_error: 0.145, status: "FAIL" };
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
    expect(screen.getByText("REGRESSION")).toBeInTheDocument();
    expect(screen.getByText("e2e_c1_dense_coloc/qps2")).toBeInTheDocument();
  });

  it("renders the load error banner without the no-differences empty state", () => {
    render(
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
        loadError="Uploaded snapshot is not persisted across page reloads. Please re-upload your local published_readings.json file."
      />,
    );
    expect(screen.getByText("Failed to load comparison snapshot")).toBeInTheDocument();
    expect(
      screen.getByText(/Uploaded snapshot is not persisted across page reloads/),
    ).toBeInTheDocument();
    expect(screen.queryByText("No calibration differences detected")).not.toBeInTheDocument();
  });

  it("sorts missing numeric metrics after present values even in ascending order", () => {
    const { readings, matrix } = loadRealDataset();
    const mutated: RawPublishedReadings = JSON.parse(JSON.stringify(readings));
    // Keep only one case with 3 cells where one cell lacks e2e metric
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
    // 1st click: desc -> 8%, 2%, null
    fireEvent.click(e2eHeader);
    // 2nd click: asc -> 2%, 8%, null (null stays last!)
    fireEvent.click(e2eHeader);

    const bodyRows = Array.from(container.querySelectorAll("tbody tr")).slice(1);
    const labels = bodyRows.map((tr) => tr.textContent || "");
    expect(labels[0]).toContain(c1[2].cell_id.split("/")[1]);
    expect(labels[1]).toContain(c1[0].cell_id.split("/")[1]);
    expect(labels[2]).toContain(c1[1].cell_id.split("/")[1]);
  });
});

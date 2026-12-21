import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, renderHook, act } from "@testing-library/react";
import {
  TopBar,
  TabNav,
  KpiStrip,
  StatusBadge,
  CollapsibleMatrix,
  ProvenanceDrawer,
  useThemeMode,
  useUrlQueryState,
} from "../index";

describe("@frontier/ui-shared", () => {
  beforeEach(() => {
    window.history.replaceState({}, "", "/");
    localStorage.clear();
    document.documentElement.removeAttribute("data-theme");
  });

  it("renders KpiStrip with semantic tones and sublabels", () => {
    render(
      <KpiStrip
        items={[
          { label: "Claimed Cells", value: "22", sublabel: "6 cases" },
          { label: "Pass Rate", value: "81.8%", sublabel: "18/22", tone: "success" },
          { label: "In-Profile", value: "20 / 22", tone: "warning" },
          { label: "Peak Error", value: "20.80%", tone: "danger" },
        ]}
      />,
    );
    expect(screen.getByText("Claimed Cells")).toBeInTheDocument();
    expect(screen.getByText("81.8%")).toBeInTheDocument();
    expect(screen.getByText("20.80%")).toBeInTheDocument();
  });

  it("renders StatusBadge and TopBar + TabNav interactions", () => {
    const onTab = vi.fn();
    const onTheme = vi.fn();
    render(
      <div>
        <TopBar
          brandTitle="Frontier"
          brandSubtitle="E2E Accuracy Overview"
          themeMode="system"
          onThemeChange={onTheme}
        />
        <TabNav
          tabs={[
            { id: "overview", label: "Overview" },
            { id: "matrix", label: "Scenario Matrix", badge: "22" },
          ]}
          activeTab="overview"
          onChange={onTab}
        />
        <StatusBadge label="OUT!" tone="warning" />
      </div>,
    );
    expect(screen.getByText("OUT!")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /Scenario Matrix/i }));
    expect(onTab).toHaveBeenCalledWith("matrix");
    fireEvent.change(screen.getByLabelText("Theme"), { target: { value: "dark" } });
    expect(onTheme).toHaveBeenCalledWith("dark");
  });

  it("expands and collapses groups in CollapsibleMatrix and fires onRowClick", () => {
    const onRowClick = vi.fn();
    render(
      <CollapsibleMatrix
        columns={[
          { key: "id", label: "Cell" },
          { key: "err", label: "TTFT", align: "right" },
        ]}
        groups={[
          {
            id: "g1",
            rows: [
              { id: "r1", err: "0.96%" },
              { id: "r2", err: "11.02%" },
            ],
          },
        ]}
        getRowKey={(r) => r.id}
        renderGroupHeader={(g) => (
          <>
            <td colSpan={2}>Group {g.id}</td>
          </>
        )}
        renderRow={(r) => (
          <>
            <td>{r.id}</td>
            <td>{r.err}</td>
          </>
        )}
        onRowClick={onRowClick}
      />,
    );

    expect(screen.getByText("r1")).toBeInTheDocument();
    fireEvent.click(screen.getByText("r1"));
    expect(onRowClick).toHaveBeenCalledWith({ id: "r1", err: "0.96%" });

    fireEvent.click(screen.getByRole("button", { name: /toggle group g1/i }));
    expect(screen.queryByText("r1")).not.toBeInTheDocument();
  });

  it("syncs query parameters via useUrlQueryState", () => {
    window.history.replaceState({}, "", "/?tab=matrix&verdict=FAIL");
    const { result } = renderHook(() =>
      useUrlQueryState({ tab: "overview", verdict: "ALL", cell: "" }),
    );
    expect(result.current[0]).toEqual({ tab: "matrix", verdict: "FAIL", cell: "" });

    act(() => {
      result.current[1]({ cell: "c4/qps75" });
    });
    expect(window.location.search).toContain("cell=c4%2Fqps75");
    expect(window.location.search).toContain("tab=matrix");
  });

  it("updates document data-theme via useThemeMode", () => {
    const { result } = renderHook(() => useThemeMode());
    act(() => {
      result.current.setMode("dark");
    });
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(localStorage.getItem("frontier-ui-theme")).toBe("dark");
  });

  it("renders ProvenanceDrawer when open and invokes onClose", () => {
    const onClose = vi.fn();
    render(
      <ProvenanceDrawer open title="Cell Inspector" subtitle="c2p/qps17" onClose={onClose}>
        <p>Drawer body</p>
      </ProvenanceDrawer>,
    );
    expect(screen.getByText("Drawer body")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /close/i }));
    expect(onClose).toHaveBeenCalled();
  });
});

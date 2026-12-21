import React, { useMemo } from "react";
import { EChartPanel, EmptyState, StatusBadge } from "@frontier/ui-shared";
import { classifyErrorBand, formatPct } from "../data/parser";
import type { CalibrationDataset } from "../data/types";

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export interface ModePoolsViewProps {
  dataset: CalibrationDataset;
  onInspectCell: (cellId: string) => void;
  resolvedTheme: "light" | "dark";
}

const KNOWN_MODES = ["in_phase", "split", "anti_phase", "double_split"] as const;
const MODE_COLORS: Record<string, string> = {
  in_phase: "#2563eb",
  split: "#059669",
  anti_phase: "#d97706",
  double_split: "#7c3aed",
};

export const ModePoolsView: React.FC<ModePoolsViewProps> = ({
  dataset,
  onInspectCell,
  resolvedTheme,
}) => {
  const dpCells = useMemo(
    () => dataset.cells.filter((c) => c.gate === "dp_pp_pairs" && c.dpPp),
    [dataset.cells],
  );

  const shareChartOption = useMemo(() => {
    const shortCell = (id: string) =>
      id
        .replace(/^e2e_/, "")
        .replace(/_moe_coloc_/, "_")
        .replace(/_dp2_pp2\//, "/");
    const labels = dpCells.map((c) => shortCell(c.cellId));
    return {
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params: Array<{ dataIndex: number; seriesName: string; value: number; marker: string }>) => {
          const idx = params[0]?.dataIndex ?? 0;
          const title = escapeHtml(dpCells[idx]?.cellId ?? "");
          return [
            `<strong>${title}</strong>`,
            ...params
              .filter((p) => p.value > 0)
              .map((p) => `${p.marker} ${escapeHtml(p.seriesName)}: <strong>${p.value}%</strong>`),
          ].join("<br/>");
        },
      },
      legend: { bottom: 2, textStyle: { fontSize: 11 } },
      grid: { top: 36, left: 56, right: 24, bottom: 90 },
      xAxis: { type: "category", data: labels, axisLabel: { fontSize: 11, rotate: 18, interval: 0 } },
      yAxis: {
        type: "value",
        max: 100,
        name: "vLLM Window Share (%)",
        nameGap: 14,
        nameTextStyle: { align: "left" },
      },
      series: KNOWN_MODES.map((mode) => ({
        name: mode,
        type: "bar",
        stack: "modes",
        itemStyle: { color: MODE_COLORS[mode] },
        data: dpCells.map((c) =>
          Number(((c.dpPp?.vllmWindowShare[mode] ?? 0) * 100).toFixed(1)),
        ),
      })),
    };
  }, [dpCells]);

  if (dpCells.length === 0) {
    return (
      <EmptyState
        title="No dp_pp_pairs cells in this snapshot"
        description="DP×PP phase-mode pool analysis applies only to cells gated with dp_pp_pairs."
      />
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
      <section className="fr-card" style={{ padding: "14px 16px" }}>
        <h2 style={{ margin: "0 0 8px", fontSize: "14px", fontWeight: 700 }}>
          DP×PP Phase-Mode Window Share Across {dpCells.length} DP×PP Cells
        </h2>
        <EChartPanel option={shareChartOption} height={310} resolvedTheme={resolvedTheme} />
      </section>

      <section className="fr-card" style={{ padding: "14px 16px", overflowX: "auto" }}>
        <h2 style={{ margin: "0 0 10px", fontSize: "14px", fontWeight: 700 }}>
          Gated Phase-Mode Pools (≥20 Matched Requests Rule)
        </h2>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12.5px" }}>
          <thead>
            <tr
              style={{
                borderBottom: "1px solid var(--fr-border)",
                color: "var(--fr-text-secondary)",
                textAlign: "left",
              }}
            >
              <th style={{ padding: "7px 10px" }}>Cell</th>
              <th style={{ padding: "7px 10px" }}>Outcome</th>
              <th style={{ padding: "7px 10px" }}>Gated Pools</th>
              <th style={{ padding: "7px 10px" }}>Ungated Ref. Modes</th>
              <th style={{ padding: "7px 10px", textAlign: "right" }}>Verdict</th>
            </tr>
          </thead>
          <tbody>
            {dpCells.map((cell) => {
              const dp = cell.dpPp!;
              return (
                <tr
                  key={cell.cellId}
                  onClick={() => onInspectCell(cell.cellId)}
                  style={{
                    borderBottom: "1px solid var(--fr-border)",
                    cursor: "pointer",
                  }}
                >
                  <td className="fr-mono" style={{ padding: "8px 10px", fontWeight: 600 }}>
                    {cell.cellId}
                  </td>
                  <td className="fr-mono" style={{ padding: "8px 10px" }}>
                    {dp.modeOutcome}
                  </td>
                  <td style={{ padding: "8px 10px" }}>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {dp.modePools.map((pool) => {
                        const band = classifyErrorBand(pool.relativeError);
                        const tone =
                          band === "crimson"
                            ? "danger"
                            : band === "amber"
                              ? "warning"
                              : "success";
                        return (
                          <StatusBadge
                            key={pool.key}
                            label={`${pool.key}: ${formatPct(pool.relativeError)} (n=${pool.requestsN ?? "?"})`}
                            tone={tone}
                          />
                        );
                      })}
                    </div>
                  </td>
                  <td style={{ padding: "8px 10px" }}>
                    {dp.hasUngatedReferenceModes ? (
                      <StatusBadge
                        label={dp.referenceModesWithoutGatedPairs.join(", ")}
                        tone="warning"
                      />
                    ) : (
                      <span style={{ color: "var(--fr-text-muted)" }}>None</span>
                    )}
                  </td>
                  <td style={{ padding: "8px 10px", textAlign: "right" }}>
                    <StatusBadge
                      label={cell.verdict}
                      tone={
                        cell.verdict === "PASS"
                          ? "success"
                          : cell.verdict === "FAIL"
                            ? "danger"
                            : "warning"
                      }
                    />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
    </div>
  );
};

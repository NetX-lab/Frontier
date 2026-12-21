import React, { useMemo } from "react";
import { AlertTriangle, ArrowUpRight, CheckCircle2 } from "lucide-react";
import { EChartPanel, KpiStrip, StatusBadge } from "@frontier/ui-shared";
import { classifyErrorBand, formatPct } from "../data/parser";
import type { CalibrationDataset, SnapshotManifest } from "../data/types";

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export interface OverviewViewProps {
  dataset: CalibrationDataset;
  history: SnapshotManifest[];
  onInspectCell: (cellId: string) => void;
  resolvedTheme: "light" | "dark";
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  dataset,
  history,
  onInspectCell,
  resolvedTheme,
}) => {
  const { summary, cases, cells } = dataset;

  const platformShort = dataset.platform.split(",")[0].trim() || "H200";

  const kpiItems = useMemo(
    () => [
      {
        label: `Claimed ${platformShort} Cells`,
        value: String(summary.totalCells),
        sublabel: `${cases.length} cases · ${summary.excludedCount} excluded`,
        tone: "neutral" as const,
      },
      {
        label: "Overall Pass Rate",
        value: `${(summary.passRate * 100).toFixed(1)}%`,
        sublabel: `${summary.passCount}/${summary.totalCells} PASS · ${summary.failCount} FAIL`,
        tone: summary.failCount === 0 ? ("success" as const) : ("warning" as const),
      },
      {
        label: "In-Profile Coverage",
        value: `${summary.inProfileCount} / ${summary.totalCells}`,
        sublabel:
          summary.outsideProfileCount > 0
            ? `${summary.outsideProfileCount} outside_profile flagged OUT!`
            : "All cells strictly in_profile",
        tone: summary.outsideProfileCount > 0 ? ("warning" as const) : ("success" as const),
      },
      {
        label: "Peak Gated Rel. Error",
        value: formatPct(summary.peakError),
        sublabel: summary.peakCellId
          ? `${summary.peakCellId} (${summary.peakMetric})`
          : "No gated metrics",
        tone:
          summary.peakError > 0.1
            ? ("danger" as const)
            : summary.peakError >= 0.05
              ? ("warning" as const)
              : ("success" as const),
      },
    ],
    [summary, cases.length, platformShort],
  );

  const archOption = useMemo(() => {
    const shortCase = (id: string) =>
      id
        .replace(/^e2e_/, "")
        .replace("_moe_coloc_", "_moe_")
        .replace("_dense_coloc", "_dense")
        .replace("_dense_pdd", "_pdd")
        .replace("_moe_pdd", "_moe_pdd");
    const byCase = cases.map((g) => ({
      fullName: g.caseId,
      name: shortCase(g.caseId),
      passRate: g.rows.length > 0 ? Number(((g.passCount / g.rows.length) * 100).toFixed(1)) : 0,
      peakPct: g.peakError !== null ? Number((g.peakError * 100).toFixed(2)) : 0,
    }));
    return {
      tooltip: {
        trigger: "axis",
        formatter: (params: Array<{ dataIndex: number; seriesName: string; value: number; marker: string }>) => {
          const idx = params[0]?.dataIndex ?? 0;
          const title = escapeHtml(byCase[idx]?.fullName ?? "");
          return [
            `<strong>${title}</strong>`,
            ...params.map(
              (p) => `${p.marker} ${escapeHtml(p.seriesName)}: <strong>${p.value}%</strong>`,
            ),
          ].join("<br/>");
        },
      },
      legend: { bottom: 2, textStyle: { fontSize: 11 } },
      grid: { top: 38, left: 54, right: 54, bottom: 86 },
      xAxis: {
        type: "category",
        data: byCase.map((x) => x.name),
        axisLabel: { fontSize: 10.5, rotate: 22, interval: 0 },
      },
      yAxis: [
        { type: "value", name: "Peak Error (%)", nameGap: 14, min: 0 },
        { type: "value", name: "Pass Rate (%)", nameGap: 14, min: 0, max: 100 },
      ],
      series: [
        {
          name: "Peak Gated Error (%)",
          type: "bar",
          data: byCase.map((x) => ({
            value: x.peakPct,
            itemStyle: {
              color:
                x.peakPct > 10 ? "#dc2626" : x.peakPct >= 5 ? "#d97706" : "#059669",
            },
          })),
          markLine: {
            silent: true,
            symbol: "none",
            data: [{ yAxis: 10, name: "10% Gate" }],
            lineStyle: { color: "#dc2626", type: "dashed", width: 1.5 },
            label: { position: "insideStartTop", formatter: "10% gate", fontSize: 10.5, color: "#dc2626" },
          },
        },
        {
          name: "Pass Rate (%)",
          type: "line",
          yAxisIndex: 1,
          smooth: true,
          data: byCase.map((x) => x.passRate),
          itemStyle: { color: "#2563eb" },
        },
      ],
    };
  }, [cases]);

  const trendSnapshots = useMemo(() => {
    const archived = history.filter((s) => s.id !== "latest");
    const latest = history.find((s) => s.id === "latest");
    const list = [...archived];
    if (
      latest &&
      !archived.some(
        (a) => a.commitSha === latest.commitSha && a.timestamp === latest.timestamp,
      )
    ) {
      list.unshift(latest);
    }
    return list.reverse();
  }, [history]);

  const trendOption = useMemo(() => {
    const ordered = trendSnapshots;
    const labels =
      ordered.length > 0
        ? ordered.map((s) => s.commitSha || s.id)
        : ["current"];
    const passRates =
      ordered.length > 0
        ? ordered.map((s) =>
            s.summary.totalCells > 0
              ? Number(((s.summary.passCount / s.summary.totalCells) * 100).toFixed(1))
              : 0,
          )
        : [Number((summary.passRate * 100).toFixed(1))];
    const peakErrs =
      ordered.length > 0
        ? ordered.map((s) => Number((s.summary.peakError * 100).toFixed(2)))
        : [Number((summary.peakError * 100).toFixed(2))];

    return {
      tooltip: { trigger: "axis" },
      legend: { bottom: 2, textStyle: { fontSize: 11 } },
      grid: { top: 38, left: 54, right: 54, bottom: 52 },
      xAxis: { type: "category", data: labels, axisLabel: { fontSize: 11 } },
      yAxis: [
        { type: "value", name: "Pass Rate (%)", nameGap: 14, min: 0, max: 100 },
        { type: "value", name: "Peak Error (%)", nameGap: 14, min: 0 },
      ],
      series: [
        {
          name: "Pass Rate (%)",
          type: "line",
          data: passRates,
          itemStyle: { color: "#059669" },
          symbolSize: 7,
        },
        {
          name: "Peak Error (%)",
          type: "line",
          yAxisIndex: 1,
          data: peakErrs,
          itemStyle: { color: "#dc2626" },
          symbolSize: 7,
          markLine: {
            silent: true,
            symbol: "none",
            data: [{ yAxis: 10 }],
            lineStyle: { color: "#dc2626", type: "dashed" },
            label: { position: "insideEndTop", formatter: "10% gate", fontSize: 10.5, color: "#dc2626" },
          },
        },
      ],
    };
  }, [trendSnapshots, summary]);

  const triageCells = useMemo(
    () =>
      cells
        .filter(
          (c) =>
            c.verdict !== "PASS" ||
            c.coverageClass === "outside_profile" ||
            c.dpPp?.hasUngatedReferenceModes,
        )
        .sort((a, b) => (b.peakError ?? -1) - (a.peakError ?? -1)),
    [cells],
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <KpiStrip items={kpiItems} />

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(420px, 1fr))",
          gap: "16px",
        }}
      >
        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <h2 style={{ margin: "0 0 8px", fontSize: "14px", fontWeight: 700 }}>
            Peak Gated Relative Error &amp; Pass Rate by Scenario Case
          </h2>
          <EChartPanel option={archOption} height={300} resolvedTheme={resolvedTheme} />
        </section>

        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <h2 style={{ margin: "0 0 8px", fontSize: "14px", fontWeight: 700 }}>
            Snapshot History Trend ({Math.max(trendSnapshots.length, 1)} snapshot
            {Math.max(trendSnapshots.length, 1) === 1 ? "" : "s"})
          </h2>
          <EChartPanel option={trendOption} height={300} resolvedTheme={resolvedTheme} />
        </section>
      </div>

      <section className="fr-card" style={{ padding: "14px 16px" }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            marginBottom: "10px",
          }}
        >
          <h2
            style={{
              margin: 0,
              fontSize: "14px",
              fontWeight: 700,
              display: "inline-flex",
              alignItems: "center",
              gap: 8,
            }}
          >
            {triageCells.length > 0 ? (
              <AlertTriangle size={16} style={{ color: "var(--fr-warning)" }} />
            ) : (
              <CheckCircle2 size={16} style={{ color: "var(--fr-success)" }} />
            )}
            Priority Triage: FAIL, Outside-Profile &amp; Ungated DP×PP Reference Modes (
            {triageCells.length})
          </h2>
        </div>

        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px" }}>
            <thead>
              <tr
                style={{
                  borderBottom: "1px solid var(--fr-border)",
                  color: "var(--fr-text-secondary)",
                  textAlign: "left",
                }}
              >
                <th style={{ padding: "7px 10px" }}>Cell ID</th>
                <th style={{ padding: "7px 10px" }}>Gate</th>
                <th style={{ padding: "7px 10px" }}>Coverage</th>
                <th style={{ padding: "7px 10px", textAlign: "right" }}>Peak Error</th>
                <th style={{ padding: "7px 10px" }}>Peak Metric</th>
                <th style={{ padding: "7px 10px" }}>Verdict / Flags</th>
                <th style={{ padding: "7px 10px", textAlign: "right" }}>Action</th>
              </tr>
            </thead>
            <tbody>
              {triageCells.map((cell) => {
                const band = classifyErrorBand(cell.peakError);
                return (
                  <tr
                    key={cell.cellId}
                    style={{ borderBottom: "1px solid var(--fr-border)" }}
                  >
                    <td className="fr-mono" style={{ padding: "8px 10px", fontWeight: 500 }}>
                      {cell.cellId}
                    </td>
                    <td className="fr-mono" style={{ padding: "8px 10px" }}>
                      {cell.gate}
                    </td>
                    <td style={{ padding: "8px 10px" }}>
                      {cell.coverageClass === "outside_profile" ? (
                        <StatusBadge label="OUT!" tone="warning" title="outside_profile" />
                      ) : (
                        <StatusBadge label="IN" tone="neutral" />
                      )}
                    </td>
                    <td
                      className={`fr-mono cal-err-${band}`}
                      style={{ padding: "8px 10px", textAlign: "right" }}
                    >
                      {formatPct(cell.peakError)}
                    </td>
                    <td
                      className="fr-mono"
                      style={{ padding: "8px 10px", color: "var(--fr-text-secondary)" }}
                    >
                      {cell.peakMetric ?? "—"}
                    </td>
                    <td style={{ padding: "8px 10px" }}>
                      <div style={{ display: "inline-flex", gap: 6, flexWrap: "wrap" }}>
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
                        {cell.dpPp?.hasUngatedReferenceModes && (
                          <StatusBadge
                            label={`† ${cell.dpPp.referenceModesWithoutGatedPairs.length} ungated ref`}
                            tone="info"
                          />
                        )}
                      </div>
                    </td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>
                      <button
                        type="button"
                        className="fr-btn"
                        onClick={() => onInspectCell(cell.cellId)}
                        style={{ padding: "4px 9px", fontSize: "12px" }}
                      >
                        Inspect
                        <ArrowUpRight size={13} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};

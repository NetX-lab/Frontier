import React, { useMemo } from "react";
import { EChartPanel, ProvenanceDrawer, StatusBadge } from "@frontier/ui-shared";
import { classifyErrorBand, formatPct } from "../data/parser";
import type { NormalizedCell } from "../data/types";

export interface CellInspectorProps {
  cell: NormalizedCell | null;
  onClose: () => void;
  resolvedTheme: "light" | "dark";
}

export const CellInspector: React.FC<CellInspectorProps> = ({
  cell,
  onClose,
  resolvedTheme,
}) => {
  const modeShareOption = useMemo(() => {
    if (!cell?.dpPp) return null;
    const share = cell.dpPp.vllmWindowShare;
    const modes = Object.keys(share);
    if (modes.length === 0) return null;
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { top: 14, left: 86, right: 20, bottom: 26 },
      xAxis: { type: "value", max: 100, axisLabel: { formatter: "{value}%", fontSize: 10 } },
      yAxis: { type: "category", data: modes, axisLabel: { fontSize: 11 } },
      series: [
        {
          name: "vLLM Window Share",
          type: "bar",
          data: modes.map((m) => ({
            value: Number(((share[m] ?? 0) * 100).toFixed(1)),
            itemStyle: {
              color: cell.dpPp!.referenceModesWithoutGatedPairs.includes(m)
                ? "#d97706"
                : "#2563eb",
            },
          })),
        },
      ],
    };
  }, [cell]);

  if (!cell) return null;

  return (
    <ProvenanceDrawer
      open
      title={cell.cellId}
      subtitle={`${cell.modelName} · ${cell.devices} · gate=${cell.gate}`}
      onClose={onClose}
      width={480}
    >
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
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
        <StatusBadge
          label={cell.coverageClass === "outside_profile" ? "OUT! outside_profile" : "in_profile"}
          tone={cell.coverageClass === "outside_profile" ? "warning" : "neutral"}
        />
        <StatusBadge
          label={`routing: ${cell.routingStatus}`}
          tone={cell.routingStatus === "MISMATCH" ? "danger" : "info"}
        />
        <StatusBadge label={cell.architecture} tone="neutral" />
      </div>

      {/* Gated Metrics */}
      <section>
        <h4 style={{ margin: "0 0 6px", fontSize: "12.5px", fontWeight: 700, color: "var(--fr-text-secondary)" }}>
          {cell.gate === "dp_pp_pairs"
            ? "DP×PP Mode-Pool Inspector (≥20 reqs, ≤10% err)"
            : "Gated Metrics (≤10% Relative Error)"}
        </h4>

        {cell.dpPp ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ fontSize: "12px", color: "var(--fr-text-secondary)" }}>
              Mode Outcome: <strong className="fr-mono">{cell.dpPp.modeOutcome}</strong>
              {cell.dpPp.referenceModes.length > 0 && (
                <span>
                  {" "}
                  · Reference Modes:{" "}
                  <span className="fr-mono">{cell.dpPp.referenceModes.join(", ")}</span>
                </span>
              )}
            </div>

            {cell.dpPp.hasUngatedReferenceModes && (
              <div
                style={{
                  padding: "8px 10px",
                  borderRadius: 6,
                  backgroundColor: "var(--fr-warning-bg)",
                  border: "1px solid var(--fr-warning-border)",
                  color: "var(--fr-warning)",
                  fontSize: "12px",
                }}
              >
                <strong>Ungated reference modes:</strong>{" "}
                <span className="fr-mono">
                  {cell.dpPp.referenceModesWithoutGatedPairs.join(", ")}
                </span>{" "}
                had insufficient Frontier/vLLM matched pairs (&lt;20 reqs).
              </div>
            )}

            {cell.dpPp.modePools.length === 0 ? (
              <div style={{ fontSize: "12px", color: "var(--fr-text-muted)" }}>
                No gated mode pools available ({cell.dpPp.modeOutcome}).
              </div>
            ) : (
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px" }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid var(--fr-border)", textAlign: "left" }}>
                    <th style={{ padding: "5px 6px" }}>Pool</th>
                    <th style={{ padding: "5px 6px", textAlign: "right" }}>Rel. Err</th>
                    <th style={{ padding: "5px 6px", textAlign: "right" }}>Reqs / Pairs</th>
                    <th style={{ padding: "5px 6px", textAlign: "right" }}>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {cell.dpPp.modePools.map((pool) => (
                    <tr key={pool.key} style={{ borderBottom: "1px solid var(--fr-border)" }}>
                      <td className="fr-mono" style={{ padding: "5px 6px" }}>
                        {pool.key}
                      </td>
                      <td
                        className={`fr-mono cal-err-${classifyErrorBand(pool.relativeError)}`}
                        style={{ padding: "5px 6px", textAlign: "right" }}
                      >
                        {formatPct(pool.relativeError)}
                      </td>
                      <td
                        className="fr-mono"
                        style={{ padding: "5px 6px", textAlign: "right", color: "var(--fr-text-muted)" }}
                      >
                        {pool.requestsN ?? "—"} / {pool.pairsN ?? "—"}
                      </td>
                      <td style={{ padding: "5px 6px", textAlign: "right" }}>
                        <StatusBadge
                          label={pool.status}
                          tone={pool.status === "PASS" ? "success" : "danger"}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            {modeShareOption && (
              <div>
                <div style={{ fontSize: "11.5px", fontWeight: 600, marginBottom: 4 }}>
                  vLLM Phase-Mode Window Share (amber = ungated ref mode)
                </div>
                <EChartPanel option={modeShareOption} height={150} resolvedTheme={resolvedTheme} />
              </div>
            )}

            {Object.keys(cell.dpPp.cellMetricsReported).length > 0 && (
              <div
                style={{
                  padding: "8px 10px",
                  borderRadius: 6,
                  backgroundColor: "var(--fr-surface-subtle)",
                  fontSize: "12px",
                }}
              >
                <div style={{ fontWeight: 600, marginBottom: 4 }}>
                  Whole-Cell Reported Metrics (ungated)
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px 12px" }}>
                  {Object.entries(cell.dpPp.cellMetricsReported).map(([k, v]) => (
                    <div key={k} style={{ display: "flex", justifyContent: "space-between" }}>
                      <span className="fr-mono" style={{ color: "var(--fr-text-muted)" }}>
                        {k}
                      </span>
                      <span className="fr-mono">{formatPct(v)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12.5px" }}>
            <tbody>
              {Object.entries(cell.gated).map(([metric, entry]) => (
                <tr key={metric} style={{ borderBottom: "1px solid var(--fr-border)" }}>
                  <td className="fr-mono" style={{ padding: "6px 4px" }}>
                    {metric}
                  </td>
                  <td
                    className={`fr-mono cal-err-${classifyErrorBand(entry.relative_error)}`}
                    style={{ padding: "6px 4px", textAlign: "right" }}
                  >
                    {formatPct(entry.relative_error)}
                  </td>
                  <td style={{ padding: "6px 4px", textAlign: "right" }}>
                    <StatusBadge
                      label={entry.status}
                      tone={entry.status === "PASS" ? "success" : "danger"}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {/* Coverage Gaps */}
      {cell.coverageGaps.length > 0 && (
        <section>
          <h4 style={{ margin: "0 0 6px", fontSize: "12.5px", fontWeight: 700, color: "var(--fr-warning)" }}>
            Coverage Gaps ({cell.coverageGaps.length})
          </h4>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {cell.coverageGaps.map((gap, idx) => (
              <div
                key={`${gap.run}-${gap.model}-${idx}`}
                style={{
                  padding: "8px 10px",
                  borderRadius: 6,
                  backgroundColor: "var(--fr-warning-bg)",
                  border: "1px solid var(--fr-warning-border)",
                  fontSize: "12px",
                }}
              >
                <div className="fr-mono" style={{ fontWeight: 600 }}>
                  {gap.model} ({gap.kinds.join(", ")})
                </div>
                <div style={{ color: "var(--fr-text-secondary)", marginTop: 2 }}>
                  run={gap.run} · out_of_range={gap.formal_batches_out_of_range} batches (
                  {gap.formal_time_ms_out_of_range.toFixed(1)} ms) · sparse={gap.formal_batches_sparse}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Provenance & Topology */}
      <section>
        <h4 style={{ margin: "0 0 6px", fontSize: "12.5px", fontWeight: 700, color: "var(--fr-text-secondary)" }}>
          Scenario Provenance &amp; Artifacts
        </h4>
        <dl
          style={{
            margin: 0,
            display: "grid",
            gridTemplateColumns: "110px 1fr",
            gap: "6px 10px",
            fontSize: "12px",
          }}
        >
          <dt style={{ color: "var(--fr-text-muted)" }}>Topology</dt>
          <dd className="fr-mono" style={{ margin: 0, wordBreak: "break-word" }}>
            {cell.vllmTopology || "—"}
          </dd>
          <dt style={{ color: "var(--fr-text-muted)" }}>Checked Runs</dt>
          <dd className="fr-mono" style={{ margin: 0 }}>
            {cell.checkedRuns.join(", ") || "—"}
          </dd>
          {cell.caseMeta?.manifest && (
            <>
              <dt style={{ color: "var(--fr-text-muted)" }}>Manifest SHA</dt>
              <dd className="fr-mono" style={{ margin: 0, wordBreak: "break-all" }}>
                {cell.caseMeta.manifest.sha256.slice(0, 16)}…
              </dd>
            </>
          )}
          {cell.caseMeta?.frontier_settings && (
            <>
              <dt style={{ color: "var(--fr-text-muted)" }}>Settings SHA</dt>
              <dd className="fr-mono" style={{ margin: 0, wordBreak: "break-all" }}>
                {cell.caseMeta.frontier_settings.sha256.slice(0, 16)}…
              </dd>
            </>
          )}
          {cell.caseMeta?.model?.config_sha256 && (
            <>
              <dt style={{ color: "var(--fr-text-muted)" }}>Model SHA</dt>
              <dd className="fr-mono" style={{ margin: 0, wordBreak: "break-all" }}>
                {cell.caseMeta.model.config_sha256.slice(0, 16)}…
              </dd>
            </>
          )}
        </dl>
      </section>
    </ProvenanceDrawer>
  );
};

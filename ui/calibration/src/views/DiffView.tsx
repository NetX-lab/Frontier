import React, { useRef } from "react";
import { Upload } from "lucide-react";
import { EmptyState, StatusBadge } from "@frontier/ui-shared";
import { formatPct } from "../data/parser";
import type { DiffCategory, SnapshotDiffResult, SnapshotManifest } from "../data/types";

export interface DiffViewProps {
  baseLabel: string;
  headLabel: string;
  diff: SnapshotDiffResult | null;
  snapshots: SnapshotManifest[];
  baseId: string;
  headId: string;
  onChangeBase: (id: string) => void;
  onChangeHead: (id: string) => void;
  onUploadFile: (file: File) => void;
  uploadError: string | null;
  loadError?: string | null;
}

const CATEGORY_TONE: Record<DiffCategory, "danger" | "warning" | "info" | "success" | "neutral"> = {
  REGRESSION: "danger",
  STATUS_CHANGE: "warning",
  DRIFT: "warning",
  CELL_ADDED: "info",
  CELL_REMOVED: "neutral",
  GAIN: "success",
  UNCHANGED: "neutral",
};

export const DiffView: React.FC<DiffViewProps> = ({
  baseLabel,
  headLabel,
  diff,
  snapshots,
  baseId,
  headId,
  onChangeBase,
  onChangeHead,
  onUploadFile,
  uploadError,
  loadError = null,
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onUploadFile(file);
    e.target.value = "";
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) onUploadFile(file);
  };

  const changedRows = (diff?.rows ?? []).filter((r) => r.category !== "UNCHANGED");

  return (
    <div
      style={{ display: "flex", flexDirection: "column", gap: "14px" }}
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDrop}
    >
      <div
        className="fr-card"
        style={{
          padding: "12px 16px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 13 }}>
            <span>Base:</span>
            <select
              aria-label="Base snapshot"
              className="fr-select"
              value={baseId}
              onChange={(e) => onChangeBase(e.target.value)}
            >
              {snapshots.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
              {!snapshots.some((s) => s.id === baseId) && (
                <option value={baseId}>{baseLabel}</option>
              )}
            </select>
          </label>

          <span style={{ color: "var(--fr-text-muted)", fontWeight: 600 }}>→</span>

          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 13 }}>
            <span>Head:</span>
            <select
              aria-label="Head snapshot"
              className="fr-select"
              value={headId}
              onChange={(e) => onChangeHead(e.target.value)}
            >
              {snapshots.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
              {!snapshots.some((s) => s.id === headId) && (
                <option value={headId}>{headLabel}</option>
              )}
            </select>
          </label>
        </div>

        <div style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
          <input
            ref={fileRef}
            type="file"
            accept=".json,application/json"
            onChange={handleFileChange}
            style={{ display: "none" }}
          />
          <button
            type="button"
            className="fr-btn fr-btn-primary"
            onClick={() => fileRef.current?.click()}
          >
            <Upload size={14} />
            Compare Local published_readings.json
          </button>
        </div>
      </div>

      {uploadError && (
        <EmptyState title="Failed to parse uploaded JSON" description={uploadError} tone="error" />
      )}

      {loadError && (
        <EmptyState title="Comparison unavailable" description={loadError} tone="error" />
      )}

      {!loadError && !diff && (
        <EmptyState
          title="Comparison unavailable"
          description={`Base (${baseLabel}) or Head (${headLabel}) snapshot is missing. Select an available snapshot or upload a local published_readings.json file.`}
          tone="error"
        />
      )}

      {diff && (
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {(
            [
              "REGRESSION",
              "STATUS_CHANGE",
              "DRIFT",
              "GAIN",
              "CELL_ADDED",
              "CELL_REMOVED",
              "UNCHANGED",
            ] as DiffCategory[]
          ).map((cat) => (
            <StatusBadge
              key={cat}
              label={`${cat}: ${diff.counts[cat]}`}
              tone={CATEGORY_TONE[cat]}
            />
          ))}
        </div>
      )}

      {!loadError && diff && changedRows.length === 0 ? (
        <EmptyState
          title="No calibration differences detected"
          description={`Base (${baseLabel}) and Head (${headLabel}) have identical verdicts, profile coverage, gated metric sets, and gated relative errors (within ±0.5%). Drop a local published_readings.json file anywhere here to compare an experimental run.`}
        />
      ) : diff && changedRows.length > 0 ? (
        <div className="fr-card" style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px" }}>
            <thead>
              <tr
                style={{
                  backgroundColor: "var(--fr-surface-subtle)",
                  borderBottom: "1px solid var(--fr-border)",
                  color: "var(--fr-text-secondary)",
                  textAlign: "left",
                }}
              >
                <th style={{ padding: "8px 12px" }}>Category</th>
                <th style={{ padding: "8px 12px" }}>Cell ID &amp; Gate Changes</th>
                <th style={{ padding: "8px 12px" }}>Verdict ({baseLabel} → {headLabel})</th>
                <th style={{ padding: "8px 12px" }}>Coverage</th>
                <th style={{ padding: "8px 12px", textAlign: "right" }}>Base Peak</th>
                <th style={{ padding: "8px 12px", textAlign: "right" }}>Head Peak</th>
                <th style={{ padding: "8px 12px", textAlign: "right" }}>Delta</th>
              </tr>
            </thead>
            <tbody>
              {changedRows.map((row) => {
                const deltaStr =
                  row.peakDelta === null
                    ? "—"
                    : `${row.peakDelta >= 0 ? "+" : ""}${(row.peakDelta * 100).toFixed(2)}%`;
                const deltaClass =
                  row.peakDelta === null
                    ? "cal-err-none"
                    : row.peakDelta > 0.005
                      ? "cal-err-crimson"
                      : row.peakDelta < -0.005
                        ? "cal-err-green"
                        : "cal-err-none";
                const notableMetrics = row.metricDeltas.filter(
                  (m) => m.delta !== null && Math.abs(m.delta) >= 0.005,
                );
                return (
                  <tr key={row.cellId} style={{ borderBottom: "1px solid var(--fr-border)" }}>
                    <td style={{ padding: "8px 12px" }}>
                      <StatusBadge label={row.category} tone={CATEGORY_TONE[row.category]} />
                    </td>
                    <td className="fr-mono" style={{ padding: "8px 12px" }}>
                      <div style={{ fontWeight: 600 }}>{row.cellId}</div>
                      {(notableMetrics.length > 0 ||
                        row.removedMetrics.length > 0 ||
                        row.addedMetrics.length > 0 ||
                        (row.regressedMetrics?.length ?? 0) > 0 ||
                        (row.recoveredMetrics?.length ?? 0) > 0 ||
                        (row.otherStatusChangedMetrics?.length ?? 0) > 0) && (
                        <div
                          style={{
                            marginTop: 4,
                            fontSize: "11px",
                            color: "var(--fr-text-muted)",
                            display: "flex",
                            gap: 6,
                            flexWrap: "wrap",
                            alignItems: "center",
                          }}
                        >
                          {(row.regressedMetrics ?? []).map((m) => (
                            <StatusBadge
                              key={`reg-${m}`}
                              label={`metric PASS → FAIL: ${m}`}
                              tone="danger"
                            />
                          ))}
                          {(row.recoveredMetrics ?? []).map((m) => (
                            <StatusBadge
                              key={`rec-${m}`}
                              label={`metric FAIL → PASS: ${m}`}
                              tone="success"
                            />
                          ))}
                          {(row.otherStatusChangedMetrics ?? []).map((m) => (
                            <StatusBadge
                              key={`chg-${m}`}
                              label={`metric status changed: ${m}`}
                              tone="warning"
                            />
                          ))}
                          {row.removedMetrics.map((m) => (
                            <StatusBadge
                              key={`rm-${m}`}
                              label={`removed metric: ${m}`}
                              tone="danger"
                            />
                          ))}
                          {row.addedMetrics.map((m) => (
                            <StatusBadge
                              key={`add-${m}`}
                              label={`added metric: ${m}`}
                              tone="info"
                            />
                          ))}
                          {notableMetrics.map((m) => (
                            <span key={m.metric}>
                              {m.metric}: {m.delta! >= 0 ? "+" : ""}
                              {(m.delta! * 100).toFixed(2)}%
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="fr-mono" style={{ padding: "8px 12px" }}>
                      {typeof row.baseVerdict === "string" ? row.baseVerdict : "∅"} →{" "}
                      {typeof row.headVerdict === "string" ? row.headVerdict : "∅"}
                    </td>
                    <td className="fr-mono" style={{ padding: "8px 12px" }}>
                      {row.coverageChanged ? (
                        <StatusBadge
                          label={`${typeof row.baseCoverage === "string" ? row.baseCoverage : "∅"} → ${typeof row.headCoverage === "string" ? row.headCoverage : "∅"}`}
                          tone={row.coverageRegressed ? "danger" : "info"}
                        />
                      ) : (
                        <span style={{ fontSize: 12, color: "var(--fr-text-muted)" }}>
                          {(typeof row.headCoverage === "string" ? row.headCoverage : null) ??
                            (typeof row.baseCoverage === "string" ? row.baseCoverage : null) ??
                            "—"}
                        </span>
                      )}
                    </td>
                    <td className="fr-mono" style={{ padding: "8px 12px", textAlign: "right" }}>
                      {formatPct(row.basePeakError)}
                    </td>
                    <td className="fr-mono" style={{ padding: "8px 12px", textAlign: "right" }}>
                      {formatPct(row.headPeakError)}
                    </td>
                    <td
                      className={`fr-mono ${deltaClass}`}
                      style={{ padding: "8px 12px", textAlign: "right" }}
                    >
                      {deltaStr}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  );
};

import React, { useMemo, useState } from "react";
import {
  CollapsibleMatrix,
  EmptyState,
  FilterBar,
  StatusBadge,
} from "@frontier/ui-shared";
import type { MatrixColumn } from "@frontier/ui-shared";
import { classifyErrorBand, formatPct } from "../data/parser";
import type { CalibrationDataset, CaseGroup, NormalizedCell } from "../data/types";

export interface MatrixFilters {
  arch: string;
  gate: string;
  coverage: string;
  verdict: string;
  search: string;
}

export interface MatrixViewProps {
  dataset: CalibrationDataset;
  selectedCellId: string | null;
  onSelectCell: (cellId: string) => void;
  filters: MatrixFilters;
  onFilterChange: (patch: Partial<MatrixFilters>) => void;
  onResetFilters: () => void;
}

const COLUMNS: MatrixColumn[] = [
  { key: "cell", label: "Model / Cell", sortable: true },
  { key: "gate", label: "Gate", sortable: true },
  { key: "coverage", label: "Cov.", align: "center", sortable: true },
  { key: "ttft", label: "TTFT", align: "right", sortable: true },
  { key: "tpot", label: "TPOT", align: "right", sortable: true },
  { key: "e2e", label: "E2E", align: "right", sortable: true },
  { key: "tps", label: "TPS", align: "right", sortable: true },
  { key: "verdict", label: "Status", align: "right", sortable: true },
];

function verdictTone(verdict: string): "success" | "danger" | "warning" {
  if (verdict === "PASS") return "success";
  if (verdict === "FAIL") return "danger";
  return "warning";
}

function renderMetricCell(value: number | null) {
  const band = classifyErrorBand(value);
  return (
    <td
      className={`fr-mono cal-err-${band} ${band !== "none" ? `cal-cell-bg-${band}` : ""}`}
      style={{ padding: "8px 12px", textAlign: "right", whiteSpace: "nowrap" }}
    >
      {formatPct(value)}
    </td>
  );
}

export const MatrixView: React.FC<MatrixViewProps> = ({
  dataset,
  selectedCellId,
  onSelectCell,
  filters,
  onFilterChange,
  onResetFilters,
}) => {
  const [sortKey, setSortKey] = useState<string>("");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [showExcluded, setShowExcluded] = useState(false);

  const archOptions = useMemo(() => {
    const vals = Array.from(new Set(dataset.cells.map((c) => c.architecture))).sort();
    return [{ value: "ALL", label: "All" }, ...vals.map((v) => ({ value: v, label: v }))];
  }, [dataset.cells]);

  const gateOptions = useMemo(() => {
    const vals = Array.from(new Set(dataset.cells.map((c) => c.gate))).sort();
    return [{ value: "ALL", label: "All" }, ...vals.map((v) => ({ value: v, label: v }))];
  }, [dataset.cells]);

  const filteredGroups = useMemo(() => {
    const q = filters.search.trim().toLowerCase();
    const groups: CaseGroup[] = [];

    for (const group of dataset.cases) {
      let rows = group.rows.filter((cell) => {
        if (filters.arch !== "ALL" && cell.architecture !== filters.arch) return false;
        if (filters.gate !== "ALL" && cell.gate !== filters.gate) return false;
        if (filters.coverage !== "ALL" && cell.coverageClass !== filters.coverage) return false;
        if (filters.verdict !== "ALL" && cell.verdict !== filters.verdict) return false;
        if (
          q &&
          !cell.cellId.toLowerCase().includes(q) &&
          !cell.modelName.toLowerCase().includes(q) &&
          !cell.architecture.toLowerCase().includes(q)
        ) {
          return false;
        }
        return true;
      });

      if (rows.length === 0) continue;

      if (sortKey) {
        const mult = sortDir === "asc" ? 1 : -1;
        rows = [...rows].sort((a, b) => {
          const val = (c: NormalizedCell): number | string | null => {
            switch (sortKey) {
              case "cell":
                return c.cellLabel;
              case "gate":
                return c.gate;
              case "coverage":
                return c.coverageClass;
              case "ttft":
                return c.ttftErr;
              case "tpot":
                return c.tpotErr;
              case "e2e":
                return c.e2eErr;
              case "tps":
                return c.tpsErr;
              case "verdict":
                return c.verdict;
              default:
                return 0;
            }
          };
          const av = val(a);
          const bv = val(b);
          // Always sort missing numeric metrics after present values
          if (av === null && bv === null) return 0;
          if (av === null) return 1;
          if (bv === null) return -1;
          if (typeof av === "number" && typeof bv === "number") return (av - bv) * mult;
          return String(av).localeCompare(String(bv)) * mult;
        });
      }

      const passCount = rows.filter((c) => c.verdict === "PASS").length;
      const failCount = rows.filter((c) => c.verdict === "FAIL").length;
      const outsideProfileCount = rows.filter((c) => c.coverageClass === "outside_profile").length;
      const maxOf = (vals: (number | null)[]): number | null => {
        const nums = vals.filter((v): v is number => v !== null);
        return nums.length > 0 ? Math.max(...nums) : null;
      };
      groups.push({
        ...group,
        rows,
        passCount,
        failCount,
        outsideProfileCount,
        peakTtft: maxOf(rows.map((c) => c.ttftErr)),
        peakTpot: maxOf(rows.map((c) => c.tpotErr)),
        peakError: maxOf(rows.map((c) => c.peakError)),
      });
    }
    return groups;
  }, [dataset.cases, filters, sortKey, sortDir]);

  const hasActiveFilters =
    filters.arch !== "ALL" ||
    filters.gate !== "ALL" ||
    filters.coverage !== "ALL" ||
    filters.verdict !== "ALL" ||
    filters.search.trim() !== "";

  const handleSort = (key: string) => {
    if (sortKey === key) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortKey(key);
      setSortDir("desc");
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "12px", minWidth: 0, flex: 1 }}>
      <FilterBar
        search={filters.search}
        searchPlaceholder="Filter cell or model..."
        onSearchChange={(search) => onFilterChange({ search })}
        hasActiveFilters={hasActiveFilters}
        onReset={onResetFilters}
        filters={[
          {
            id: "arch",
            label: "Arch",
            value: filters.arch,
            options: archOptions,
            onChange: (arch) => onFilterChange({ arch }),
          },
          {
            id: "gate",
            label: "Gate",
            value: filters.gate,
            options: gateOptions,
            onChange: (gate) => onFilterChange({ gate }),
          },
          {
            id: "coverage",
            label: "Coverage",
            value: filters.coverage,
            options: [
              { value: "ALL", label: "All" },
              { value: "in_profile", label: "in_profile" },
              { value: "outside_profile", label: "outside_profile (OUT!)" },
            ],
            onChange: (coverage) => onFilterChange({ coverage }),
          },
          {
            id: "verdict",
            label: "Verdict",
            value: filters.verdict,
            options: [
              { value: "ALL", label: "All" },
              { value: "PASS", label: "PASS" },
              { value: "FAIL", label: "FAIL" },
              { value: "INSUFFICIENT_EVIDENCE", label: "INSUFFICIENT_EVIDENCE" },
            ],
            onChange: (verdict) => onFilterChange({ verdict }),
          },
        ]}
        extraSlot={
          dataset.excludedCells.length > 0 ? (
            <label
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 6,
                fontSize: "12.5px",
                color: "var(--fr-text-secondary)",
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={showExcluded}
                onChange={(e) => setShowExcluded(e.target.checked)}
              />
              Show excluded ({dataset.excludedCells.length})
            </label>
          ) : null
        }
      />

      {filteredGroups.length === 0 ? (
        <EmptyState
          title="No calibration cells match the current filters"
          description={`Try clearing one or more filters to inspect all ${dataset.summary.totalCells} claimed ${dataset.platform.split(",")[0].trim() || "H200"} cells.`}
          action={
            <button type="button" className="fr-btn fr-btn-primary" onClick={onResetFilters}>
              Reset Filters
            </button>
          }
        />
      ) : (
        <CollapsibleMatrix<CaseGroup, NormalizedCell>
          columns={COLUMNS}
          groups={filteredGroups}
          getRowKey={(row) => row.cellId}
          selectedRowKey={selectedCellId}
          onRowClick={(row) => onSelectCell(row.cellId)}
          sortKey={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          renderGroupHeader={(group) => (
            <>
              <td style={{ padding: "9px 12px" }} colSpan={2}>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span className="fr-mono" style={{ fontWeight: 700, fontSize: "13px" }}>
                    {group.caseId}
                  </span>
                  <StatusBadge label={group.architecture} tone="info" />
                  <span style={{ fontSize: "11.5px", fontWeight: 400, color: "var(--fr-text-muted)" }}>
                    {group.modelName} · {group.devices}
                  </span>
                </div>
              </td>
              <td style={{ padding: "9px 12px", textAlign: "center" }}>
                {group.outsideProfileCount > 0 ? (
                  <StatusBadge label={`${group.outsideProfileCount} OUT!`} tone="warning" />
                ) : (
                  <StatusBadge label="IN" tone="neutral" />
                )}
              </td>
              <td
                className={`fr-mono cal-err-${classifyErrorBand(group.peakTtft)}`}
                style={{ padding: "9px 12px", textAlign: "right" }}
              >
                {formatPct(group.peakTtft)}
              </td>
              <td
                className={`fr-mono cal-err-${classifyErrorBand(group.peakTpot)}`}
                style={{ padding: "9px 12px", textAlign: "right" }}
              >
                {formatPct(group.peakTpot)}
              </td>
              <td style={{ padding: "9px 12px", textAlign: "right", color: "var(--fr-text-muted)" }}>
                —
              </td>
              <td style={{ padding: "9px 12px", textAlign: "right", color: "var(--fr-text-muted)" }}>
                —
              </td>
              <td style={{ padding: "9px 12px", textAlign: "right" }}>
                <StatusBadge
                  label={`${group.passCount}/${group.rows.length} PASS`}
                  tone={
                    group.failCount > 0
                      ? "danger"
                      : group.passCount < group.rows.length
                        ? "warning"
                        : "success"
                  }
                />
              </td>
            </>
          )}
          renderRow={(cell) => {
            const statusSuffix =
              `${cell.coverageClass === "outside_profile" ? "*" : ""}${cell.dpPp?.hasUngatedReferenceModes ? "†" : ""}`;
            return (
              <>
                <td style={{ padding: "8px 12px" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span className="fr-mono" style={{ fontWeight: 500 }}>
                      {cell.cellLabel}
                    </span>
                    {cell.routingStatus === "MISMATCH" && (
                      <StatusBadge label="ROUTING MISMATCH" tone="danger" />
                    )}
                  </div>
                </td>
                <td
                  className="fr-mono"
                  style={{ padding: "8px 12px", fontSize: "12px", color: "var(--fr-text-secondary)" }}
                >
                  {cell.gate}
                </td>
                <td style={{ padding: "8px 12px", textAlign: "center" }}>
                  {cell.coverageClass === "outside_profile" ? (
                    <StatusBadge
                      label="OUT!"
                      tone="warning"
                      title="Outside profiled domain (coverage.gaps non-empty)"
                    />
                  ) : (
                    <StatusBadge label="IN" tone="neutral" />
                  )}
                </td>
                {renderMetricCell(cell.ttftErr)}
                {renderMetricCell(cell.tpotErr)}
                {renderMetricCell(cell.e2eErr)}
                {renderMetricCell(cell.tpsErr)}
                <td style={{ padding: "8px 12px", textAlign: "right" }}>
                  <StatusBadge
                    label={`${cell.verdict}${statusSuffix}`}
                    tone={verdictTone(cell.verdict)}
                  />
                </td>
              </>
            );
          }}
        />
      )}

      <div style={{ fontSize: "11.5px", color: "var(--fr-text-muted)", display: "flex", gap: 16, flexWrap: "wrap" }}>
        <span>10%-gate shading: &lt;5% green · 5–10% amber · &gt;10% crimson</span>
        <span>* outside_profile (non-in-domain even when error &lt;10%)</span>
        <span>† dp_pp_pairs cell with ungated reference modes</span>
      </div>

      {showExcluded && dataset.excludedCells.length > 0 && (
        <div className="fr-card" style={{ padding: "12px 14px" }}>
          <h3 style={{ margin: "0 0 8px", fontSize: "13px", fontWeight: 700 }}>
            Excluded Matrix Cells ({dataset.excludedCells.length})
          </h3>
          {dataset.excludedCells.map((ex) => (
            <div
              key={ex.cellId}
              style={{
                padding: "8px 10px",
                borderRadius: 6,
                backgroundColor: "var(--fr-surface-subtle)",
                fontSize: "12.5px",
              }}
            >
              <div className="fr-mono" style={{ fontWeight: 600, marginBottom: 4 }}>
                {ex.cellId} <StatusBadge label="EXCLUDED" tone="neutral" />
              </div>
              <div style={{ color: "var(--fr-text-secondary)" }}>{ex.reason}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

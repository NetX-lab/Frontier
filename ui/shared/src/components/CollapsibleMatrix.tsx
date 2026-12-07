import React, { useState } from "react";
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight } from "lucide-react";

export interface MatrixColumn {
  key: string;
  label: string;
  align?: "left" | "right" | "center";
  sortable?: boolean;
  width?: string;
}

export interface MatrixGroup<R> {
  id: string;
  rows: R[];
}

export interface CollapsibleMatrixProps<G extends MatrixGroup<R>, R> {
  columns: MatrixColumn[];
  groups: G[];
  getRowKey: (row: R) => string;
  renderGroupHeader: (group: G, expanded: boolean) => React.ReactNode;
  renderRow: (row: R, selected: boolean) => React.ReactNode;
  onRowClick?: (row: R) => void;
  selectedRowKey?: string | null;
  sortKey?: string;
  sortDir?: "asc" | "desc";
  onSort?: (key: string) => void;
  defaultCollapsed?: boolean;
}

export function CollapsibleMatrix<G extends MatrixGroup<R>, R>({
  columns,
  groups,
  getRowKey,
  renderGroupHeader,
  renderRow,
  onRowClick,
  selectedRowKey,
  sortKey,
  sortDir,
  onSort,
  defaultCollapsed = false,
}: CollapsibleMatrixProps<G, R>) {
  const [collapsedMap, setCollapsedMap] = useState<Record<string, boolean>>({});

  const isExpanded = (id: string) => {
    if (id in collapsedMap) return !collapsedMap[id];
    return !defaultCollapsed;
  };

  const toggleGroup = (id: string) => {
    setCollapsedMap((prev) => ({ ...prev, [id]: isExpanded(id) }));
  };

  return (
    <div className="fr-card" style={{ overflowX: "auto" }}>
      <table
        style={{
          width: "100%",
          borderCollapse: "collapse",
          fontSize: "13px",
          textAlign: "left",
        }}
      >
        <thead>
          <tr
            style={{
              backgroundColor: "var(--fr-surface-subtle)",
              borderBottom: "1px solid var(--fr-border)",
              color: "var(--fr-text-secondary)",
            }}
          >
            <th style={{ width: 32, padding: "9px 8px" }} aria-label="Expand" />
            {columns.map((col) => {
              const activeSort = sortKey === col.key;
              return (
                <th
                  key={col.key}
                  style={{
                    padding: "9px 12px",
                    fontWeight: 600,
                    fontSize: "12px",
                    textAlign: col.align ?? "left",
                    width: col.width,
                    whiteSpace: "nowrap",
                    cursor: col.sortable && onSort ? "pointer" : "default",
                    userSelect: "none",
                  }}
                  onClick={() => col.sortable && onSort && onSort(col.key)}
                >
                  <span
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 4,
                      justifyContent:
                        col.align === "right"
                          ? "flex-end"
                          : col.align === "center"
                            ? "center"
                            : "flex-start",
                    }}
                  >
                    {col.label}
                    {activeSort &&
                      (sortDir === "asc" ? <ArrowUp size={12} /> : <ArrowDown size={12} />)}
                  </span>
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {groups.map((group) => {
            const expanded = isExpanded(group.id);
            return (
              <React.Fragment key={group.id}>
                <tr
                  style={{
                    backgroundColor: "var(--fr-surface-subtle)",
                    borderBottom: "1px solid var(--fr-border)",
                    fontWeight: 600,
                  }}
                >
                  <td style={{ padding: "8px 8px", textAlign: "center" }}>
                    <button
                      type="button"
                      aria-label={`Toggle group ${group.id}`}
                      aria-expanded={expanded}
                      onClick={() => toggleGroup(group.id)}
                      style={{
                        border: "none",
                        background: "transparent",
                        color: "var(--fr-text-secondary)",
                        cursor: "pointer",
                        display: "inline-flex",
                        alignItems: "center",
                        padding: 2,
                      }}
                    >
                      {expanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                    </button>
                  </td>
                  {renderGroupHeader(group, expanded)}
                </tr>
                {expanded &&
                  group.rows.map((row) => {
                    const rowKey = getRowKey(row);
                    const selected = selectedRowKey === rowKey;
                    return (
                      <tr
                        key={rowKey}
                        onClick={() => onRowClick?.(row)}
                        style={{
                          borderBottom: "1px solid var(--fr-border)",
                          backgroundColor: selected
                            ? "var(--fr-surface-selected)"
                            : "var(--fr-surface)",
                          cursor: onRowClick ? "pointer" : "default",
                          transition: "background-color 100ms ease",
                        }}
                      >
                        <td
                          style={{
                            borderLeft: selected
                              ? "3px solid var(--fr-accent)"
                              : "3px solid transparent",
                          }}
                        />
                        {renderRow(row, selected)}
                      </tr>
                    );
                  })}
              </React.Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

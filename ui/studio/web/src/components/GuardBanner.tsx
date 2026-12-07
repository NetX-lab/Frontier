import React from "react";
import { AlertTriangle, CheckCircle2, Lock, ShieldAlert } from "lucide-react";
import type { ValidationResponse } from "../api/client";

export const GuardBanner: React.FC<{ validation: ValidationResponse | null }> = ({
  validation,
}) => {
  if (!validation) return null;
  const lockEntries = Object.entries(validation.locks);

  if (validation.errors.length === 0 && validation.warnings.length === 0 && lockEntries.length === 0) {
    return (
      <div
        style={{
          padding: "9px 12px",
          borderRadius: 8,
          backgroundColor: "var(--fr-success-bg)",
          border: "1px solid var(--fr-success-border)",
          color: "var(--fr-success)",
          fontSize: 12.5,
          display: "flex",
          alignItems: "center",
          gap: 8,
        }}
      >
        <CheckCircle2 size={15} />
        <span>All Frontier v0.4 release_guards.py checks passed.</span>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {validation.errors.length > 0 && (
        <div
          style={{
            padding: "10px 12px",
            borderRadius: 8,
            backgroundColor: "var(--fr-danger-bg)",
            border: "1px solid var(--fr-danger-border)",
            color: "var(--fr-danger)",
            fontSize: 12.5,
          }}
        >
          <div style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
            <ShieldAlert size={15} />
            Blocking Guard Violation ({validation.errors.length}) — Run Sim disabled
          </div>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {validation.errors.map((e) => (
              <li key={`${e.code}-${e.field}`}>
                <strong className="fr-mono">{e.field}:</strong> {e.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      {lockEntries.length > 0 && (
        <div
          style={{
            padding: "8px 12px",
            borderRadius: 8,
            backgroundColor: "var(--fr-warning-bg)",
            border: "1px solid var(--fr-warning-border)",
            color: "var(--fr-warning)",
            fontSize: 12,
          }}
        >
          <div style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
            <Lock size={14} /> Active release_guards.py Locks:
          </div>
          {lockEntries.map(([field, info]) => (
            <div key={field} style={{ marginTop: 2 }}>
              <span className="fr-mono">{field}={String(info.value)}</span> — {info.reason}
            </div>
          ))}
        </div>
      )}

      {validation.warnings.length > 0 && (
        <div
          style={{
            padding: "8px 12px",
            borderRadius: 8,
            backgroundColor: "var(--fr-info-bg)",
            border: "1px solid var(--fr-info-border)",
            color: "var(--fr-info)",
            fontSize: 12,
          }}
        >
          <div style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
            <AlertTriangle size={14} /> Preflight Advisory ({validation.warnings.length})
          </div>
          {validation.warnings.map((w) => (
            <div key={`${w.code}-${w.field}`} style={{ marginTop: 2 }}>
              {w.message}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

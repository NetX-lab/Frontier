import React, { useEffect, useMemo, useState } from "react";
import { visibleField } from "../topology";
import { predictorOwner } from "../computePredictor";
import { ProvenanceDrawer } from "@frontier/ui-shared";
import type { SchemaFieldMeta } from "../api/client";

export interface AdvancedDrawerProps {
  open: boolean;
  moe?: boolean;
  fields: Record<string, SchemaFieldMeta>;
  params: Record<string, unknown>;
  onChange: (name: string, value: unknown) => void;
  onClose: () => void;
}

function formatComplexValue(val: unknown, type: SchemaFieldMeta["type"]): string {
  if (val === null || val === undefined) return "";
  if (type === "array") {
    return Array.isArray(val) ? val.join(", ") : String(val);
  }
  if (type === "object") {
    return typeof val === "string" ? val : JSON.stringify(val);
  }
  return String(val);
}

export function parseArrayInput(raw: string, itemType?: string): unknown[] {
  if (!raw.trim()) return [];
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((tok) => {
      if (itemType === "string") return tok;
      if (itemType === "boolean") {
        const low = tok.toLowerCase();
        if (low === "true" || low === "1") return true;
        if (low === "false" || low === "0") return false;
        return tok;
      }
      if (itemType === "integer") {
        return /^-?\d+$/.test(tok) ? parseInt(tok, 10) : tok;
      }
      if (itemType === "number") {
        if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(tok)) {
          const parsed = Number(tok);
          if (Number.isFinite(parsed)) return parsed;
        }
        return tok;
      }
      if (/^-?\d+$/.test(tok)) return parseInt(tok, 10);
      if (/^-?\d+\.\d+$/.test(tok)) return parseFloat(tok);
      return tok;
    });
}

const CC_BACKEND_KEYS = [
  "cc_backend_config_type",
  "cluster_config_cc_backend_config_type",
  "cluster_config_prefill_cc_backend_config_type",
  "cluster_config_decode_cc_backend_config_type",
  "cluster_config_decode_attn_cc_backend_config_type",
  "cluster_config_decode_ffn_cc_backend_config_type",
] as const;

function usesCollectiveSim(
  fields: Record<string, SchemaFieldMeta>,
  params: Record<string, unknown>,
  moe: boolean,
): boolean {
  return CC_BACKEND_KEYS.some((key) => {
    if (!visibleField(key, params.sys_arch, moe)) return false;
    const val = params[key] ?? fields[key]?.default;
    return String(val ?? "").trim().toLowerCase() === "collective_sim";
  });
}

export function advancedFields(
  fields: Record<string, SchemaFieldMeta>,
  params: Record<string, unknown>,
  moe = true,
) {
  const type = "execution_time_predictor_config_type";
  const active = params[type] ?? fields[type]?.default;
  const collectiveSimActive = usesCollectiveSim(fields, params, moe);
  return Object.values(fields).filter((field) => {
    if (field.is_core || !visibleField(field.name, params.sys_arch, moe)) return false;
    if (field.name.startsWith("collective_sim_cc_backend_config_parallel_") &&
        !collectiveSimActive) return false;
    const owner = predictorOwner(field.name);
    return !owner || owner === active;
  });
}

export const AdvancedDrawer: React.FC<AdvancedDrawerProps> = ({
  open,
  moe,
  fields,
  params,
  onChange,
  onClose,
}) => {
  const [query, setQuery] = useState("");
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  useEffect(() => {
    // Clear stale local drafts when external toggles (e.g. CUDA Graph off) remove a field.
    setDrafts((prev) => {
      let changed = false;
      const next: Record<string, string> = {};
      for (const [k, v] of Object.entries(prev)) {
        if (k in params) {
          next[k] = v;
        } else {
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [params]);
  const allAdvanced = useMemo(
    () => advancedFields(fields, params, moe),
    [fields, params, moe],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q
      ? allAdvanced.filter(
          (f) =>
            f.name.toLowerCase().includes(q) ||
            f.label.toLowerCase().includes(q) ||
            f.cli_flag.toLowerCase().includes(q),
        )
      : allAdvanced;
    return list.slice(0, 80);
  }, [allAdvanced, query]);

  return (
    <ProvenanceDrawer
      open={open}
      title={`Advanced Overrides (${allAdvanced.length} fields)`}
      subtitle="Reflected live from frontier.config.flat_dataclass"
      onClose={onClose}
      width={500}
    >
      <input
        type="search"
        className="fr-input"
        placeholder={`Search all ${allAdvanced.length} flat_dataclass fields...`}
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        style={{ width: "100%" }}
      />
      <div style={{ fontSize: 11.5, color: "var(--fr-text-muted)" }}>
        Showing {filtered.length} of {allAdvanced.length} fields (refine search to narrow)
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        {filtered.map((meta) => {
          const currentVal = meta.name in params ? params[meta.name] : meta.default;
          return (
            <div
              key={meta.name}
              style={{
                paddingBottom: 8,
                borderBottom: "1px solid var(--fr-border)",
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "flex-start",
                  gap: 8,
                  minWidth: 0,
                }}
              >
                <span
                  className="fr-mono"
                  style={{
                    fontSize: 11.5,
                    fontWeight: 600,
                    minWidth: 0,
                    overflowWrap: "anywhere",
                    wordBreak: "break-word",
                  }}
                >
                  {meta.cli_flag}
                </span>
                <span style={{ fontSize: 11, color: "var(--fr-text-muted)", flexShrink: 0 }}>
                  {meta.type}
                </span>
              </div>
              {meta.type === "boolean" ? (
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                  <input
                    type="checkbox"
                    checked={Boolean(currentVal)}
                    onChange={(e) => onChange(meta.name, e.target.checked)}
                  />
                  <span>{Boolean(currentVal) ? "Enabled" : "Disabled"}</span>
                </label>
              ) : meta.choices && meta.choices.length > 0 ? (
                <select
                  className="fr-select"
                  value={String(currentVal ?? "")}
                  onChange={(e) => onChange(meta.name, e.target.value)}
                >
                  {String(currentVal ?? "") !== "" &&
                    !meta.choices.some((c) => String(c) === String(currentVal)) && (
                      <option value={String(currentVal)}>{String(currentVal)} (custom)</option>
                    )}
                  {meta.choices.map((c) => (
                    <option key={String(c)} value={String(c)}>
                      {String(c)}
                    </option>
                  ))}
                </select>
              ) : meta.type === "array" ? (
                <input
                  type="text"
                  className="fr-input fr-mono"
                  placeholder={
                    meta.item_type === "boolean"
                      ? "Comma-separated booleans (e.g. true, false)"
                      : meta.item_type === "string"
                        ? "Comma-separated strings"
                        : "Comma-separated values (e.g. 8, 16, 32, 64)"
                  }
                  value={
                    meta.name in drafts
                      ? drafts[meta.name]
                      : formatComplexValue(currentVal, "array")
                  }
                  onChange={(e) => {
                    const raw = e.target.value;
                    setDrafts((prev) => ({ ...prev, [meta.name]: raw }));
                    onChange(meta.name, parseArrayInput(raw, meta.item_type));
                  }}
                />
              ) : meta.type === "object" ? (
                <input
                  type="text"
                  className="fr-input fr-mono"
                  placeholder='JSON object (e.g. {"ngram": 0.0})'
                  value={
                    meta.name in drafts
                      ? drafts[meta.name]
                      : formatComplexValue(currentVal, "object")
                  }
                  onChange={(e) => {
                    const raw = e.target.value;
                    setDrafts((prev) => ({ ...prev, [meta.name]: raw }));
                    if (!raw.trim()) {
                      onChange(meta.name, "");
                      return;
                    }
                    try {
                      const parsed = JSON.parse(raw);
                      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                        onChange(meta.name, parsed);
                      } else {
                        onChange(meta.name, raw);
                      }
                    } catch {
                      onChange(meta.name, raw);
                    }
                  }}
                />
              ) : (
                <input
                  type={meta.type === "integer" || meta.type === "number" ? "number" : "text"}
                  className="fr-input"
                  step={meta.type === "number" ? "any" : 1}
                  value={currentVal === null || currentVal === undefined ? "" : String(currentVal)}
                  onChange={(e) => {
                    const raw = e.target.value;
                    if (meta.type === "integer" || meta.type === "number") {
                      if (raw === "") {
                        onChange(meta.name, "");
                        return;
                      }
                      const parsed = meta.type === "integer" ? parseInt(raw, 10) : parseFloat(raw);
                      if (Number.isFinite(parsed)) onChange(meta.name, parsed);
                      return;
                    }
                    onChange(meta.name, raw);
                  }}
                />
              )}
            </div>
          );
        })}
      </div>
    </ProvenanceDrawer>
  );
};

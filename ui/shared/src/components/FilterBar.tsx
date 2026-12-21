import React from "react";
import { RotateCcw, Search } from "lucide-react";

export interface FilterSelectOption {
  value: string;
  label: string;
}

export interface FilterField {
  id: string;
  label: string;
  value: string;
  options: FilterSelectOption[];
  onChange: (value: string) => void;
}

export interface FilterBarProps {
  filters: FilterField[];
  search?: string;
  searchPlaceholder?: string;
  onSearchChange?: (value: string) => void;
  onReset?: () => void;
  hasActiveFilters?: boolean;
  extraSlot?: React.ReactNode;
}

export const FilterBar: React.FC<FilterBarProps> = ({
  filters,
  search,
  searchPlaceholder = "Search...",
  onSearchChange,
  onReset,
  hasActiveFilters = false,
  extraSlot,
}) => {
  return (
    <div
      className="fr-card"
      style={{
        padding: "10px 14px",
        display: "flex",
        alignItems: "center",
        flexWrap: "wrap",
        gap: "10px",
        justifyContent: "space-between",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
        {onSearchChange !== undefined && (
          <div style={{ position: "relative", display: "inline-flex", alignItems: "center" }}>
            <Search
              size={14}
              style={{
                position: "absolute",
                left: 9,
                color: "var(--fr-text-muted)",
                pointerEvents: "none",
              }}
            />
            <input
              type="search"
              className="fr-input"
              aria-label={searchPlaceholder}
              placeholder={searchPlaceholder}
              value={search ?? ""}
              onChange={(e) => onSearchChange(e.target.value)}
              style={{ paddingLeft: 28, minWidth: 190 }}
            />
          </div>
        )}

        {filters.map((filter) => (
          <label
            key={filter.id}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "6px",
              fontSize: "12.5px",
              color: "var(--fr-text-secondary)",
            }}
          >
            <span>{filter.label}:</span>
            <select
              aria-label={filter.label}
              className="fr-select"
              value={filter.value}
              onChange={(e) => filter.onChange(e.target.value)}
            >
              {filter.options.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
        ))}

        {onReset && hasActiveFilters && (
          <button type="button" className="fr-btn" onClick={onReset} style={{ padding: "5px 10px" }}>
            <RotateCcw size={13} />
            Reset
          </button>
        )}
      </div>
      {extraSlot && <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>{extraSlot}</div>}
    </div>
  );
};

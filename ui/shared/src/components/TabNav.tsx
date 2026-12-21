import React from "react";

export interface TabItem<T extends string> {
  id: T;
  label: string;
  badge?: string;
}

export interface TabNavProps<T extends string> {
  tabs: Array<TabItem<T>>;
  activeTab: T;
  onChange: (id: T) => void;
  rightSlot?: React.ReactNode;
}

export function TabNav<T extends string>({
  tabs,
  activeTab,
  onChange,
  rightSlot,
}: TabNavProps<T>) {
  return (
    <div
      style={{
        backgroundColor: "var(--fr-surface)",
        borderBottom: "1px solid var(--fr-border)",
      }}
    >
      <div
        style={{
          maxWidth: "1440px",
          margin: "0 auto",
          padding: "0 24px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "16px",
          flexWrap: "wrap",
        }}
      >
        <div role="tablist" style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          {tabs.map((tab) => {
            const active = tab.id === activeTab;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => onChange(tab.id)}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "7px",
                  padding: "11px 14px",
                  fontSize: "13.5px",
                  fontWeight: active ? 600 : 500,
                  color: active ? "var(--fr-accent)" : "var(--fr-text-secondary)",
                  background: "transparent",
                  border: "none",
                  borderBottom: active ? "2px solid var(--fr-accent)" : "2px solid transparent",
                  cursor: "pointer",
                  transition: "color 120ms ease, border-color 120ms ease",
                  marginBottom: "-1px",
                }}
              >
                <span>{tab.label}</span>
                {tab.badge && (
                  <span
                    className="fr-mono"
                    style={{
                      fontSize: "10.5px",
                      fontWeight: 600,
                      padding: "1px 6px",
                      borderRadius: "999px",
                      backgroundColor: active ? "var(--fr-accent)" : "var(--fr-surface-subtle)",
                      color: active ? "#ffffff" : "var(--fr-text-secondary)",
                    }}
                  >
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </div>
        {rightSlot && <div style={{ padding: "6px 0" }}>{rightSlot}</div>}
      </div>
    </div>
  );
}

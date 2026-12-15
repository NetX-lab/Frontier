import React from "react";

export type KpiTone = "neutral" | "success" | "warning" | "danger" | "info";

export interface KpiItem {
  label: string;
  value: string;
  sublabel?: string;
  tone?: KpiTone;
}

export interface KpiStripProps {
  items: KpiItem[];
}

const TONE_VALUE_COLOR: Record<KpiTone, string> = {
  neutral: "var(--fr-text)",
  success: "var(--fr-success)",
  warning: "var(--fr-warning)",
  danger: "var(--fr-danger)",
  info: "var(--fr-info)",
};

const TONE_BG: Record<KpiTone, string> = {
  neutral: "var(--fr-surface)",
  success: "var(--fr-success-bg)",
  warning: "var(--fr-warning-bg)",
  danger: "var(--fr-danger-bg)",
  info: "var(--fr-info-bg)",
};

const TONE_BORDER: Record<KpiTone, string> = {
  neutral: "var(--fr-border)",
  success: "var(--fr-success-border)",
  warning: "var(--fr-warning-border)",
  danger: "var(--fr-danger-border)",
  info: "var(--fr-info-border)",
};

export const KpiStrip: React.FC<KpiStripProps> = ({ items }) => {
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: `repeat(auto-fit, minmax(210px, 1fr))`,
        gap: "12px",
      }}
    >
      {items.map((item) => {
        const tone = item.tone ?? "neutral";
        return (
          <div
            key={item.label}
            style={{
              backgroundColor: TONE_BG[tone],
              border: `1px solid ${TONE_BORDER[tone]}`,
              borderRadius: 10,
              padding: "14px 16px",
              display: "flex",
              flexDirection: "column",
              gap: "4px",
            }}
          >
            <span
              style={{
                fontSize: "12px",
                fontWeight: 600,
                color: "var(--fr-text-secondary)",
                letterSpacing: "0.01em",
              }}
            >
              {item.label}
            </span>
            <span
              className="fr-num"
              style={{
                fontSize: "24px",
                fontWeight: 700,
                lineHeight: 1.2,
                color: TONE_VALUE_COLOR[tone],
              }}
            >
              {item.value}
            </span>
            {item.sublabel && (
              <span
                style={{
                  fontSize: "12px",
                  color: "var(--fr-text-muted)",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
                title={item.sublabel}
              >
                {item.sublabel}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
};

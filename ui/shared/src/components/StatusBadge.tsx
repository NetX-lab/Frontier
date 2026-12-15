import React from "react";

export type BadgeTone = "neutral" | "success" | "warning" | "danger" | "info";

export interface StatusBadgeProps {
  label: string;
  tone?: BadgeTone;
  title?: string;
  className?: string;
}

const TONE_STYLES: Record<BadgeTone, React.CSSProperties> = {
  neutral: {
    backgroundColor: "var(--fr-surface-subtle)",
    color: "var(--fr-text-secondary)",
    borderColor: "var(--fr-border-strong)",
  },
  success: {
    backgroundColor: "var(--fr-success-bg)",
    color: "var(--fr-success)",
    borderColor: "var(--fr-success-border)",
  },
  warning: {
    backgroundColor: "var(--fr-warning-bg)",
    color: "var(--fr-warning)",
    borderColor: "var(--fr-warning-border)",
  },
  danger: {
    backgroundColor: "var(--fr-danger-bg)",
    color: "var(--fr-danger)",
    borderColor: "var(--fr-danger-border)",
  },
  info: {
    backgroundColor: "var(--fr-info-bg)",
    color: "var(--fr-info)",
    borderColor: "var(--fr-info-border)",
  },
};

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  label,
  tone = "neutral",
  title,
  className = "",
}) => {
  return (
    <span
      title={title}
      className={`fr-mono ${className}`}
      style={{
        display: "inline-flex",
        alignItems: "center",
        padding: "2px 8px",
        borderRadius: "999px",
        fontSize: "11px",
        fontWeight: 600,
        lineHeight: 1.4,
        border: "1px solid",
        whiteSpace: "nowrap",
        ...TONE_STYLES[tone],
      }}
    >
      {label}
    </span>
  );
};

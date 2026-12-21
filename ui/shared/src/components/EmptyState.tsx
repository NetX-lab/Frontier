import React from "react";
import { AlertCircle, Inbox } from "lucide-react";

export interface EmptyStateProps {
  title: string;
  description?: string;
  tone?: "neutral" | "error";
  action?: React.ReactNode;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  title,
  description,
  tone = "neutral",
  action,
}) => {
  const isError = tone === "error";
  return (
    <div
      className="fr-card"
      style={{
        padding: "36px 24px",
        textAlign: "center",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: "10px",
        borderColor: isError ? "var(--fr-danger-border)" : "var(--fr-border)",
        backgroundColor: isError ? "var(--fr-danger-bg)" : "var(--fr-surface)",
      }}
    >
      {isError ? (
        <AlertCircle size={28} style={{ color: "var(--fr-danger)" }} />
      ) : (
        <Inbox size={28} style={{ color: "var(--fr-text-muted)" }} />
      )}
      <h3 style={{ margin: 0, fontSize: "15px", fontWeight: 600 }}>{title}</h3>
      {description && (
        <p style={{ margin: 0, maxWidth: 480, fontSize: "13px", color: "var(--fr-text-secondary)" }}>
          {description}
        </p>
      )}
      {action && <div style={{ marginTop: 6 }}>{action}</div>}
    </div>
  );
};

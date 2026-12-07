import React from "react";
import { X } from "lucide-react";

export interface ProvenanceDrawerProps {
  open: boolean;
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: React.ReactNode;
  width?: number;
}

export const ProvenanceDrawer: React.FC<ProvenanceDrawerProps> = ({
  open,
  title,
  subtitle,
  onClose,
  children,
  width = 460,
}) => {
  if (!open) return null;

  return (
    <aside
      aria-label={title}
      className="fr-card"
      style={{
        width: "100%",
        maxWidth: width,
        flexShrink: 0,
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
        alignSelf: "flex-start",
        position: "sticky",
        top: 68,
        maxHeight: "calc(100vh - 88px)",
      }}
    >
      <div
        style={{
          padding: "12px 16px",
          borderBottom: "1px solid var(--fr-border)",
          display: "flex",
          alignItems: "flex-start",
          justifyContent: "space-between",
          gap: "12px",
          backgroundColor: "var(--fr-surface-subtle)",
        }}
      >
        <div style={{ minWidth: 0 }}>
          <h3 style={{ margin: 0, fontSize: "14.5px", fontWeight: 700, wordBreak: "break-word" }}>
            {title}
          </h3>
          {subtitle && (
            <p
              className="fr-mono"
              style={{
                margin: "3px 0 0",
                fontSize: "11.5px",
                color: "var(--fr-text-muted)",
                wordBreak: "break-all",
              }}
            >
              {subtitle}
            </p>
          )}
        </div>
        <button
          type="button"
          aria-label="Close"
          onClick={onClose}
          className="fr-btn"
          style={{ padding: 5, flexShrink: 0 }}
        >
          <X size={15} />
        </button>
      </div>
      <div
        style={{
          padding: "14px 16px",
          overflowY: "auto",
          display: "flex",
          flexDirection: "column",
          gap: "14px",
        }}
      >
        {children}
      </div>
    </aside>
  );
};

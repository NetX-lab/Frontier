import React from "react";
import { Github, Layers } from "lucide-react";
import type { ThemeMode } from "../hooks/useThemeMode";

export interface TopBarProps {
  brandTitle: string;
  brandSubtitle?: string;
  rightSlot?: React.ReactNode;
  githubUrl?: string;
  themeMode: ThemeMode;
  onThemeChange: (mode: ThemeMode) => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  brandTitle,
  brandSubtitle,
  rightSlot,
  githubUrl = "https://github.com/NetX-lab/Frontier",
  themeMode,
  onThemeChange,
}) => {
  return (
    <header
      style={{
        backgroundColor: "var(--fr-surface)",
        borderBottom: "1px solid var(--fr-border)",
        position: "sticky",
        top: 0,
        zIndex: 30,
      }}
    >
      <div
        style={{
          maxWidth: "1440px",
          margin: "0 auto",
          padding: "10px 24px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "16px",
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <span
            style={{
              width: 28,
              height: 28,
              borderRadius: 7,
              backgroundColor: "var(--fr-accent)",
              color: "#ffffff",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              flexShrink: 0,
            }}
          >
            <Layers size={16} />
          </span>
          <span style={{ fontWeight: 700, fontSize: 15, letterSpacing: "-0.01em" }}>
            {brandTitle}
          </span>
          {brandSubtitle && (
            <span style={{ color: "var(--fr-text-muted)", fontSize: 14 }}>
              — {brandSubtitle}
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
          {rightSlot}
          {githubUrl && (
            <a
              href={githubUrl}
              target="_blank"
              rel="noreferrer"
              aria-label="Frontier GitHub repository"
              style={{
                color: "var(--fr-text-secondary)",
                display: "inline-flex",
                alignItems: "center",
                padding: 4,
              }}
            >
              <Github size={18} />
            </a>
          )}
          <select
            aria-label="Theme"
            className="fr-select"
            value={themeMode}
            onChange={(e) => onThemeChange(e.target.value as ThemeMode)}
          >
            <option value="system">System</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </div>
      </div>
    </header>
  );
};

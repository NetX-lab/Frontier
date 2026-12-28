import React, { useCallback, useEffect, useState } from "react";
import {
  EmptyState,
  StatusBadge,
  TabNav,
  TopBar,
  useThemeMode,
  useUrlQueryState,
} from "@frontier/ui-shared";
import {
  api,
  clearAuthToken,
  getAuthToken,
  setAuthToken,
  StudioAuthError,
} from "./api/client";
import type {
  HealthResponse,
  JobRecord,
  PresetEntry,
  RunSummary,
  StudioSchemaResponse,
} from "./api/client";
import { ExplorerView } from "./views/ExplorerView";
import { LiveRuntimeView } from "./views/LiveRuntimeView";
import { ConfigStudioView } from "./views/ConfigStudioView";
import { RunMonitorView } from "./views/RunMonitorView";

type StudioTab = "explorer" | "runtime" | "studio" | "monitor";

export const App: React.FC = () => {
  const { mode, resolvedTheme, setMode } = useThemeMode();
  const [query, updateQuery] = useUrlQueryState({
    tab: "explorer",
    runs: "",
    job: "",
  });

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [schema, setSchema] = useState<StudioSchemaResponse | null>(null);
  const [presets, setPresets] = useState<PresetEntry[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [authRequired, setAuthRequired] = useState<boolean>(false);
  const [tokenInput, setTokenInput] = useState<string>("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [authSubmitting, setAuthSubmitting] = useState<boolean>(false);
  const [inspectNotice, setInspectNotice] = useState<string | null>(null);

  const loadRunsAndJobs = useCallback(async () => {
    try {
      const [h, r, j] = await Promise.all([api.health(), api.listRuns(), api.listJobs()]);
      setHealth(h);
      setRuns(r.runs);
      setJobs(j.jobs);
      setAuthRequired(false);
      setBackendError(null);
      return true;
    } catch (err) {
      if (err instanceof StudioAuthError) {
        setAuthRequired(true);
        setBackendError(null);
        return false;
      }
      setBackendError(err instanceof Error ? err.message : String(err));
      return false;
    }
  }, []);

  const loadBootstrap = useCallback(async () => {
    const existingToken = getAuthToken();
    if (existingToken) {
      try {
        await api.createAuthSession(existingToken);
      } catch (err) {
        if (err instanceof StudioAuthError) {
          clearAuthToken();
          setAuthRequired(true);
          setBackendError(null);
          return;
        }
      }
    }
    const ok = await loadRunsAndJobs();
    if (!ok) return;
    try {
      const [p, s] = await Promise.all([api.getPresets(), api.getSchema()]);
      setPresets(p.presets);
      setSchema(s);
    } catch (err) {
      if (err instanceof StudioAuthError) {
        setAuthRequired(true);
        setBackendError(null);
      }
    }
  }, [loadRunsAndJobs]);

  useEffect(() => {
    void loadBootstrap();
  }, [loadBootstrap]);

  // Poll jobs periodically when any job is active
  useEffect(() => {
    if (authRequired) return;
    const hasActive = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (!hasActive) return;
    const id = setInterval(() => {
      void loadRunsAndJobs();
    }, 1500);
    return () => clearInterval(id);
  }, [jobs, authRequired, loadRunsAndJobs]);

  const handleAuthSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const trimmed = tokenInput.trim();
    if (!trimmed) {
      setAuthError("Enter the Frontier Studio bearer token.");
      return;
    }
    setAuthSubmitting(true);
    setAuthError(null);
    try {
      await api.createAuthSession(trimmed);
      setAuthToken(trimmed);
      setTokenInput("");
      setAuthRequired(false);
      await loadBootstrap();
    } catch (err) {
      clearAuthToken();
      setAuthError(
        err instanceof StudioAuthError
          ? "Invalid bearer token. Check the --auth-token value configured on the server."
          : err instanceof Error
            ? err.message
            : String(err),
      );
    } finally {
      setAuthSubmitting(false);
    }
  };

  const activeTab: StudioTab =
    query.tab === "explorer" ||
    query.tab === "runtime" ||
    query.tab === "studio" ||
    query.tab === "monitor"
      ? query.tab
      : "explorer";

  const selectedRunIds = query.runs
    ? query.runs
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
    : [];

  const handleRefresh = async (): Promise<RunSummary[]> => {
    const refreshed = await api.refreshRuns();
    await loadRunsAndJobs();
    return refreshed.runs;
  };

  const handleJobLaunched = (jobId: string) => {
    loadRunsAndJobs();
    updateQuery({ tab: "monitor", job: jobId });
  };

  const handleCancelJob = async (jobId: string) => {
    await api.cancelJob(jobId);
    await loadRunsAndJobs();
  };

  const handleInspectRun = async (runId: string) => {
    const freshRuns = await handleRefresh();
    const escaped = runId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const collisionPattern = new RegExp(`^${escaped}__[0-9a-f]{6}$`);
    const matched =
      freshRuns.find((r) => r.run_id === runId) ??
      freshRuns.find((r) => collisionPattern.test(r.run_id));
    if (!matched) {
      setInspectNotice(
        `Run "${runId}" was not found in outputs/ after refresh (metrics may not have been written).`,
      );
      return;
    }
    setInspectNotice(null);
    updateQuery({ tab: "explorer", runs: matched.run_id });
  };

  const handleOpenLiveRuntime = (jobId: string) => {
    updateQuery({ tab: "runtime", job: jobId });
  };

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      <TopBar
        brandTitle="Frontier Studio"
        brandSubtitle="Prometheus-Style Telemetry Explorer & Config Runner"
        themeMode={mode}
        onThemeChange={setMode}
        rightSlot={
          health && (
            <div style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
              <StatusBadge label={`${health.indexed_runs} runs indexed`} tone="info" />
              {health.active_jobs > 0 && (
                <StatusBadge label={`${health.active_jobs} running`} tone="warning" />
              )}
            </div>
          )
        }
      />

      <TabNav<StudioTab>
        activeTab={activeTab}
        onChange={(tab) => {
          setInspectNotice(null);
          updateQuery({ tab });
        }}
        tabs={[
          {
            id: "explorer",
            label: "1. Telemetry & Result Explorer",
            badge: String(runs.length),
          },
          {
            id: "runtime",
            label: "2. Live Runtime",
            badge:
              health && health.active_jobs > 0
                ? `${health.active_jobs} LIVE`
                : runs.filter((r) => r.has_runtime_timeline).length > 0
                  ? String(runs.filter((r) => r.has_runtime_timeline).length)
                  : undefined,
          },
          {
            id: "studio",
            label: "3. Preset & Config Studio",
            badge: presets.length > 0 ? String(presets.length) : undefined,
          },
          {
            id: "monitor",
            label: "4. Run Monitor & History",
            badge: jobs.length > 0 ? String(jobs.length) : undefined,
          },
        ]}
        rightSlot={
          health && (
            <span className="fr-mono" style={{ fontSize: 11.5, color: "var(--fr-text-muted)" }}>
              outputs: {health.outputs_dir}
            </span>
          )
        }
      />

      <main
        style={{
          maxWidth: "1440px",
          width: "100%",
          margin: "0 auto",
          padding: "18px 24px 36px",
          flex: 1,
        }}
      >
        {authRequired ? (
          <section
            className="fr-card"
            style={{ maxWidth: 460, margin: "48px auto", padding: "22px 24px" }}
          >
            <h2 style={{ margin: "0 0 6px", fontSize: 16, fontWeight: 700 }}>
              Authentication Required
            </h2>
            <p style={{ margin: "0 0 14px", fontSize: 13, color: "var(--fr-text-muted)" }}>
              This Frontier Studio server requires a bearer token. Sign in to establish an
              HttpOnly API session cookie for streaming logs and telemetry downloads.
            </p>
            <form
              onSubmit={handleAuthSubmit}
              style={{ display: "flex", flexDirection: "column", gap: 10 }}
            >
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12.5 }}>
                <span>Bearer Token</span>
                <input
                  type="password"
                  aria-label="Bearer Token"
                  className="fr-input fr-mono"
                  value={tokenInput}
                  onChange={(e) => setTokenInput(e.target.value)}
                  placeholder="Enter --auth-token"
                  autoComplete="off"
                />
              </label>
              {authError && (
                <div role="alert" style={{ fontSize: 12, color: "var(--fr-danger)" }}>
                  {authError}
                </div>
              )}
              <button
                type="submit"
                className="fr-btn fr-btn-primary"
                disabled={authSubmitting}
              >
                {authSubmitting ? "Signing in..." : "Sign In"}
              </button>
            </form>
          </section>
        ) : backendError ? (
          <EmptyState
            title="Cannot reach Frontier Studio backend"
            description={`${backendError} — Ensure \`frontier-ui --outputs-dir outputs/\` is running.`}
            tone="error"
            action={
              <button type="button" className="fr-btn fr-btn-primary" onClick={() => void loadBootstrap()}>
                Retry Connection
              </button>
            }
          />
        ) : (
          <>
            {inspectNotice && (
              <div
                role="status"
                className="fr-card"
                style={{
                  marginBottom: 14,
                  padding: "10px 14px",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 12,
                  borderColor: "var(--fr-warning)",
                  fontSize: 12.5,
                }}
              >
                <span>{inspectNotice}</span>
                <button
                  type="button"
                  className="fr-btn"
                  style={{ padding: "2px 8px", fontSize: 11.5 }}
                  onClick={() => setInspectNotice(null)}
                >
                  Dismiss
                </button>
              </div>
            )}
            {activeTab === "explorer" && (
              <ExplorerView
                runs={runs}
                selectedRunIds={selectedRunIds}
                onSelectRuns={(ids) => updateQuery({ runs: ids.join(",") })}
                onRefresh={handleRefresh}
                onOpenStudio={() => updateQuery({ tab: "studio" })}
                resolvedTheme={resolvedTheme}
              />
            )}

            {activeTab === "runtime" && (
              <LiveRuntimeView
                jobs={jobs}
                runs={runs}
                selectedJobId={query.job || null}
                selectedRunId={selectedRunIds[0] || null}
                onSelectJob={(job) => updateQuery({ job, runs: "" })}
                onSelectRun={(runId) => updateQuery({ runs: runId, job: "" })}
                onOpenStudio={() => updateQuery({ tab: "studio" })}
                resolvedTheme={resolvedTheme}
              />
            )}

            {activeTab === "studio" && (
              <ConfigStudioView
                schema={schema}
                presets={presets}
                onJobLaunched={handleJobLaunched}
              />
            )}

            {activeTab === "monitor" && (
              <RunMonitorView
                jobs={jobs}
                runs={runs}
                selectedJobId={query.job || null}
                onSelectJob={(job) => updateQuery({ job })}
                onCancelJob={handleCancelJob}
                onInspectRun={handleInspectRun}
                onOpenLiveRuntime={handleOpenLiveRuntime}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
};

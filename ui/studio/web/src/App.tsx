import React, { useCallback, useEffect, useState } from "react";
import {
  EmptyState,
  StatusBadge,
  TabNav,
  TopBar,
  useThemeMode,
  useUrlQueryState,
} from "@frontier/ui-shared";
import { api } from "./api/client";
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
  const [inspectNotice, setInspectNotice] = useState<string | null>(null);

  const loadRunsAndJobs = useCallback(async () => {
    try {
      const [h, r, j] = await Promise.all([api.health(), api.listRuns(), api.listJobs()]);
      setHealth(h);
      setRuns(r.runs);
      setJobs(j.jobs);
      setBackendError(null);
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    loadRunsAndJobs();
    api
      .getPresets()
      .then((res) => setPresets(res.presets))
      .catch(() => {});
    api
      .getSchema()
      .then((res) => setSchema(res))
      .catch(() => {});
  }, [loadRunsAndJobs]);

  // Poll jobs periodically when any job is active
  useEffect(() => {
    const hasActive = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (!hasActive) return;
    const id = setInterval(() => {
      loadRunsAndJobs();
    }, 1500);
    return () => clearInterval(id);
  }, [jobs, loadRunsAndJobs]);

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
    const matched =
      freshRuns.find((r) => r.run_id === runId) ??
      freshRuns.find((r) => r.run_id.startsWith(`${runId}__`));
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
        {backendError ? (
          <EmptyState
            title="Cannot reach Frontier Studio backend"
            description={`${backendError} — Ensure \`frontier-ui --outputs-dir outputs/\` is running.`}
            tone="error"
            action={
              <button type="button" className="fr-btn fr-btn-primary" onClick={loadRunsAndJobs}>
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

import React, { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Square, Terminal } from "lucide-react";
import { EmptyState, StatusBadge } from "@frontier/ui-shared";
import { api } from "../api/client";
import { predictorLabel } from "../computePredictor";
import type { JobRecord, RunDiffResponse, RunSummary } from "../api/client";

export interface RunMonitorViewProps {
  jobs: JobRecord[];
  runs: RunSummary[];
  selectedJobId: string | null;
  onSelectJob: (jobId: string) => void;
  onCancelJob: (jobId: string) => void;
  onInspectRun: (runId: string) => void;
  onOpenLiveRuntime?: (jobId: string) => void;
}

function statusTone(status: JobRecord["status"]): "info" | "success" | "danger" | "warning" | "neutral" {
  switch (status) {
    case "running":
      return "info";
    case "completed":
      return "success";
    case "failed":
      return "danger";
    case "cancelled":
      return "warning";
    default:
      return "neutral";
  }
}

export const RunMonitorView: React.FC<RunMonitorViewProps> = ({
  jobs,
  runs,
  selectedJobId,
  onSelectJob,
  onCancelJob,
  onInspectRun,
  onOpenLiveRuntime,
}) => {
  const [logLines, setLogLines] = useState<string[]>([]);
  const [logGap, setLogGap] = useState<{ from: number; to: number; count: number } | null>(null);
  const [baseRunId, setBaseRunId] = useState<string>("");
  const [headRunId, setHeadRunId] = useState<string>("");
  const [diff, setDiff] = useState<RunDiffResponse | null>(null);
  const [showAllDiffs, setShowAllDiffs] = useState(false);
  const logBoxRef = useRef<HTMLPreElement | null>(null);

  const activeJobId = selectedJobId || jobs[0]?.job_id || null;
  const activeJob = jobs.find((j) => j.job_id === activeJobId) ?? null;

  useEffect(() => {
    if (!activeJobId || typeof EventSource === "undefined") {
      setLogLines([]);
      setLogGap(null);
      return;
    }
    setLogLines([]);
    setLogGap(null);
    let alive = true;
    let done = false;
    let es: EventSource | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let reconnectAttempts = 0;
    let lastSeq = 0;
    let fallbackAccepted = 0;
    const MAX_RECONNECTS = 5;

    const connect = () => {
      if (!alive || done) return;
      let connFallbackIndex = 0;
      const source = new EventSource(api.logsUrl(activeJobId, lastSeq));
      es = source;
      source.onmessage = (ev) => {
        if (!alive || es !== source) return;
        try {
          const parsed = JSON.parse(ev.data) as { seq?: number; line?: string };
          if (parsed.line !== undefined) {
            if (typeof parsed.seq === "number" && Number.isFinite(parsed.seq)) {
              if (parsed.seq <= lastSeq) return;
              lastSeq = parsed.seq;
            } else {
              connFallbackIndex += 1;
              if (connFallbackIndex <= fallbackAccepted) return;
              fallbackAccepted = connFallbackIndex;
            }
            reconnectAttempts = 0;
            setLogLines((prev) => [...prev.slice(-1500), parsed.line!]);
          }
        } catch {
          // Ignore malformed SSE payload
        }
      };
      source.addEventListener("gap", (ev) => {
        if (!alive || es !== source) return;
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as {
            dropped_from?: number;
            dropped_to?: number;
            dropped_count?: number;
          };
          const rawTo =
            typeof parsed.dropped_to === "number" && Number.isFinite(parsed.dropped_to)
              ? Math.trunc(parsed.dropped_to)
              : null;
          if (rawTo === null || rawTo <= lastSeq) return;
          const rawFrom =
            typeof parsed.dropped_from === "number" && Number.isFinite(parsed.dropped_from)
              ? Math.trunc(parsed.dropped_from)
              : lastSeq + 1;
          const effectiveFrom = Math.max(rawFrom, lastSeq + 1);
          if (effectiveFrom > rawTo) return;
          const effectiveCount = rawTo - effectiveFrom + 1;
          lastSeq = rawTo;
          reconnectAttempts = 0;
          setLogGap((prev) =>
            prev
              ? {
                  from: Math.min(prev.from, effectiveFrom),
                  to: Math.max(prev.to, rawTo),
                  count: prev.count + effectiveCount,
                }
              : { from: effectiveFrom, to: rawTo, count: effectiveCount },
          );
        } catch {
          // Ignore malformed gap payload
        }
      });
      source.addEventListener("status", () => {
        done = true;
        source.close();
      });
      source.onerror = () => {
        if (!alive || es !== source) return;
        source.close();
        if (done || reconnectAttempts >= MAX_RECONNECTS) return;
        const delayMs = Math.min(500 * 2 ** reconnectAttempts, 4000);
        reconnectAttempts += 1;
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null;
          connect();
        }, delayMs);
      };
    };

    connect();
    return () => {
      alive = false;
      es?.close();
      if (reconnectTimer) clearTimeout(reconnectTimer);
    };
  }, [activeJobId]);

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [logLines]);

  useEffect(() => {
    if (runs.length < 2) {
      if (baseRunId) setBaseRunId("");
      if (headRunId) setHeadRunId("");
      return;
    }
    const ids = new Set(runs.map((r) => r.run_id));
    if (!baseRunId || !ids.has(baseRunId)) {
      setBaseRunId(runs[1].run_id);
    }
    if (!headRunId || !ids.has(headRunId)) {
      setHeadRunId(runs[0].run_id);
    }
  }, [runs, baseRunId, headRunId]);

  const baseRunMtime = runs.find((r) => r.run_id === baseRunId)?.mtime ?? 0;
  const headRunMtime = runs.find((r) => r.run_id === headRunId)?.mtime ?? 0;

  useEffect(() => {
    setShowAllDiffs(false);
    if (!baseRunId || !headRunId || baseRunId === headRunId) {
      setDiff(null);
      return;
    }
    let alive = true;
    api
      .diffRuns(baseRunId, headRunId)
      .then((res) => {
        if (alive) setDiff(res);
      })
      .catch(() => {
        if (alive) setDiff(null);
      });
    return () => {
      alive = false;
    };
  }, [baseRunId, headRunId, baseRunMtime, headRunMtime]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Job Queue + SSE Log Stream */}
      <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.1fr) minmax(0, 1fr)", gap: 16 }}>
        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <h3 style={{ margin: "0 0 10px", fontSize: 14, fontWeight: 700 }}>
            Simulation Jobs ({jobs.length})
          </h3>
          {jobs.length === 0 ? (
            <EmptyState
              title="No jobs submitted in this session"
              description="Use Preset & Config Studio to run a Dummy Check or full Frontier simulation."
            />
          ) : (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
              <thead>
                <tr style={{ borderBottom: "1px solid var(--fr-border)", textAlign: "left" }}>
                  <th style={{ padding: "6px 8px" }}>Run ID</th>
                  <th style={{ padding: "6px 8px" }}>Mode</th>
                  <th style={{ padding: "6px 8px" }}>Compute Predictor</th>
                  <th style={{ padding: "6px 8px" }}>Status</th>
                  <th style={{ padding: "6px 8px", textAlign: "right" }}>Duration</th>
                  <th style={{ padding: "6px 8px", textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => {
                  const selected = job.job_id === activeJobId;
                  return (
                    <tr
                      key={job.job_id}
                      onClick={() => onSelectJob(job.job_id)}
                      style={{
                        borderBottom: "1px solid var(--fr-border)",
                        backgroundColor: selected ? "var(--fr-surface-selected)" : "transparent",
                        cursor: "pointer",
                      }}
                    >
                      <td className="fr-mono" style={{ padding: "7px 8px", fontWeight: 600 }}>
                        {job.run_id}
                      </td>
                      <td className="fr-mono" style={{ padding: "7px 8px", fontSize: 11.5 }}>
                        {job.mode}
                      </td>
                      <td style={{ padding: "7px 8px" }}>{predictorLabel(job.compute_predictor)}</td>
                      <td style={{ padding: "7px 8px" }}>
                        <StatusBadge label={job.status} tone={statusTone(job.status)} />
                      </td>
                      <td className="fr-mono" style={{ padding: "7px 8px", textAlign: "right" }}>
                        {job.duration_s !== null ? `${job.duration_s.toFixed(1)}s` : "—"}
                      </td>
                      <td
                        style={{ padding: "7px 8px", textAlign: "right" }}
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div style={{ display: "inline-flex", gap: 6, justifyContent: "flex-end" }}>
                          {onOpenLiveRuntime && (
                            <button
                              type="button"
                              className="fr-btn"
                              style={{ padding: "3px 8px", fontSize: 11.5 }}
                              onClick={() => onOpenLiveRuntime(job.job_id)}
                            >
                              Live Runtime
                            </button>
                          )}
                          {(job.status === "running" || job.status === "queued") && (
                            <button
                              type="button"
                              className="fr-btn fr-btn-danger"
                              style={{ padding: "3px 8px", fontSize: 11.5 }}
                              onClick={() => onCancelJob(job.job_id)}
                            >
                              <Square size={11} /> Cancel
                            </button>
                          )}
                          {job.status === "completed" && (
                            <button
                              type="button"
                              className="fr-btn"
                              style={{ padding: "3px 8px", fontSize: 11.5 }}
                              onClick={() => onInspectRun(job.run_id)}
                            >
                              Inspect Results <ArrowUpRight size={12} />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </section>

        <section className="fr-card" style={{ padding: "14px 16px", display: "flex", flexDirection: "column" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <h3
              style={{
                margin: 0,
                fontSize: 14,
                fontWeight: 700,
                display: "inline-flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              <Terminal size={15} /> Live SSE Logs {activeJob ? `— ${activeJob.run_id}` : ""}
            </h3>
            {activeJob && <StatusBadge label={activeJob.status} tone={statusTone(activeJob.status)} />}
          </div>
          {logGap && (
            <div
              role="status"
              style={{
                marginBottom: 8,
                padding: "6px 10px",
                borderRadius: 6,
                backgroundColor: "var(--fr-warning-bg)",
                border: "1px solid var(--fr-warning-border)",
                color: "var(--fr-warning)",
                fontSize: 12,
              }}
            >
              [frontier-ui] Log gap: skipped {logGap.count} truncated lines (seq {logGap.from}..{logGap.to})
            </div>
          )}
          <pre
            ref={logBoxRef}
            className="fr-mono"
            style={{
              margin: 0,
              padding: 12,
              borderRadius: 8,
              backgroundColor: "#0f172a",
              color: "#e2e8f0",
              fontSize: 11.5,
              minHeight: 240,
              maxHeight: 360,
              overflowY: "auto",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
            }}
          >
            {logLines.length > 0
              ? logLines.join("\n")
              : activeJob
                ? "Waiting for SSE log output..."
                : "Select a job to stream its stdout/stderr logs."}
          </pre>
        </section>
      </div>

      {/* Run History config.json Diff Comparator */}
      <section className="fr-card" style={{ padding: "14px 16px" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 10,
            marginBottom: 10,
          }}
        >
          <h3 style={{ margin: 0, fontSize: 14, fontWeight: 700 }}>
            Run History config.json &amp; Metrics Diff
          </h3>
          {runs.length >= 2 && (
            <div style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 12.5 }}>
              <select
                aria-label="Base run"
                className="fr-select"
                value={baseRunId}
                onChange={(e) => setBaseRunId(e.target.value)}
              >
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    Base: {r.run_id} · {predictorLabel(r.compute_predictor)}
                  </option>
                ))}
              </select>
              <span>→</span>
              <select
                aria-label="Head run"
                className="fr-select"
                value={headRunId}
                onChange={(e) => setHeadRunId(e.target.value)}
              >
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    Head: {r.run_id} · {predictorLabel(r.compute_predictor)}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {runs.length < 2 ? (
          <div style={{ fontSize: 12.5, color: "var(--fr-text-muted)" }}>
            At least 2 indexed runs in outputs/ are needed to compare config.json differences.
          </div>
        ) : !diff ? (
          <div style={{ fontSize: 12.5, color: "var(--fr-text-muted)" }}>
            Choose two distinct runs above to inspect config and metric deltas.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
              {diff.metric_diffs.map((m) => (
                <div
                  key={m.metric}
                  style={{
                    padding: "6px 10px",
                    borderRadius: 6,
                    backgroundColor: "var(--fr-surface-subtle)",
                    fontSize: 12,
                  }}
                >
                  <div style={{ color: "var(--fr-text-muted)", fontSize: 11 }}>{m.metric}</div>
                  <div className="fr-mono" style={{ fontWeight: 600 }}>
                    {m.base !== null ? m.base.toFixed(2) : "—"} →{" "}
                    {m.head !== null ? m.head.toFixed(2) : "—"}
                  </div>
                </div>
              ))}
            </div>

            {diff.config_diffs.length === 0 ? (
              <div style={{ fontSize: 12.5, color: "var(--fr-text-muted)" }}>
                config.json parameters are identical between these two runs.
              </div>
            ) : (
              <div style={{ overflowX: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                  <thead>
                    <tr style={{ borderBottom: "1px solid var(--fr-border)", textAlign: "left" }}>
                      <th style={{ padding: "6px 8px" }}>Config Path</th>
                      <th style={{ padding: "6px 8px" }}>Base ({diff.base_id})</th>
                      <th style={{ padding: "6px 8px" }}>Head ({diff.head_id})</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(showAllDiffs ? diff.config_diffs : diff.config_diffs.slice(0, 60)).map((d) => (
                      <tr key={d.key} style={{ borderBottom: "1px solid var(--fr-border)" }}>
                        <td className="fr-mono" style={{ padding: "5px 8px", fontWeight: 600 }}>
                          {d.key}
                        </td>
                        <td className="fr-mono" style={{ padding: "5px 8px", color: "var(--fr-text-secondary)" }}>
                          {JSON.stringify(d.base)}
                        </td>
                        <td className="fr-mono" style={{ padding: "5px 8px", color: "var(--fr-accent)" }}>
                          {JSON.stringify(d.head)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {diff.config_diffs.length > 60 && (
                  <div
                    style={{
                      marginTop: 8,
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      fontSize: 12,
                      color: "var(--fr-text-muted)",
                    }}
                  >
                    <span>
                      {showAllDiffs
                        ? `Showing all ${diff.config_diffs.length} config differences`
                        : `Showing 60 of ${diff.config_diffs.length} config differences`}
                    </span>
                    <button
                      type="button"
                      className="fr-btn"
                      onClick={() => setShowAllDiffs((v) => !v)}
                    >
                      {showAllDiffs ? "Show first 60" : `Show all ${diff.config_diffs.length}`}
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};

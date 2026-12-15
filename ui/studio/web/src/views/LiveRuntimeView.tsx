import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, RotateCcw } from "lucide-react";
import { EChartPanel, EmptyState, KpiStrip, StatusBadge } from "@frontier/ui-shared";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../api/client";
import { predictorLabel } from "../computePredictor";
import type {
  JobRecord,
  RunSummary,
  RuntimeReplicaSample,
  RuntimeTimelineMeta,
  RuntimeTimelineSample,
} from "../api/client";

const RUNTIME_CHART_GROUP = "frontier-live-runtime";

export interface LiveRuntimeViewProps {
  jobs: JobRecord[];
  runs: RunSummary[];
  selectedJobId: string | null;
  selectedRunId: string | null;
  onSelectJob: (jobId: string) => void;
  onSelectRun: (runId: string) => void;
  onOpenStudio: () => void;
  resolvedTheme: "light" | "dark";
}

export interface ProjectedRuntimePoint {
  simTimeS: number;
  arrivalRateRps: number;
  waitingRequests: number;
  runningRequests: number;
  prefixCacheHitRatePct: number | null;
  prefixCacheQueries: number;
  prefixCacheHits: number;
  ttftP50Ms: number | null;
  ttftP95Ms: number | null;
  tpotP50Ms: number | null;
  tpotP95Ms: number | null;
  completedRps: number;
  outputTokensPerS: number;
  totalTokensPerS: number;
}

function mergeSamples(
  prev: RuntimeTimelineSample[],
  incoming: RuntimeTimelineSample[],
): RuntimeTimelineSample[] {
  if (incoming.length === 0) return prev;
  const byIdx = new Map<number, RuntimeTimelineSample>();
  for (const s of prev) byIdx.set(s.index, s);
  for (const s of incoming) byIdx.set(s.index, s);
  return Array.from(byIdx.values()).sort((a, b) => a.index - b.index);
}

function computePrefixCacheHitRatePct(
  enabled: boolean,
  hits: number,
  queries: number,
): number | null {
  if (!enabled || !Number.isFinite(queries) || queries <= 0 || !Number.isFinite(hits)) {
    return null;
  }
  return Number(((hits / queries) * 100).toFixed(2));
}

export function getAvailableReplicas(
  meta: RuntimeTimelineMeta | null,
  samples: RuntimeTimelineSample[],
  roleFilter: string,
): string[] {
  const observed = new Set<string>();
  let hasAnySampleReplicas = false;
  for (const s of samples) {
    for (const r of s.by_replica ?? []) {
      hasAnySampleReplicas = true;
      if (roleFilter === "ALL" || r.cluster_role === roleFilter) {
        observed.add(String(r.replica_id));
      }
    }
  }
  if (hasAnySampleReplicas) {
    return ["ALL", ...Array.from(observed).sort((a, b) => Number(a) - Number(b))];
  }

  const metaReplicas = meta?.replicas ?? [];
  const roleByReplicaId = new Map<number, string>();
  for (const r of metaReplicas) {
    const prevRole = roleByReplicaId.get(r.replica_id);
    if (prevRole !== undefined && prevRole !== r.cluster_role) {
      return ["ALL"];
    }
    roleByReplicaId.set(r.replica_id, r.cluster_role);
  }

  const reps = new Set<string>();
  for (const r of metaReplicas) {
    if (roleFilter === "ALL" || r.cluster_role === roleFilter) {
      reps.add(String(r.replica_id));
    }
  }
  return ["ALL", ...Array.from(reps).sort((a, b) => Number(a) - Number(b))];
}

export function projectSampleForFilter(
  sample: RuntimeTimelineSample,
  roleFilter: string,
  replicaFilter: string,
): ProjectedRuntimePoint {
  const aggregate = roleFilter === "ALL"
    ? sample
    : sample.by_role?.find((r) => r.cluster_role === roleFilter);
  if (replicaFilter === "ALL" && aggregate) {
    const queries = sample.prefix_cache_enabled ? aggregate.prefix_cache_query_blocks : 0;
    const hits = sample.prefix_cache_enabled ? aggregate.prefix_cache_hit_blocks : 0;
    return {
      simTimeS: sample.sim_time_s,
      arrivalRateRps: sample.arrival_rate_rps,
      waitingRequests: aggregate.waiting_requests,
      runningRequests: aggregate.running_requests,
      prefixCacheHitRatePct: computePrefixCacheHitRatePct(sample.prefix_cache_enabled, hits, queries),
      prefixCacheQueries: queries,
      prefixCacheHits: hits,
      ttftP50Ms: aggregate.ttft_p50_ms,
      ttftP95Ms: aggregate.ttft_p95_ms,
      tpotP50Ms: aggregate.tpot_p50_ms,
      tpotP95Ms: aggregate.tpot_p95_ms,
      completedRps: aggregate.completed_rps,
      outputTokensPerS: aggregate.output_tokens_per_s,
      totalTokensPerS: aggregate.total_tokens_per_s,
    };
  }

  const matched: RuntimeReplicaSample[] = (sample.by_replica ?? []).filter((rep) => {
    if (roleFilter !== "ALL" && rep.cluster_role !== roleFilter) return false;
    if (replicaFilter !== "ALL" && String(rep.replica_id) !== replicaFilter) return false;
    return true;
  });

  const waiting = matched.reduce((acc, r) => acc + r.waiting_requests, 0);
  const running = matched.reduce((acc, r) => acc + r.running_requests, 0);
  const rawQueries = matched.reduce((acc, r) => acc + r.prefix_cache_query_blocks, 0);
  const rawHits = matched.reduce((acc, r) => acc + r.prefix_cache_hit_blocks, 0);
  const queries = sample.prefix_cache_enabled ? rawQueries : 0;
  const hits = sample.prefix_cache_enabled ? rawHits : 0;
  const hitRatePct = computePrefixCacheHitRatePct(sample.prefix_cache_enabled, hits, queries);
  const singleReplica = matched.length === 1 ? matched[0] : null;

  return {
    simTimeS: sample.sim_time_s,
    arrivalRateRps: sample.arrival_rate_rps,
    waitingRequests: waiting,
    runningRequests: running,
    prefixCacheHitRatePct: hitRatePct,
    prefixCacheQueries: queries,
    prefixCacheHits: hits,
    ttftP50Ms: singleReplica ? singleReplica.ttft_p50_ms : null,
    ttftP95Ms: singleReplica ? singleReplica.ttft_p95_ms : null,
    tpotP50Ms: singleReplica ? singleReplica.tpot_p50_ms : null,
    tpotP95Ms: singleReplica ? singleReplica.tpot_p95_ms : null,
    completedRps: matched.reduce((acc, r) => acc + r.completed_rps, 0),
    outputTokensPerS: matched.reduce((acc, r) => acc + r.output_tokens_per_s, 0),
    totalTokensPerS: matched.reduce((acc, r) => acc + r.total_tokens_per_s, 0),
  };
}

function fmtNum(val: number | null | undefined, digits = 2, suffix = ""): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
  return `${val.toFixed(digits)}${suffix}`;
}

export const LiveRuntimeView: React.FC<LiveRuntimeViewProps> = ({
  jobs,
  runs,
  selectedJobId,
  selectedRunId,
  onSelectJob,
  onSelectRun,
  onOpenStudio,
  resolvedTheme,
}) => {
  const runningJob = useMemo(
    () => jobs.find((j) => j.status === "running" || j.status === "queued") ?? null,
    [jobs],
  );

  // Pick source mode: explicit job > running job > explicit run > most recent job > most recent run with timeline
  const defaultSource = useMemo<{ kind: "job" | "run"; id: string } | null>(() => {
    if (selectedJobId && jobs.some((j) => j.job_id === selectedJobId)) {
      return { kind: "job", id: selectedJobId };
    }
    if (selectedRunId && runs.some((r) => r.run_id === selectedRunId)) {
      return { kind: "run", id: selectedRunId };
    }
    if (runningJob) return { kind: "job", id: runningJob.job_id };
    if (jobs.length > 0) return { kind: "job", id: jobs[0].job_id };
    const runWithTl = runs.find((r) => r.has_runtime_timeline);
    if (runWithTl) return { kind: "run", id: runWithTl.run_id };
    if (runs.length > 0) return { kind: "run", id: runs[0].run_id };
    return null;
  }, [jobs, runs, runningJob, selectedJobId, selectedRunId]);

  const [source, setSource] = useState<{ kind: "job" | "run"; id: string } | null>(defaultSource);
  const [meta, setMeta] = useState<RuntimeTimelineMeta | null>(null);
  const [samples, setSamples] = useState<RuntimeTimelineSample[]>([]);
  const [streamStatus, setStreamStatus] = useState<string>("idle");
  const [available, setAvailable] = useState<boolean>(false);
  const [roleFilter, setRoleFilter] = useState<string>("ALL");
  const [replicaFilter, setReplicaFilter] = useState<string>("ALL");
  const [zoomRange, setZoomRange] = useState<{ start: number; end: number }>({ start: 0, end: 100 });
  const nextIndexRef = useRef<number>(0);

  // Sync external selection props or auto-attach when a new running job appears
  useEffect(() => {
    if (selectedJobId && jobs.some((j) => j.job_id === selectedJobId)) {
      setSource((prev) =>
        prev?.kind === "job" && prev.id === selectedJobId
          ? prev
          : { kind: "job", id: selectedJobId },
      );
      return;
    }
    if (selectedRunId && runs.some((r) => r.run_id === selectedRunId)) {
      setSource((prev) =>
        prev?.kind === "run" && prev.id === selectedRunId
          ? prev
          : { kind: "run", id: selectedRunId },
      );
      return;
    }
    if (!source && defaultSource) {
      setSource(defaultSource);
    }
  }, [selectedJobId, selectedRunId, jobs, runs, defaultSource, source]);

  const activeJob = useMemo(
    () => (source?.kind === "job" ? jobs.find((j) => j.job_id === source.id) ?? null : null),
    [jobs, source],
  );

  const predictor = source?.kind === "run"
    ? runs.find((run) => run.run_id === source.id)?.compute_predictor
    : activeJob?.compute_predictor;

  // Fetch initial timeline and subscribe to live SSE + incremental polling for active jobs
  useEffect(() => {
    if (!source) {
      setMeta(null);
      setSamples([]);
      setAvailable(false);
      setStreamStatus("idle");
      return;
    }

    let alive = true;
    nextIndexRef.current = 0;
    setSamples([]);
    setMeta(null);
    setAvailable(false);
    setRoleFilter("ALL");
    setReplicaFilter("ALL");
    setZoomRange({ start: 0, end: 100 });

    if (source.kind === "run") {
      setStreamStatus("completed");
      api
        .getRunRuntime(source.id)
        .then((res) => {
          if (!alive) return;
          setMeta(res.meta);
          setSamples(res.samples);
          setAvailable(res.available);
          nextIndexRef.current = res.next_index;
        })
        .catch(() => {
          if (!alive) return;
          setAvailable(false);
        });
      return () => {
        alive = false;
      };
    }

    // Source is a job (live or completed)
    const jobId = source.id;
    let es: EventSource | null = null;
    let pollTimer: ReturnType<typeof setInterval> | null = null;
    let terminal = false;

    const pollOnce = async () => {
      if (!alive || terminal) return;
      try {
        const res = await api.getJobRuntime(jobId, nextIndexRef.current);
        if (!alive) return;
        if (res.meta) setMeta(res.meta);
        if (res.samples.length > 0) {
          setSamples((prev) => mergeSamples(prev, res.samples));
          setAvailable(true);
        } else if (res.available) {
          setAvailable(true);
        }
        nextIndexRef.current = Math.max(nextIndexRef.current, res.next_index);
        setStreamStatus(res.status);
        if (res.status === "completed" || res.status === "failed" || res.status === "cancelled") {
          terminal = true;
          if (pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
          }
        }
      } catch {
        // Ignore transient poll errors while job initializes
      }
    };

    pollOnce();

    if (typeof EventSource !== "undefined") {
      es = new EventSource(api.jobRuntimeStreamUrl(jobId));
      es.addEventListener("status", (ev) => {
        if (!alive) return;
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as { status?: string };
          if (parsed.status) setStreamStatus(parsed.status);
        } catch {
          // Ignore malformed event
        }
      });
      es.addEventListener("meta", (ev) => {
        if (!alive) return;
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as RuntimeTimelineMeta;
          setMeta(parsed);
          setAvailable(true);
        } catch {
          // Ignore malformed event
        }
      });
      es.addEventListener("sample", (ev) => {
        if (!alive) return;
        try {
          const sample = JSON.parse((ev as MessageEvent).data) as RuntimeTimelineSample;
          setSamples((prev) => mergeSamples(prev, [sample]));
          nextIndexRef.current = Math.max(nextIndexRef.current, sample.index + 1);
          setAvailable(true);
        } catch {
          // Ignore malformed event
        }
      });
      es.addEventListener("done", (ev) => {
        if (!alive) return;
        terminal = true;
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as { status?: string };
          if (parsed.status) setStreamStatus(parsed.status);
        } catch {
          setStreamStatus("completed");
        }
        es?.close();
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      });
      es.onerror = () => {
        es?.close();
        if (!terminal && !pollTimer) {
          pollTimer = setInterval(pollOnce, 300);
        }
      };
    } else {
      pollTimer = setInterval(pollOnce, 300);
    }

    return () => {
      alive = false;
      es?.close();
      if (pollTimer) clearInterval(pollTimer);
    };
  }, [source?.kind, source?.id]);

  // Discover roles and replicas present in meta or samples
  const availableRoles = useMemo(() => {
    const roles = new Set<string>(meta?.roles ?? []);
    for (const s of samples) {
      for (const r of s.by_role ?? []) roles.add(r.cluster_role);
      for (const r of s.by_replica ?? []) roles.add(r.cluster_role);
    }
    return ["ALL", ...Array.from(roles).sort()];
  }, [meta, samples]);

  const availableReplicas = useMemo(
    () => getAvailableReplicas(meta, samples, roleFilter),
    [meta, samples, roleFilter],
  );

  const effectiveReplicaFilter =
    replicaFilter !== "ALL" && availableReplicas.includes(replicaFilter) ? replicaFilter : "ALL";

  useEffect(() => {
    if (replicaFilter !== "ALL" && !availableReplicas.includes(replicaFilter)) {
      setReplicaFilter("ALL");
    }
  }, [availableReplicas, replicaFilter]);

  const projected = useMemo(
    () => samples.map((s) => projectSampleForFilter(s, roleFilter, effectiveReplicaFilter)),
    [samples, roleFilter, effectiveReplicaFilter],
  );

  const rolePercentilesUnavailable = useMemo(() => {
    if (roleFilter === "ALL" || effectiveReplicaFilter !== "ALL" || samples.length === 0) {
      return false;
    }
    const hasRoleAgg = samples.some((s) =>
      (s.by_role ?? []).some((r) => r.cluster_role === roleFilter),
    );
    if (hasRoleAgg) return false;
    return samples.some(
      (s) => (s.by_replica ?? []).filter((r) => r.cluster_role === roleFilter).length > 1,
    );
  }, [samples, roleFilter, effectiveReplicaFilter]);

  const prefixCacheEnabled = useMemo(() => {
    if (meta?.prefix_cache_enabled) return true;
    return samples.some((s) => s.prefix_cache_enabled);
  }, [meta, samples]);

  const hasAnyPrefixQueries = useMemo(
    () => projected.some((p) => p.prefixCacheQueries > 0),
    [projected],
  );

  const xBounds = useMemo(() => {
    if (projected.length === 0) return { min: 0, max: 1 };
    const min = Math.min(0, projected[0].simTimeS);
    const max = Math.max(projected[projected.length - 1].simTimeS, min + 0.1);
    return { min, max };
  }, [projected]);

  const handleDataZoom = useCallback((next: { start: number; end: number }) => {
    setZoomRange((prev) => {
      if (Math.abs(prev.start - next.start) < 0.05 && Math.abs(prev.end - next.end) < 0.05) {
        return prev;
      }
      return next;
    });
  }, []);

  const buildBaseOption = useCallback(
    (
      yName: string,
      series: Array<Record<string, unknown>>,
      opts?: { yMin?: number; yMax?: number; showSlider?: boolean },
    ): EChartsCoreOption => ({
      animation: false,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "cross" },
      },
      axisPointer: {
        link: [{ xAxisIndex: "all" }],
      },
      legend: { bottom: opts?.showSlider ? 30 : 2, type: "scroll", textStyle: { fontSize: 11 } },
      grid: {
        top: 26,
        left: 56,
        right: 20,
        bottom: opts?.showSlider ? 66 : 44,
      },
      xAxis: {
        type: "value",
        name: "Simulated Time (s)",
        nameLocation: "middle",
        nameGap: 22,
        min: xBounds.min,
        max: xBounds.max,
        axisPointer: { show: true },
      },
      yAxis: {
        type: "value",
        name: yName,
        nameGap: 12,
        min: opts?.yMin ?? 0,
        ...(opts?.yMax !== undefined ? { max: opts.yMax } : {}),
      },
      dataZoom: [
        {
          type: "inside",
          xAxisIndex: 0,
          start: zoomRange.start,
          end: zoomRange.end,
        },
        ...(opts?.showSlider
          ? [
              {
                type: "slider",
                xAxisIndex: 0,
                height: 18,
                bottom: 4,
                start: zoomRange.start,
                end: zoomRange.end,
              },
            ]
          : []),
      ],
      series,
    }),
    [xBounds.min, xBounds.max, zoomRange.start, zoomRange.end],
  );

  // Group 1: Demand & scheduler
  const arrivalRateOption = useMemo(
    () =>
      buildBaseOption(
        "req/s",
        [
          {
            name: "Arrival Rate — Global Demand (req/s)",
            type: "line",
            showSymbol: projected.length === 1,
            smooth: false,
            lineStyle: { width: 2, color: "#2563eb" },
            itemStyle: { color: "#2563eb" },
            data: projected.map((p) => [p.simTimeS, p.arrivalRateRps]),
          },
        ],
        { showSlider: true },
      ),
    [buildBaseOption, projected],
  );

  const schedulerQueueOption = useMemo(
    () =>
      buildBaseOption(
        "Requests",
        [
          {
            name: "Waiting Requests",
            type: "line",
            showSymbol: projected.length === 1,
            smooth: false,
            lineStyle: { width: 2, color: "#dc2626" },
            itemStyle: { color: "#dc2626" },
            areaStyle: { opacity: 0.12, color: "#dc2626" },
            data: projected.map((p) => [p.simTimeS, p.waitingRequests]),
          },
          {
            name: "Running Requests",
            type: "line",
            showSymbol: projected.length === 1,
            smooth: false,
            lineStyle: { width: 2, color: "#059669" },
            itemStyle: { color: "#059669" },
            areaStyle: { opacity: 0.1, color: "#059669" },
            data: projected.map((p) => [p.simTimeS, p.runningRequests]),
          },
        ],
        { showSlider: true },
      ),
    [buildBaseOption, projected],
  );

  // Keep markers visible for isolated cache and latency observations between empty windows.
  const prefixCacheOption = useMemo(
    () =>
      buildBaseOption(
        "Hit Rate (%)",
        [
          {
            name: "Prefix Cache Hit Rate (%)",
            type: "line",
            showSymbol: true,
            symbolSize: 4,
            connectNulls: false,
            lineStyle: { width: 2, color: "#7c3aed" },
            itemStyle: { color: "#7c3aed" },
            data: projected.map((p) => [p.simTimeS, p.prefixCacheHitRatePct]),
          },
        ],
        { yMin: 0, yMax: 100 },
      ),
    [buildBaseOption, projected],
  );

  // Group 3: Latency (separate TTFT and TPOT panels)
  const ttftOption = useMemo(
    () =>
      buildBaseOption("TTFT (ms)", [
        {
          name: "TTFT p50 (ms)",
          type: "line",
          showSymbol: true,
          symbolSize: 4,
          connectNulls: false,
          lineStyle: { width: 2, color: "#0284c7" },
          itemStyle: { color: "#0284c7" },
          data: projected.map((p) => [p.simTimeS, p.ttftP50Ms]),
        },
        {
          name: "TTFT p95 (ms)",
          type: "line",
          showSymbol: true,
          symbolSize: 4,
          connectNulls: false,
          lineStyle: { width: 2, type: "dashed", color: "#d97706" },
          itemStyle: { color: "#d97706" },
          data: projected.map((p) => [p.simTimeS, p.ttftP95Ms]),
        },
      ]),
    [buildBaseOption, projected],
  );

  const tpotOption = useMemo(
    () =>
      buildBaseOption("TPOT (ms)", [
        {
          name: "TPOT p50 (ms)",
          type: "line",
          showSymbol: true,
          symbolSize: 4,
          connectNulls: false,
          lineStyle: { width: 2, color: "#0891b2" },
          itemStyle: { color: "#0891b2" },
          data: projected.map((p) => [p.simTimeS, p.tpotP50Ms]),
        },
        {
          name: "TPOT p95 (ms)",
          type: "line",
          showSymbol: true,
          symbolSize: 4,
          connectNulls: false,
          lineStyle: { width: 2, type: "dashed", color: "#e11d48" },
          itemStyle: { color: "#e11d48" },
          data: projected.map((p) => [p.simTimeS, p.tpotP95Ms]),
        },
      ]),
    [buildBaseOption, projected],
  );

  // Group 4: Throughput
  const completedRpsOption = useMemo(
    () =>
      buildBaseOption("req/s", [
        {
          name: "Completed Requests/s",
          type: "line",
          showSymbol: projected.length === 1,
          lineStyle: { width: 2, color: "#16a34a" },
          itemStyle: { color: "#16a34a" },
          data: projected.map((p) => [p.simTimeS, p.completedRps]),
        },
      ]),
    [buildBaseOption, projected],
  );

  const tokenThroughputOption = useMemo(
    () =>
      buildBaseOption("tok/s", [
        {
          name: "Output Tokens/s",
          type: "line",
          showSymbol: projected.length === 1,
          lineStyle: { width: 2, color: "#2563eb" },
          itemStyle: { color: "#2563eb" },
          data: projected.map((p) => [p.simTimeS, p.outputTokensPerS]),
        },
        {
          name: "Total Tokens/s",
          type: "line",
          showSymbol: projected.length === 1,
          lineStyle: { width: 2, color: "#9333ea" },
          itemStyle: { color: "#9333ea" },
          data: projected.map((p) => [p.simTimeS, p.totalTokensPerS]),
        },
      ]),
    [buildBaseOption, projected],
  );

  // Summary KPIs
  const latest = projected.length > 0 ? projected[projected.length - 1] : null;
  const peakWaiting = projected.reduce((m, p) => Math.max(m, p.waitingRequests), 0);
  const peakRunning = projected.reduce((m, p) => Math.max(m, p.runningRequests), 0);
  const totalQueries = projected.reduce((s, p) => s + p.prefixCacheQueries, 0);
  const totalHits = projected.reduce((s, p) => s + p.prefixCacheHits, 0);
  const overallHitRateStr =
    prefixCacheEnabled && totalQueries > 0
      ? `${((totalHits / totalQueries) * 100).toFixed(1)}%`
      : "N/A";
  const latestTtftP50 = [...projected].reverse().find((p) => p.ttftP50Ms !== null)?.ttftP50Ms ?? null;
  const latestTpotP50 = [...projected].reverse().find((p) => p.tpotP50Ms !== null)?.tpotP50Ms ?? null;
  const isLive = streamStatus === "running" || streamStatus === "queued";

  const sourceSelectValue = source ? `${source.kind}:${source.id}` : "";

  if (jobs.length === 0 && runs.length === 0) {
    return (
      <EmptyState
        title="No active jobs or saved runs with runtime timelines"
        description="Launch a simulation from Config Studio to stream live simulated-time demand, scheduler queues, prefix cache hit rate, latency, and throughput."
        action={
          <button type="button" className="fr-btn fr-btn-primary" onClick={onOpenStudio}>
            Open Config Studio
          </button>
        }
      />
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Top Toolbar: Source Selector, Live Status, Role/Replica Filters, Zoom Reset */}
      <section
        className="fr-card"
        style={{
          padding: "12px 16px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <span
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              fontWeight: 700,
              fontSize: 13.5,
            }}
          >
            <Activity size={15} /> Live Runtime Timeline
          </span>

          <select
            aria-label="Runtime source"
            className="fr-select"
            value={sourceSelectValue}
            onChange={(e) => {
              const raw = e.target.value;
              const idx = raw.indexOf(":");
              if (idx === -1) return;
              const kind = raw.slice(0, idx) as "job" | "run";
              const id = raw.slice(idx + 1);
              setSource({ kind, id });
              if (kind === "job") onSelectJob(id);
              else onSelectRun(id);
            }}
          >
            {jobs.length > 0 && (
              <optgroup label="Jobs (Live & Recent)">
                {jobs.map((j) => (
                  <option key={`job:${j.job_id}`} value={`job:${j.job_id}`}>
                    [Job {j.status}] {j.run_id} ({j.job_id})
                  </option>
                ))}
              </optgroup>
            )}
            {runs.length > 0 && (
              <optgroup label="Saved Runs (outputs/)">
                {runs.map((r) => (
                  <option key={`run:${r.run_id}`} value={`run:${r.run_id}`}>
                    [Run{r.has_runtime_timeline ? " · timeline" : ""}] {r.run_id} ({r.sys_arch})
                  </option>
                ))}
              </optgroup>
            )}
          </select>

          <StatusBadge
            label={
              isLive
                ? `LIVE · ${streamStatus} (${samples.length} windows)`
                : `PERSISTED · ${streamStatus} (${samples.length} windows)`
            }
            tone={isLive ? "info" : streamStatus === "failed" ? "danger" : "success"}
          />
          {meta?.sys_arch && <StatusBadge label={meta.sys_arch} tone="neutral" />}
          {source && <StatusBadge label={`Compute · ${predictorLabel(predictor)}`} tone="info" />}
          {activeJob?.mode && <StatusBadge label={activeJob.mode} tone="neutral" />}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", fontSize: 12.5 }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            Role:
            <select
              aria-label="Runtime cluster role filter"
              className="fr-select"
              value={roleFilter}
              onChange={(e) => setRoleFilter(e.target.value)}
            >
              {availableRoles.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            Replica:
            <select
              aria-label="Runtime replica filter"
              className="fr-select"
              value={effectiveReplicaFilter}
              onChange={(e) => setReplicaFilter(e.target.value)}
            >
              {availableReplicas.map((rep) => (
                <option key={rep} value={rep}>
                  {rep === "ALL" ? "ALL" : `replica ${rep}`}
                </option>
              ))}
            </select>
          </label>

          {(zoomRange.start > 0.1 || zoomRange.end < 99.9) && (
            <button
              type="button"
              className="fr-btn"
              onClick={() => setZoomRange({ start: 0, end: 100 })}
            >
              <RotateCcw size={13} /> Reset Zoom
            </button>
          )}
        </div>
      </section>

      {!available && !isLive ? (
        <EmptyState
          title="No runtime_timeline.jsonl found for this run"
          description="Runs launched from Frontier Studio (or with FRONTIER_RUNTIME_TIMELINE=1) record incremental simulated-time scheduler, prefix-cache, latency, and throughput timelines."
          action={
            <button type="button" className="fr-btn fr-btn-primary" onClick={onOpenStudio}>
              Launch Run in Config Studio
            </button>
          }
        />
      ) : (
        <>
          <KpiStrip
            items={[
              {
                label: "Simulated Time",
                value: latest ? `${latest.simTimeS.toFixed(2)} s` : "0.00 s",
                sublabel: meta?.window_s ? `window=${meta.window_s}s · shared zoom & cursor` : "waiting for samples",
              },
              {
                label: "Peak Waiting / Running",
                value: `${peakWaiting} / ${peakRunning}`,
                sublabel: latest
                  ? `latest: ${latest.waitingRequests} waiting · ${latest.runningRequests} running`
                  : "scheduler queue",
                tone: peakWaiting > 0 ? "warning" : "neutral",
              },
              {
                label: "Prefix Cache Hit Ratio",
                value: overallHitRateStr,
                sublabel: !prefixCacheEnabled
                  ? "Prefix caching disabled (N/A)"
                  : totalQueries > 0
                    ? `${totalHits} / ${totalQueries} blocks`
                    : "No queried blocks yet (N/A)",
              },
              {
                label: "Latest TTFT / TPOT p50",
                value: `${fmtNum(latestTtftP50, 2, " ms")} / ${fmtNum(latestTpotP50, 2, " ms")}`,
                sublabel: latest
                  ? `${latest.outputTokensPerS.toFixed(1)} out tok/s · ${latest.completedRps.toFixed(2)} req/s`
                  : "per-window latency",
              },
            ]}
          />

          {/* Group 1: Demand & Scheduler */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700, color: "var(--fr-text-secondary)" }}>
              Demand &amp; Scheduler
            </h3>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(440px, 1fr))", gap: 14 }}>
              <section className="fr-card" style={{ padding: "12px 14px" }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                    marginBottom: 4,
                  }}
                >
                  <span style={{ fontWeight: 700, fontSize: 13 }}>
                    Arrival Rate (req/s) · Global Demand
                  </span>
                  <span style={{ fontSize: 11, color: "var(--fr-text-muted)" }}>
                    {roleFilter !== "ALL" || effectiveReplicaFilter !== "ALL"
                      ? "Global demand (unfiltered)"
                      : "Global system demand"}
                  </span>
                </div>
                <EChartPanel
                  option={arrivalRateOption}
                  height={250}
                  group={RUNTIME_CHART_GROUP}
                  resolvedTheme={resolvedTheme}
                  onDataZoom={handleDataZoom}
                />
              </section>

              <section className="fr-card" style={{ padding: "12px 14px" }}>
                <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4 }}>
                  Waiting &amp; Running Requests (counts)
                </div>
                <EChartPanel
                  option={schedulerQueueOption}
                  height={250}
                  group={RUNTIME_CHART_GROUP}
                  resolvedTheme={resolvedTheme}
                  onDataZoom={handleDataZoom}
                />
              </section>
            </div>
          </div>

          {/* Group 2: Prefix Cache */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700, color: "var(--fr-text-secondary)" }}>
                Prefix Cache
              </h3>
              {(!prefixCacheEnabled || !hasAnyPrefixQueries) && (
                <StatusBadge
                  label={!prefixCacheEnabled ? "N/A · prefix caching disabled" : "N/A · no queries"}
                  tone="neutral"
                />
              )}
            </div>
            <section className="fr-card" style={{ padding: "12px 14px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                <span style={{ fontWeight: 700, fontSize: 13 }}>
                  Hit Rate per Window (hit blocks / queried blocks)
                </span>
                <span className="fr-mono" style={{ fontSize: 11.5, color: "var(--fr-text-muted)" }}>
                  Overall: {overallHitRateStr}
                </span>
              </div>
              {!prefixCacheEnabled ? (
                <div
                  style={{
                    height: 120,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    color: "var(--fr-text-muted)",
                    fontSize: 13,
                  }}
                >
                  N/A — Prefix caching is disabled for this run.
                </div>
              ) : (
                <EChartPanel
                  option={prefixCacheOption}
                  height={210}
                  group={RUNTIME_CHART_GROUP}
                  resolvedTheme={resolvedTheme}
                  onDataZoom={handleDataZoom}
                />
              )}
            </section>
          </div>

          {/* Group 3: Latency (Separate TTFT and TPOT panels) */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700, color: "var(--fr-text-secondary)" }}>
                Latency (ms, p50 / p95 per window)
              </h3>
              {rolePercentilesUnavailable && (
                <StatusBadge
                  label="N/A · multi-replica role percentiles unavailable in legacy data"
                  tone="neutral"
                />
              )}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(440px, 1fr))", gap: 14 }}>
              <section className="fr-card" style={{ padding: "12px 14px" }}>
                <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4 }}>
                  TTFT (ms · p50 / p95) · Arrival to prefill completion
                </div>
                <EChartPanel
                  option={ttftOption}
                  height={240}
                  group={RUNTIME_CHART_GROUP}
                  resolvedTheme={resolvedTheme}
                  onDataZoom={handleDataZoom}
                />
              </section>

              <section className="fr-card" style={{ padding: "12px 14px" }}>
                <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4 }}>
                  TPOT (ms · p50 / p95)
                </div>
                <EChartPanel
                  option={tpotOption}
                  height={240}
                  group={RUNTIME_CHART_GROUP}
                  resolvedTheme={resolvedTheme}
                  onDataZoom={handleDataZoom}
                />
              </section>
            </div>
          </div>

          {/* Group 4: Throughput */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700, color: "var(--fr-text-secondary)" }}>
              Throughput
            </h3>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(440px, 1fr))", gap: 14 }}>
              <section className="fr-card" style={{ padding: "12px 14px" }}>
                <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4 }}>
                  Completed Requests/s
                </div>
                <EChartPanel
                  option={completedRpsOption}
                  height={240}
                  group={RUNTIME_CHART_GROUP}
                  resolvedTheme={resolvedTheme}
                  onDataZoom={handleDataZoom}
                />
              </section>

              <section className="fr-card" style={{ padding: "12px 14px" }}>
                <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 4 }}>
                  Output &amp; Total Tokens/s
                </div>
                <EChartPanel
                  option={tokenThroughputOption}
                  height={240}
                  group={RUNTIME_CHART_GROUP}
                  resolvedTheme={resolvedTheme}
                  onDataZoom={handleDataZoom}
                />
              </section>
            </div>
          </div>
        </>
      )}
    </div>
  );
};

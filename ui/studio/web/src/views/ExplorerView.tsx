import React, { useEffect, useMemo, useState } from "react";
import { Download, ExternalLink, RefreshCw } from "lucide-react";
import {
  EChartPanel,
  EmptyState,
  KpiStrip,
  StatusBadge,
} from "@frontier/ui-shared";
import { api } from "../api/client";
import { predictorLabel } from "../computePredictor";
import type {
  CdfResponse,
  ParetoResponse,
  RequestsPageResponse,
  RunSummary,
  SeriesResponse,
} from "../api/client";

export interface ExplorerViewProps {
  runs: RunSummary[];
  selectedRunIds: string[];
  onSelectRuns: (ids: string[]) => void;
  onRefresh: () => void;
  onOpenStudio: () => void;
  resolvedTheme: "light" | "dark";
}

const DEFAULT_METRICS = [
  "batch_tokens",
  "stage_execution_time_ms",
  "batch_size",
  "memory_usage_percent",
  "busy_time_percent",
  "mfu",
  "request_ttft_ms",
  "request_tpot_ms",
];

const UTILIZATION_METRICS = new Set([
  "memory_usage_percent",
  "busy_time_percent",
  "mfu",
]);

function fmtMs(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(1)} ms`;
}

function summarizeUtilizationKpi(
  summaries: RunSummary["utilization_summaries"],
): { value: string; sublabel: string } | null {
  if (!summaries || typeof summaries !== "object") return null;
  const metricStats: Array<{ key: string; mean: number; peak: number | null }> = [];
  for (const [metric, entries] of Object.entries(summaries)) {
    if (!Array.isArray(entries) || entries.length === 0) continue;
    const means = entries
      .map((entry) => entry?.weighted_mean)
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    if (means.length === 0) continue;
    const maxes = entries
      .map((entry) => entry?.max)
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    const mean = means.reduce((acc, v) => acc + v, 0) / means.length;
    const peak = maxes.length > 0 ? Math.max(...maxes) : null;
    metricStats.push({ key: metric, mean, peak });
  }
  if (metricStats.length === 0) return null;
  const top = metricStats.slice(0, 2);
  const fmtMetric = (key: string, val: number, prefix = "") => {
    const label = key === "mfu" ? "MFU" : key.replace(/_percent$/, "").replace(/_/g, " ");
    const formatted = key === "mfu" ? val.toFixed(2) : `${val.toFixed(1)}%`;
    return prefix ? `${prefix} ${label} ${formatted}` : `${label} ${formatted}`;
  };
  return {
    value: top.map((m) => fmtMetric(m.key, m.mean)).join(" · "),
    sublabel: top
      .filter((m) => m.peak !== null)
      .map((m) => fmtMetric(m.key, m.peak!, "max"))
      .join(" · "),
  };
}

export function escapeHtml(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function formatParetoTooltip(data: {
  name: string;
  value: [number, number];
  arch: string;
  gpus: number | null;
}): string {
  const gpuLabel = data.gpus !== null && data.gpus !== undefined ? `${data.gpus} GPUs` : "Unknown GPUs";
  return `<strong>${escapeHtml(data.name)}</strong><br/>${escapeHtml(data.arch)} (${gpuLabel})<br/>X: ${data.value[0]}<br/>Y: ${data.value[1]} ms`;
}

export const ExplorerView: React.FC<ExplorerViewProps> = ({
  runs,
  selectedRunIds,
  onSelectRuns,
  onRefresh,
  onOpenStudio,
  resolvedTheme,
}) => {
  const [archFilter, setArchFilter] = useState("ALL");
  const [roleFilter, setRoleFilter] = useState("ALL");
  const [replicaFilter, setReplicaFilter] = useState("ALL");
  const [stageFilter, setStageFilter] = useState("ALL");
  const [primaryMetric, setPrimaryMetric] = useState("batch_tokens");
  const [secondaryMetric, setSecondaryMetric] = useState("stage_execution_time_ms");
  const [maxPoints, setMaxPoints] = useState(500);
  const [cdfMetric, setCdfMetric] = useState<"ttft" | "client_ttft" | "tpot" | "request_e2e_time">("ttft");

  const [paretoX, setParetoX] = useState("tokens_per_second_per_gpu");
  const [paretoY, setParetoY] = useState("ttft_p50");
  const [gpuHourCost, setGpuHourCost] = useState(4.0);
  const [gpuHourCostInput, setGpuHourCostInput] = useState("4");
  const [slaLimitMs, setSlaLimitMs] = useState<string>("");

  const [seriesA, setSeriesA] = useState<SeriesResponse | null>(null);
  const [seriesB, setSeriesB] = useState<SeriesResponse | null>(null);
  const [knownReplicas, setKnownReplicas] = useState<string[]>([]);
  const [knownStages, setKnownStages] = useState<string[]>([]);
  const [cdfsByRun, setCdfsByRun] = useState<Record<string, CdfResponse>>({});
  const [pareto, setPareto] = useState<ParetoResponse | null>(null);
  const [reqPage, setReqPage] = useState(1);
  const [reqSort, setReqSort] = useState("ttft");
  const [reqOrder, setReqOrder] = useState<"asc" | "desc">("desc");
  const [requestsData, setRequestsData] = useState<RequestsPageResponse | null>(null);

  const visibleRuns = useMemo(
    () =>
      runs.filter((r) => {
        if (archFilter !== "ALL" && r.sys_arch !== archFilter) return false;
        if (roleFilter !== "ALL" && !r.cluster_roles.includes(roleFilter)) return false;
        return true;
      }),
    [runs, archFilter, roleFilter],
  );

  const activeRunIds = useMemo(() => {
    const valid = selectedRunIds.filter((id) => visibleRuns.some((r) => r.run_id === id));
    if (valid.length > 0) return valid;
    return visibleRuns.length > 0 ? [visibleRuns[0].run_id] : [];
  }, [selectedRunIds, visibleRuns]);

  const activeRunKey = activeRunIds.join(",");

  const runsFingerprint = useMemo(
    () => runs.map((r) => `${r.run_id}:${r.mtime}`).join("|"),
    [runs],
  );

  const activeRunFingerprint = useMemo(
    () =>
      activeRunIds
        .map((id) => {
          const match = runs.find((r) => r.run_id === id);
          return `${id}:${match?.mtime ?? 0}`;
        })
        .join(","),
    [activeRunIds, runs],
  );

  useEffect(() => {
    setReplicaFilter("ALL");
    setStageFilter("ALL");
  }, [activeRunKey]);

  const primaryRun = useMemo(
    () => runs.find((r) => r.run_id === activeRunIds[0]) ?? null,
    [runs, activeRunIds],
  );

  const allRoles = useMemo(() => {
    const set = new Set<string>();
    runs.forEach((r) => r.cluster_roles.forEach((role) => set.add(role)));
    return ["ALL", ...Array.from(set).sort()];
  }, [runs]);

  const allMetrics = useMemo(() => {
    const set = new Set<string>(DEFAULT_METRICS);
    runs.forEach((r) => r.available_series.forEach((m) => set.add(m)));
    return Array.from(set);
  }, [runs]);

  useEffect(() => {
    const targetIds = activeRunKey ? activeRunKey.split(",") : [];
    if (targetIds.length === 0) {
      setSeriesA(null);
      setSeriesB(null);
      return;
    }
    let alive = true;
    Promise.all([
      api.getSeries({
        runIds: targetIds,
        metric: primaryMetric,
        clusterRole: roleFilter,
        replicaId: replicaFilter,
        stageId: stageFilter,
        maxPoints,
      }),
      api.getSeries({
        runIds: targetIds,
        metric: secondaryMetric,
        clusterRole: roleFilter,
        replicaId: replicaFilter,
        stageId: stageFilter,
        maxPoints,
      }),
    ])
      .then(([a, b]) => {
        if (!alive) return;
        setSeriesA(a);
        setSeriesB(b);
        if (replicaFilter === "ALL" && stageFilter === "ALL") {
          const reps = new Set<string>();
          const stgs = new Set<string>();
          for (const entry of [...(a.series ?? []), ...(b.series ?? [])]) {
            if (entry.labels.replica_id !== undefined) reps.add(String(entry.labels.replica_id));
            if (entry.labels.stage_id !== undefined) stgs.add(String(entry.labels.stage_id));
          }
          setKnownReplicas(Array.from(reps).sort((x, y) => Number(x) - Number(y)));
          setKnownStages(Array.from(stgs).sort((x, y) => Number(x) - Number(y)));
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [
    activeRunKey,
    activeRunFingerprint,
    primaryMetric,
    secondaryMetric,
    roleFilter,
    replicaFilter,
    stageFilter,
    maxPoints,
  ]);

  useEffect(() => {
    const targetIds = activeRunKey ? activeRunKey.split(",") : [];
    if (targetIds.length === 0) {
      setCdfsByRun({});
      return;
    }
    let alive = true;
    Promise.all(
      targetIds.slice(0, 6).map(async (id) => [id, await api.getCdf(id)] as const),
    )
      .then((entries) => {
        if (!alive) return;
        const next: Record<string, CdfResponse> = {};
        for (const [id, data] of entries) next[id] = data;
        setCdfsByRun(next);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [activeRunKey, activeRunFingerprint]);

  useEffect(() => {
    if (!runsFingerprint) {
      setPareto(null);
      return;
    }
    let alive = true;
    api
      .getPareto({ xMetric: paretoX, yMetric: paretoY, gpuHourCost })
      .then((res) => {
        if (alive) setPareto(res);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [runsFingerprint, paretoX, paretoY, gpuHourCost]);

  const primaryRunId = primaryRun?.run_id ?? null;
  const primaryRunMtime = primaryRun?.mtime ?? 0;

  useEffect(() => {
    setReqPage(1);
  }, [primaryRunId]);

  useEffect(() => {
    if (!primaryRunId) {
      setRequestsData(null);
      return;
    }
    let alive = true;
    api
      .getRequests(primaryRunId, reqPage, 25, reqSort, reqOrder)
      .then((res) => {
        if (alive) setRequestsData(res);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [primaryRunId, primaryRunMtime, reqPage, reqSort, reqOrder]);

  const toggleRun = (runId: string) => {
    if (activeRunIds.includes(runId)) {
      if (activeRunIds.length === 1) return;
      onSelectRuns(activeRunIds.filter((x) => x !== runId));
    } else {
      onSelectRuns([...activeRunIds, runId]);
    }
  };

  const buildSeriesOption = (resp: SeriesResponse | null, title: string) => {
    const list = resp?.series ?? [];
    return {
      tooltip: { trigger: "axis" },
      legend: { bottom: 2, type: "scroll", textStyle: { fontSize: 11 } },
      dataZoom: [{ type: "inside" }],
      grid: { top: 36, left: 56, right: 24, bottom: 72 },
      xAxis: {
        type: "value",
        name: list[0]?.x_label ?? "sim_time_s",
        nameLocation: "middle",
        nameGap: 24,
      },
      yAxis: {
        type: "value",
        name: list[0]?.y_unit ?? title,
        nameGap: 14,
      },
      series: list.map((s) => {
        const labelParts = [
          s.labels.cluster_role ? `role="${s.labels.cluster_role}"` : "",
          s.labels.replica_id !== undefined ? `r="${s.labels.replica_id}"` : "",
          s.labels.stage_id !== undefined ? `s="${s.labels.stage_id}"` : "",
          s.labels.lane ? `lane="${s.labels.lane}"` : "",
          s.labels.scope ? `scope="${s.labels.scope}"` : "",
        ].filter(Boolean);
        return {
          name:
            labelParts.length > 0
              ? `${s.labels.run_id}{${labelParts.join(",")}}`
              : s.labels.run_id,
          type: "line",
          showSymbol: s.points.length <= 25,
          smooth: false,
          data: s.points,
        };
      }),
    };
  };

  const seriesAOption = useMemo(
    () => buildSeriesOption(seriesA, primaryMetric),
    [seriesA, primaryMetric],
  );
  const seriesBOption = useMemo(
    () => buildSeriesOption(seriesB, secondaryMetric),
    [seriesB, secondaryMetric],
  );

  const hasClientTtft = useMemo(
    () =>
      Object.values(cdfsByRun).some(
        (d) =>
          (Array.isArray(d.cdfs?.client_ttft) && d.cdfs.client_ttft.length > 0) ||
          Boolean(
            d.breakdown?.client_ttft && Object.keys(d.breakdown.client_ttft).length > 0,
          ),
      ),
    [cdfsByRun],
  );

  const effectiveCdfMetric = cdfMetric === "client_ttft" && !hasClientTtft ? "ttft" : cdfMetric;

  useEffect(() => {
    if (cdfMetric === "client_ttft" && !hasClientTtft) {
      setCdfMetric("ttft");
    }
  }, [cdfMetric, hasClientTtft]);

  const cdfOption = useMemo(() => {
    const series = Object.entries(cdfsByRun)
      .filter(([, d]) => Boolean(d.cdfs[effectiveCdfMetric]))
      .map(([runId, d]) => ({
        name: runId,
        type: "line",
        showSymbol: false,
        data: d.cdfs[effectiveCdfMetric],
      }));
    return {
      tooltip: { trigger: "axis" },
      legend: { bottom: 2, type: "scroll", textStyle: { fontSize: 11 } },
      grid: { top: 36, left: 54, right: 24, bottom: 72 },
      xAxis: { type: "value", name: `${effectiveCdfMetric} (ms)`, nameLocation: "middle", nameGap: 24 },
      yAxis: { type: "value", name: "CDF (%)", nameGap: 14, min: 0, max: 100 },
      series,
    };
  }, [cdfsByRun, effectiveCdfMetric]);

  const breakdownOption = useMemo(() => {
    const runIds = Object.keys(cdfsByRun);
    const getTtftVal = (rid: string, key: string): number => {
      const b = cdfsByRun[rid]?.breakdown.ttft ?? {};
      return b[key] ?? 0;
    };
    const getClientVal = (rid: string, key: string): number => {
      const b = cdfsByRun[rid]?.breakdown.client_ttft ?? {};
      return b[key] ?? 0;
    };

    const hasOther = runIds.some((rid) => getTtftVal(rid, "ttft_other") > 0);
    const hasClientTtftBreakdown = runIds.some((rid) => {
      const c = cdfsByRun[rid]?.breakdown.client_ttft;
      return Boolean(c && Object.keys(c).length > 0);
    });

    const ttftParts = [
      { key: "request_first_scheduling_delay", label: "TTFT · Scheduling Delay", color: "#dc2626" },
      { key: "ttft_prefill_only", label: "TTFT · Prefill Execution", color: "#2563eb" },
      ...(hasOther
        ? [{ key: "ttft_other", label: "TTFT · Prefill Residual", color: "#94a3b8" }]
        : []),
    ];

    const series: Array<Record<string, unknown>> = ttftParts.map((p) => ({
      name: p.label,
      type: "bar",
      stack: "ttft",
      itemStyle: { color: p.color },
      data: runIds.map((rid) => Number(getTtftVal(rid, p.key).toFixed(2))),
    }));

    if (hasClientTtftBreakdown) {
      const clientParts = [
        { key: "ttft", label: "Client TTFT · Prefill (TTFT)", color: "#0284c7" },
        { key: "ttft_kv_transfer", label: "Client TTFT · KV Transfer", color: "#d97706" },
        { key: "client_ttft_decode_handoff", label: "Client TTFT · Decode Handoff", color: "#7c3aed" },
      ];
      for (const cp of clientParts) {
        series.push({
          name: cp.label,
          type: "bar",
          stack: "client_ttft",
          itemStyle: { color: cp.color },
          data: runIds.map((rid) => {
            const c = cdfsByRun[rid]?.breakdown.client_ttft;
            if (!c || Object.keys(c).length === 0) return null;
            return Number(getClientVal(rid, cp.key).toFixed(2));
          }),
        });
      }
    }

    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { bottom: 2, type: "scroll", textStyle: { fontSize: 11 } },
      grid: { top: 36, left: 56, right: 20, bottom: runIds.length > 3 ? 76 : 56 },
      xAxis: {
        type: "category",
        data: runIds,
        axisLabel: { fontSize: 10.5, interval: 0, rotate: runIds.length > 3 ? 14 : 0 },
      },
      yAxis: { type: "value", name: "Mean ms", nameGap: 14 },
      series,
    };
  }, [cdfsByRun]);

  const paretoOption = useMemo(() => {
    const pts = pareto?.points ?? [];
    const optimal = pts.filter((p) => p.is_pareto_optimal);
    const dominated = pts.filter((p) => !p.is_pareto_optimal);
    const slaNum = Number(slaLimitMs);
    return {
      tooltip: {
        trigger: "item",
        formatter: (p: { data: { name: string; value: [number, number]; arch: string; gpus: number } }) =>
          formatParetoTooltip(p.data),
      },
      legend: { bottom: 2, textStyle: { fontSize: 11 } },
      grid: { top: 36, left: 58, right: 32, bottom: 72 },
      xAxis: { type: "value", name: paretoX, nameLocation: "middle", nameGap: 24 },
      yAxis: { type: "value", name: `${paretoY} (ms)`, nameGap: 14 },
      series: [
        {
          name: "Pareto Frontier",
          type: "line",
          smooth: false,
          symbolSize: 10,
          itemStyle: { color: "#059669" },
          data: optimal.map((p) => ({
            name: p.run_id,
            arch: p.sys_arch,
            gpus: p.total_gpus,
            value: [p.x, p.y],
          })),
          markLine:
            !Number.isNaN(slaNum) && slaNum > 0
              ? {
                  silent: true,
                  symbol: "none",
                  data: [{ yAxis: slaNum, name: "SLA" }],
                  lineStyle: { color: "#dc2626", type: "dashed" },
                  label: {
                    position: "insideEndTop",
                    formatter: `SLA ${slaNum} ms`,
                    fontSize: 10.5,
                    color: "#dc2626",
                  },
                }
              : undefined,
        },
        {
          name: "Dominated Runs",
          type: "scatter",
          symbolSize: 8,
          itemStyle: { color: "#94a3b8" },
          data: dominated.map((p) => ({
            name: p.run_id,
            arch: p.sys_arch,
            gpus: p.total_gpus,
            value: [p.x, p.y],
          })),
        },
      ],
    };
  }, [pareto, paretoX, paretoY, slaLimitMs]);

  if (runs.length === 0) {
    return (
      <EmptyState
        title="No simulation outputs indexed yet"
        description="Point frontier-ui --outputs-dir at an existing outputs/ directory, or launch a 2-second Dummy Check in Preset & Config Studio."
        action={
          <div style={{ display: "inline-flex", gap: 8 }}>
            <button type="button" className="fr-btn" onClick={onRefresh}>
              <RefreshCw size={14} /> Rescan outputs/
            </button>
            <button type="button" className="fr-btn fr-btn-primary" onClick={onOpenStudio}>
              Open Preset &amp; Config Studio
            </button>
          </div>
        }
      />
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
      {/* Prometheus-Style Label & Query Bar */}
      <section className="fr-card" style={{ padding: "12px 16px", display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span className="fr-mono" style={{ fontSize: 12.5, fontWeight: 700, color: "var(--fr-accent)" }}>
              PromQL-Style Selector:
            </span>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12.5 }}>
              <span>sys_arch=</span>
              <select className="fr-select" value={archFilter} onChange={(e) => setArchFilter(e.target.value)}>
                <option value="ALL">*</option>
                <option value="co-location">co-location</option>
                <option value="pd-disaggregation">pd-disaggregation</option>
                <option value="pd-af-disaggregation">pd-af-disaggregation</option>
              </select>
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12.5 }}>
              <span>cluster_role=</span>
              <select
                aria-label="Filter cluster_role"
                className="fr-select"
                value={roleFilter}
                onChange={(e) => setRoleFilter(e.target.value)}
              >
                {allRoles.map((r) => (
                  <option key={r} value={r}>
                    {r === "ALL" ? "*" : r}
                  </option>
                ))}
              </select>
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12.5 }}>
              <span>replica_id=</span>
              <select
                aria-label="Filter replica_id"
                className="fr-select"
                value={replicaFilter}
                onChange={(e) => setReplicaFilter(e.target.value)}
              >
                <option value="ALL">*</option>
                {knownReplicas.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12.5 }}>
              <span>stage_id=</span>
              <select
                aria-label="Filter stage_id"
                className="fr-select"
                value={stageFilter}
                onChange={(e) => setStageFilter(e.target.value)}
              >
                <option value="ALL">*</option>
                {knownStages.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12.5 }}>
              <span>LTTB pts:</span>
              <select
                className="fr-select"
                value={maxPoints}
                onChange={(e) => setMaxPoints(Number(e.target.value))}
              >
                <option value={200}>200</option>
                <option value={500}>500</option>
                <option value={1500}>1500</option>
              </select>
            </label>
          </div>
          <div style={{ display: "inline-flex", gap: 8 }}>
            {primaryRun?.has_chrome_trace && (
              <a
                href={api.traceUrl(primaryRun.run_id)}
                download
                className="fr-btn"
                style={{ textDecoration: "none" }}
              >
                <ExternalLink size={14} />
                Download Trace / Perfetto
              </a>
            )}
            <button type="button" className="fr-btn" onClick={onRefresh}>
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
        </div>

        {/* Multi-run overlay chips */}
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, color: "var(--fr-text-muted)" }}>Runs ({visibleRuns.length}):</span>
          {visibleRuns.map((run) => {
            const active = activeRunIds.includes(run.run_id);
            return (
              <button
                key={run.run_id}
                type="button"
                onClick={() => toggleRun(run.run_id)}
                className={`st-label-chip ${active ? "st-label-chip-active" : ""}`}
                style={{ cursor: "pointer" }}
                title={`${run.relative_path} (${run.sys_arch}, ${run.total_gpus !== null ? `${run.total_gpus} GPUs` : "Unknown GPUs"})`}
              >
                <span>{run.run_id}</span>
                <span style={{ opacity: 0.7 }}>{run.sys_arch}</span>
                <span>{predictorLabel(run.compute_predictor)}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Primary Run KPI Strip */}
      {primaryRun && (
        <KpiStrip
          items={[
            {
              label: "TTFT p50 / p99",
              value: fmtMs(primaryRun.ttft_p50_ms),
              sublabel: `p99: ${fmtMs(primaryRun.ttft_p99_ms)} · ${primaryRun.run_id}`,
              tone: "info",
            },
            {
              label: "TPOT p50 / p99",
              value: fmtMs(primaryRun.tpot_p50_ms),
              sublabel: `p99: ${fmtMs(primaryRun.tpot_p99_ms)}`,
              tone: "neutral",
            },
            {
              label: "System Throughput",
              value:
                primaryRun.tokens_per_second !== null
                  ? `${primaryRun.tokens_per_second.toFixed(1)} tok/s`
                  : "—",
              sublabel:
                primaryRun.requests_per_second !== null
                  ? `${primaryRun.requests_per_second.toFixed(2)} req/s · ${primaryRun.total_gpus !== null ? `${primaryRun.total_gpus} GPU(s)` : "Unknown GPUs"}`
                  : primaryRun.total_gpus !== null
                    ? `${primaryRun.total_gpus} GPU(s)`
                    : "Unknown GPUs",
              tone: "success",
            },
            {
              label: "Architecture & Roles",
              value: primaryRun.sys_arch,
              sublabel: `${primaryRun.model} · ${primaryRun.cluster_roles.join(", ")}`,
              tone: "neutral",
            },
            ...(() => {
              const utilKpi = summarizeUtilizationKpi(primaryRun.utilization_summaries);
              return utilKpi
                ? [
                    {
                      label: "Utilization (Mean)",
                      value: utilKpi.value,
                      sublabel: utilKpi.sublabel || undefined,
                      tone: "neutral" as const,
                    },
                  ]
                : [];
            })(),
          ]}
        />
      )}

      {/* Synchronized Time-Series Panels */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(440px, 1fr))", gap: 16 }}>
        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700 }}>Time Series Panel A</h3>
            <select
              aria-label="Primary series metric"
              className="fr-select"
              value={primaryMetric}
              onChange={(e) => setPrimaryMetric(e.target.value)}
            >
              {allMetrics.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
          <EChartPanel
            option={seriesAOption}
            height={280}
            group="studio-ts"
            resolvedTheme={resolvedTheme}
          />
          {UTILIZATION_METRICS.has(primaryMetric) && seriesA && seriesA.series.length === 0 && (
            <div style={{ fontSize: 11.5, color: "var(--fr-text-muted)", marginTop: 4 }}>
              {primaryMetric === "memory_usage_percent" ? (
                <>
                  No memory utilization time series found in <code className="fr-mono">plots/&lt;role&gt;/*_memory_usage.json</code> — enable <code className="fr-mono">--metrics_config_store_plots</code>, <code className="fr-mono">--metrics_config_store_utilization_metrics</code>, <code className="fr-mono">--metrics_config_enable_memory_time_series</code>, and <code className="fr-mono">--log_level debug</code>.
                </>
              ) : (
                <>
                  No time-series points found for <code className="fr-mono">{primaryMetric}</code> — Frontier&apos;s <code className="fr-mono">SeriesAverageMeter</code> writes summary-only JSON stats (<code className="fr-mono">min</code>/<code className="fr-mono">max</code>/<code className="fr-mono">weighted_mean</code>) under <code className="fr-mono">plots/&lt;role&gt;/*.json</code> without a <code className="fr-mono">time_series</code> array by default.
                </>
              )}
            </div>
          )}
        </section>

        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700 }}>Time Series Panel B</h3>
            <select
              aria-label="Secondary series metric"
              className="fr-select"
              value={secondaryMetric}
              onChange={(e) => setSecondaryMetric(e.target.value)}
            >
              {allMetrics.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
          <EChartPanel
            option={seriesBOption}
            height={280}
            group="studio-ts"
            resolvedTheme={resolvedTheme}
          />
          {UTILIZATION_METRICS.has(secondaryMetric) && seriesB && seriesB.series.length === 0 && (
            <div style={{ fontSize: 11.5, color: "var(--fr-text-muted)", marginTop: 4 }}>
              {secondaryMetric === "memory_usage_percent" ? (
                <>
                  No memory utilization time series found in <code className="fr-mono">plots/&lt;role&gt;/*_memory_usage.json</code> — enable <code className="fr-mono">--metrics_config_store_plots</code>, <code className="fr-mono">--metrics_config_store_utilization_metrics</code>, <code className="fr-mono">--metrics_config_enable_memory_time_series</code>, and <code className="fr-mono">--log_level debug</code>.
                </>
              ) : (
                <>
                  No time-series points found for <code className="fr-mono">{secondaryMetric}</code> — Frontier&apos;s <code className="fr-mono">SeriesAverageMeter</code> writes summary-only JSON stats (<code className="fr-mono">min</code>/<code className="fr-mono">max</code>/<code className="fr-mono">weighted_mean</code>) under <code className="fr-mono">plots/&lt;role&gt;/*.json</code> without a <code className="fr-mono">time_series</code> array by default.
                </>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Latency Breakdown + CDF Overlay */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(440px, 1fr))", gap: 16 }}>
        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <h3 style={{ margin: "0 0 8px", fontSize: 13.5, fontWeight: 700 }}>
            {hasClientTtft
              ? "TTFT Breakdown (Arrival → Prefill Completion) & Client TTFT"
              : "TTFT Breakdown (Arrival → Prefill Completion)"}
          </h3>
          <EChartPanel option={breakdownOption} height={280} resolvedTheme={resolvedTheme} />
        </section>

        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700 }}>Multi-Run Latency CDF Overlay</h3>
            <select
              aria-label="CDF metric"
              className="fr-select"
              value={effectiveCdfMetric}
              onChange={(e) =>
                setCdfMetric(e.target.value as "ttft" | "client_ttft" | "tpot" | "request_e2e_time")
              }
            >
              <option value="ttft">TTFT (ms)</option>
              {hasClientTtft && <option value="client_ttft">Client TTFT (ms)</option>}
              <option value="tpot">TPOT (ms)</option>
              <option value="request_e2e_time">E2E Latency (ms)</option>
            </select>
          </div>
          <EChartPanel option={cdfOption} height={280} resolvedTheme={resolvedTheme} />
        </section>
      </div>

      {/* Multi-Run Pareto Explorer */}
      <section className="fr-card" style={{ padding: "14px 16px" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 10,
            marginBottom: 8,
          }}
        >
          <h3 style={{ margin: 0, fontSize: 14, fontWeight: 700 }}>
            SLA-Aware Multi-Run Pareto Frontier
          </h3>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center", fontSize: 12.5 }}>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              X:
              <select className="fr-select" value={paretoX} onChange={(e) => setParetoX(e.target.value)}>
                <option value="tokens_per_second_per_gpu">tok/s per GPU</option>
                <option value="tokens_per_second">total tok/s</option>
                <option value="cost_per_million_tokens">$/1M tokens</option>
              </select>
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              Y:
              <select className="fr-select" value={paretoY} onChange={(e) => setParetoY(e.target.value)}>
                <option value="ttft_p50">TTFT p50</option>
                <option value="ttft_p95">TTFT p95</option>
                <option value="tpot_p50">TPOT p50</option>
                <option value="tpot_p95">TPOT p95</option>
              </select>
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              $/GPU-hr:
              <input
                type="number"
                className="fr-input"
                style={{ width: 68 }}
                aria-label="$/GPU-hr"
                value={gpuHourCostInput}
                step={0.5}
                min={0.1}
                onChange={(e) => {
                  const raw = e.target.value;
                  setGpuHourCostInput(raw);
                  const parsed = Number(raw);
                  if (Number.isFinite(parsed) && parsed > 0) {
                    setGpuHourCost(parsed);
                  }
                }}
                onBlur={() => {
                  const parsed = Number(gpuHourCostInput);
                  if (!(Number.isFinite(parsed) && parsed > 0)) {
                    setGpuHourCostInput(String(gpuHourCost));
                  }
                }}
              />
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              SLA (ms):
              <input
                type="number"
                className="fr-input"
                style={{ width: 76 }}
                placeholder="optional"
                value={slaLimitMs}
                onChange={(e) => setSlaLimitMs(e.target.value)}
              />
            </label>
          </div>
        </div>
        <EChartPanel option={paretoOption} height={290} resolvedTheme={resolvedTheme} />
      </section>

      {/* Paginated Request Metrics Table */}
      {requestsData && (
        <section className="fr-card" style={{ padding: "14px 16px" }}>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 10,
              flexWrap: "wrap",
              gap: 8,
            }}
          >
            <div style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
              <h3 style={{ margin: 0, fontSize: 13.5, fontWeight: 700 }}>
                Request Metrics ({requestsData.total} total)
              </h3>
              <StatusBadge label={requestsData.run_id} tone="info" />
            </div>
            <div style={{ display: "inline-flex", gap: 8, alignItems: "center" }}>
              <select
                aria-label="Sort requests by"
                className="fr-select"
                value={reqSort}
                onChange={(e) => {
                  setReqSort(e.target.value);
                  setReqPage(1);
                }}
              >
                {["Request Id", "ttft", "client_ttft", "tpot", "request_e2e_time", "ttft_kv_transfer"]
                  .filter((c) => requestsData.columns.includes(c))
                  .map((c) => (
                    <option key={c} value={c}>
                      Sort: {c}
                    </option>
                  ))}
              </select>
              <button
                type="button"
                className="fr-btn"
                onClick={() => {
                  setReqOrder((o) => (o === "desc" ? "asc" : "desc"));
                  setReqPage(1);
                }}
              >
                {reqOrder.toUpperCase()}
              </button>
              <a
                href={api.requestsCsvUrl(requestsData.run_id)}
                download={`${requestsData.run_id}_request_metrics.csv`}
                className="fr-btn"
                style={{ textDecoration: "none" }}
              >
                <Download size={13} /> Export Full CSV
              </a>
            </div>
          </div>

          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
              <thead>
                <tr style={{ borderBottom: "1px solid var(--fr-border)", textAlign: "left" }}>
                  {[
                    "Request Id",
                    "ttft",
                    "client_ttft",
                    "request_first_scheduling_delay",
                    "ttft_prefill_only",
                    "ttft_kv_transfer",
                    "tpot",
                    "request_e2e_time",
                    "request_num_prefill_tokens",
                    "request_num_decode_tokens",
                  ]
                    .filter((c) => requestsData.columns.includes(c))
                    .map((col) => (
                      <th key={col} style={{ padding: "6px 10px", color: "var(--fr-text-secondary)" }}>
                        {col}
                      </th>
                    ))}
                </tr>
              </thead>
              <tbody>
                {requestsData.rows.map((row, idx) => (
                  <tr key={idx} style={{ borderBottom: "1px solid var(--fr-border)" }}>
                    {[
                      "Request Id",
                      "ttft",
                      "client_ttft",
                      "request_first_scheduling_delay",
                      "ttft_prefill_only",
                      "ttft_kv_transfer",
                      "tpot",
                      "request_e2e_time",
                      "request_num_prefill_tokens",
                      "request_num_decode_tokens",
                    ]
                      .filter((c) => requestsData.columns.includes(c))
                      .map((col) => {
                        const v = row[col];
                        const formatted =
                          typeof v === "number" && !Number.isInteger(v) ? v.toFixed(2) : String(v ?? "—");
                        return (
                          <td key={col} className="fr-mono" style={{ padding: "6px 10px" }}>
                            {formatted}
                          </td>
                        );
                      })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div
            style={{
              marginTop: 10,
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              fontSize: 12,
              color: "var(--fr-text-muted)",
            }}
          >
            <span>
              Page {requestsData.page} of {Math.max(1, Math.ceil(requestsData.total / requestsData.page_size))}
            </span>
            <div style={{ display: "inline-flex", gap: 6 }}>
              <button
                type="button"
                className="fr-btn"
                disabled={reqPage <= 1}
                onClick={() => setReqPage((p) => Math.max(1, p - 1))}
              >
                Previous
              </button>
              <button
                type="button"
                className="fr-btn"
                disabled={reqPage * requestsData.page_size >= requestsData.total}
                onClick={() => setReqPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};

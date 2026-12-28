export interface HealthResponse {
  status: string;
  outputs_dir: string;
  repo_root: string;
  indexed_runs: number;
  active_jobs: number;
}

export interface UtilizationSummaryEntry {
  cluster_role: string;
  replica_id: string;
  stage_id: string;
  lane: string;
  has_time_series: boolean;
  min: number | null;
  max: number | null;
  weighted_mean: number | null;
}

export interface RunSummary {
  compute_predictor?: string | null;
  run_id: string;
  relative_path: string;
  mtime: number;
  sys_arch: string;
  simulation_mode: string;
  model: string;
  device: string;
  cluster_roles: string[];
  total_gpus: number | null;
  total_requests: number;
  completed_requests: number;
  ttft_p50_ms: number | null;
  ttft_p95_ms: number | null;
  ttft_p99_ms: number | null;
  tpot_p50_ms: number | null;
  tpot_p95_ms: number | null;
  tpot_p99_ms: number | null;
  e2e_p50_ms: number | null;
  requests_per_second: number | null;
  tokens_per_second: number | null;
  tokens_per_second_per_gpu: number | null;
  memory_utilization_percent: Record<string, number>;
  utilization_summaries?: Record<string, UtilizationSummaryEntry[]>;
  has_request_metrics: boolean;
  has_chrome_trace: boolean;
  has_runtime_timeline?: boolean;
  available_series: string[];
}

export interface SeriesEntry {
  metric: string;
  labels: Record<string, string>;
  x_label: string;
  y_unit: string;
  raw_points: number;
  points: Array<[number, number]>;
}

export interface SeriesResponse {
  metric: string;
  max_points: number;
  series: SeriesEntry[];
}

export interface CdfResponse {
  run_id: string;
  cdfs: Record<string, Array<[number, number]>>;
  stats: Record<string, Record<string, number>>;
  breakdown: {
    ttft: Record<string, number>;
    client_ttft?: Record<string, number>;
    tpot: Record<string, number>;
  };
  available_columns: string[];
}

export interface RequestsPageResponse {
  run_id: string;
  total: number;
  page: number;
  page_size: number;
  columns: string[];
  rows: Array<Record<string, unknown>>;
}

export interface ParetoPoint {
  run_id: string;
  model: string;
  sys_arch: string;
  total_gpus: number | null;
  x: number;
  y: number;
  higher_x_better: boolean;
  is_pareto_optimal: boolean;
}

export interface ParetoResponse {
  x_metric: string;
  y_metric: string;
  gpu_hour_cost: number;
  points: ParetoPoint[];
}

export interface SchemaFieldMeta {
  name: string;
  label: string;
  cli_flag: string;
  type: "boolean" | "integer" | "number" | "string" | "array" | "object";
  item_type?: string;
  value_type?: string;
  default: unknown;
  choices: unknown[] | null;
  group: string;
  is_core: boolean;
}

export interface SchemaGroup {
  id: string;
  title: string;
  description: string;
  fields: string[];
}

export interface StudioSchemaResponse {
  total_fields: number;
  groups: SchemaGroup[];
  fields: Record<string, SchemaFieldMeta>;
}

export interface PresetEntry {
  id: string;
  title: string;
  category: string;
  mode: string;
  description: string;
  script_path: string;
  params: Record<string, unknown>;
}

export interface GuardIssue {
  code: string;
  field: string;
  message: string;
}

export interface ProfilingCheck {
  kind: string;
  path: string;
  exists: boolean;
  note: string;
}

export interface ValidationResponse {
  model_is_moe?: boolean | null;
  valid: boolean;
  errors: GuardIssue[];
  warnings: GuardIssue[];
  locks: Record<string, { value: unknown; reason: string }>;
  profiling_files: ProfilingCheck[];
  cli_args: string[];
  cli_command: string;
}

export interface JobRecord {
  compute_predictor?: string | null;
  job_id: string;
  mode: "run" | "dummy_check";
  run_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  duration_s: number | null;
  exit_code: number | null;
  cli_command: string;
  log_lines: number;
  has_runtime_timeline?: boolean;
}

export interface RuntimeRoleSample {
  cluster_role: string;
  waiting_requests: number;
  running_requests: number;
  prefix_cache_query_blocks: number;
  prefix_cache_hit_blocks: number;
  prefix_cache_hit_rate: number | null;
  completed_rps: number;
  output_tokens_per_s: number;
  total_tokens_per_s: number;
  ttft_p50_ms: number | null;
  ttft_p95_ms: number | null;
  tpot_p50_ms: number | null;
  tpot_p95_ms: number | null;
}

export interface RuntimeReplicaSample extends RuntimeRoleSample {
  replica_id: number;
}

export interface RuntimeTimelineSample {
  type?: string;
  index: number;
  sim_time_s: number;
  window_start_s: number;
  window_end_s: number;
  window_duration_s: number;
  wall_time_s?: number;
  final?: boolean;
  arrival_rate_rps: number;
  arrivals_count: number;
  waiting_requests: number;
  running_requests: number;
  prefix_cache_enabled: boolean;
  prefix_cache_query_blocks: number;
  prefix_cache_hit_blocks: number;
  prefix_cache_hit_rate: number | null;
  ttft_p50_ms: number | null;
  ttft_p95_ms: number | null;
  tpot_p50_ms: number | null;
  tpot_p95_ms: number | null;
  completed_rps: number;
  completed_count: number;
  output_tokens_per_s: number;
  total_tokens_per_s: number;
  by_role?: RuntimeRoleSample[];
  by_replica: RuntimeReplicaSample[];
}

export interface RuntimeTimelineMeta {
  schema_version?: number;
  sys_arch?: string;
  window_s?: number;
  prefix_cache_enabled?: boolean;
  roles?: string[];
  replicas?: Array<{ cluster_role: string; replica_id: number }>;
}

export interface RuntimeTimelineResponse {
  source: "job" | "run";
  job_id?: string;
  run_id: string;
  status: string;
  available: boolean;
  has_scheduler_state: boolean;
  meta: RuntimeTimelineMeta | null;
  samples: RuntimeTimelineSample[];
  next_index: number;
}

export interface RunDiffResponse {
  base_id: string;
  head_id: string;
  config_diffs: Array<{ key: string; base: unknown; head: unknown }>;
  metric_diffs: Array<{ metric: string; base: number | null; head: number | null }>;
}

const STUDIO_CSRF_HEADER = "X-Frontier-Studio";
const STUDIO_TOKEN_STORAGE_KEY = "frontier_studio_token";
const MUTATING_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);

export class StudioAuthError extends Error {
  readonly status = 401;

  constructor(message = "Unauthorized: valid bearer token required.") {
    super(message);
    this.name = "StudioAuthError";
  }
}

export function getAuthToken(): string | null {
  try {
    return typeof window !== "undefined"
      ? window.sessionStorage?.getItem(STUDIO_TOKEN_STORAGE_KEY)
      : null;
  } catch {
    return null;
  }
}

export function setAuthToken(token: string): void {
  try {
    if (typeof window !== "undefined") {
      window.sessionStorage?.setItem(STUDIO_TOKEN_STORAGE_KEY, token);
    }
  } catch {
    // Ignore storage errors in restricted contexts
  }
}

export function clearAuthToken(): void {
  try {
    if (typeof window !== "undefined") {
      window.sessionStorage?.removeItem(STUDIO_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors in restricted contexts
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const method = (init?.method ?? "GET").toUpperCase();
  const headers = new Headers(init?.headers ?? {});
  if (MUTATING_METHODS.has(method)) {
    headers.set(STUDIO_CSRF_HEADER, "1");
  }
  const token = getAuthToken();
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const res = await fetch(url, { ...init, credentials: "same-origin", headers });
  if (res.status === 401) {
    const text = await res.text();
    throw new StudioAuthError(text || "Unauthorized: valid bearer token required.");
  }
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

export const api = {
  createAuthSession: (token: string) =>
    fetchJson<{ authenticated: boolean }>("/api/auth/session", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
      },
    }),
  health: () => fetchJson<HealthResponse>("/api/health"),
  listRuns: (params?: { sys_arch?: string; model?: string; cluster_role?: string; search?: string }) => {
    const qs = new URLSearchParams();
    if (params?.sys_arch && params.sys_arch !== "ALL") qs.set("sys_arch", params.sys_arch);
    if (params?.model && params.model !== "ALL") qs.set("model", params.model);
    if (params?.cluster_role && params.cluster_role !== "ALL") qs.set("cluster_role", params.cluster_role);
    if (params?.search) qs.set("search", params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return fetchJson<{ runs: RunSummary[]; outputs_dir: string }>(`/api/runs${suffix}`);
  },
  refreshRuns: () =>
    fetchJson<{ runs: RunSummary[]; count: number }>("/api/runs/refresh", { method: "POST" }),
  getCdf: (runId: string, metrics = ["ttft", "client_ttft", "tpot", "request_e2e_time"]) =>
    fetchJson<CdfResponse>(`/api/runs/${encodeURIComponent(runId)}/cdf?metrics=${metrics.join(",")}`),
  getRequests: (runId: string, page = 1, pageSize = 25, sortBy = "Request Id", order = "asc") =>
    fetchJson<RequestsPageResponse>(
      `/api/runs/${encodeURIComponent(runId)}/requests?page=${page}&page_size=${pageSize}&sort_by=${encodeURIComponent(sortBy)}&order=${order}`,
    ),
  getSeries: (opts: {
    runIds: string[];
    metric: string;
    clusterRole?: string;
    replicaId?: string;
    stageId?: string;
    maxPoints?: number;
  }) => {
    const qs = new URLSearchParams();
    qs.set("run_ids", opts.runIds.join(","));
    qs.set("metric", opts.metric);
    if (opts.clusterRole && opts.clusterRole !== "ALL") qs.set("cluster_role", opts.clusterRole);
    if (opts.replicaId && opts.replicaId !== "ALL") qs.set("replica_id", opts.replicaId);
    if (opts.stageId && opts.stageId !== "ALL") qs.set("stage_id", opts.stageId);
    qs.set("max_points", String(opts.maxPoints ?? 500));
    return fetchJson<SeriesResponse>(`/api/series?${qs.toString()}`);
  },
  getPareto: (opts: {
    runIds?: string[];
    xMetric: string;
    yMetric: string;
    gpuHourCost: number;
  }) => {
    const qs = new URLSearchParams();
    if (opts.runIds && opts.runIds.length > 0) qs.set("run_ids", opts.runIds.join(","));
    qs.set("x_metric", opts.xMetric);
    qs.set("y_metric", opts.yMetric);
    qs.set("gpu_hour_cost", String(opts.gpuHourCost));
    return fetchJson<ParetoResponse>(`/api/pareto?${qs.toString()}`);
  },
  diffRuns: (base: string, head: string) =>
    fetchJson<RunDiffResponse>(
      `/api/runs/diff?base=${encodeURIComponent(base)}&head=${encodeURIComponent(head)}`,
    ),
  getSchema: () => fetchJson<StudioSchemaResponse>("/api/schema"),
  getPresets: () => fetchJson<{ presets: PresetEntry[] }>("/api/presets"),
  validateConfig: (params: Record<string, unknown>) =>
    fetchJson<ValidationResponse>("/api/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ params }),
    }),
  launchRun: (params: Record<string, unknown>, mode: "run" | "dummy_check") =>
    fetchJson<JobRecord>("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ params, mode }),
    }),
  listJobs: () => fetchJson<{ jobs: JobRecord[] }>("/api/jobs"),
  cancelJob: (jobId: string) =>
    fetchJson<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
  traceUrl: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/trace`,
  requestsCsvUrl: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/requests.csv`,
  logsUrl: (jobId: string, afterSeq?: number) => {
    const base = `/api/jobs/${encodeURIComponent(jobId)}/logs`;
    return afterSeq && afterSeq > 0 ? `${base}?after_seq=${Math.floor(afterSeq)}` : base;
  },
  getJobRuntime: (jobId: string, afterIndex = 0) =>
    fetchJson<RuntimeTimelineResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/runtime?after_index=${afterIndex}`,
    ),
  getRunRuntime: (runId: string, afterIndex = 0) =>
    fetchJson<RuntimeTimelineResponse>(
      `/api/runs/${encodeURIComponent(runId)}/runtime?after_index=${afterIndex}`,
    ),
  jobRuntimeStreamUrl: (jobId: string) =>
    `/api/jobs/${encodeURIComponent(jobId)}/runtime/stream`,
};

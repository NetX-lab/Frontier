import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import {
  LiveRuntimeView,
  getAvailableReplicas,
  projectSampleForFilter,
} from "../views/LiveRuntimeView";
import { ConfigStudioView } from "../views/ConfigStudioView";
import { ExplorerView } from "../views/ExplorerView";
import type {
  JobRecord,
  RunSummary,
  RuntimeTimelineMeta,
  RuntimeTimelineSample,
  StudioSchemaResponse,
} from "../api/client";

class MockEventSource {
  static instances: MockEventSource[] = [];
  url: string;
  listeners: Record<string, Array<(ev: MessageEvent) => void>> = {};
  onerror: ((ev: Event) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, cb: (ev: MessageEvent) => void) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(cb);
  }

  emit(type: string, payload: unknown) {
    const ev = { data: JSON.stringify(payload) } as MessageEvent;
    for (const cb of this.listeners[type] ?? []) cb(ev);
  }

  close() {
    this.closed = true;
  }
}

const SAMPLE_0: RuntimeTimelineSample = {
  index: 0,
  sim_time_s: 0.5,
  window_start_s: 0.0,
  window_end_s: 0.5,
  window_duration_s: 0.5,
  arrival_rate_rps: 4.0,
  arrivals_count: 2,
  waiting_requests: 0,
  running_requests: 2,
  prefix_cache_enabled: false,
  prefix_cache_query_blocks: 0,
  prefix_cache_hit_blocks: 0,
  prefix_cache_hit_rate: null,
  ttft_p50_ms: 12.5,
  ttft_p95_ms: 18.0,
  tpot_p50_ms: 3.2,
  tpot_p95_ms: 4.1,
  completed_rps: 2.0,
  completed_count: 1,
  output_tokens_per_s: 48.0,
  total_tokens_per_s: 176.0,
  by_replica: [
    {
      cluster_role: "PREFILL",
      replica_id: 0,
      waiting_requests: 0,
      running_requests: 1,
      prefix_cache_query_blocks: 0,
      prefix_cache_hit_blocks: 0,
      prefix_cache_hit_rate: null,
      completed_rps: 0,
      output_tokens_per_s: 0,
      total_tokens_per_s: 128.0,
      ttft_p50_ms: 12.5,
      ttft_p95_ms: 18.0,
      tpot_p50_ms: null,
      tpot_p95_ms: null,
    },
    {
      cluster_role: "DECODE",
      replica_id: 0,
      waiting_requests: 0,
      running_requests: 1,
      prefix_cache_query_blocks: 0,
      prefix_cache_hit_blocks: 0,
      prefix_cache_hit_rate: null,
      completed_rps: 2.0,
      output_tokens_per_s: 48.0,
      total_tokens_per_s: 48.0,
      ttft_p50_ms: null,
      ttft_p95_ms: null,
      tpot_p50_ms: 3.2,
      tpot_p95_ms: 4.1,
    },
  ],
};

const SAMPLE_1_BURST: RuntimeTimelineSample = {
  ...SAMPLE_0,
  index: 1,
  sim_time_s: 1.0,
  window_start_s: 0.5,
  window_end_s: 1.0,
  arrival_rate_rps: 24.0,
  arrivals_count: 12,
  waiting_requests: 14,
  running_requests: 4,
  ttft_p50_ms: 85.0,
  ttft_p95_ms: 140.0,
  by_replica: [
    {
      ...SAMPLE_0.by_replica[0],
      waiting_requests: 12,
      running_requests: 2,
      ttft_p50_ms: 85.0,
      ttft_p95_ms: 140.0,
    },
    {
      ...SAMPLE_0.by_replica[1],
      waiting_requests: 2,
      running_requests: 2,
    },
  ],
};

const SAMPLE_2_DRAIN: RuntimeTimelineSample = {
  ...SAMPLE_0,
  index: 2,
  sim_time_s: 2.0,
  window_start_s: 1.0,
  window_end_s: 2.0,
  arrival_rate_rps: 0.0,
  arrivals_count: 0,
  waiting_requests: 0,
  running_requests: 0,
  final: true,
};

const RUNNING_JOB: JobRecord = {
  compute_predictor: "roofline",
  job_id: "job_live_1",
  mode: "run",
  run_id: "changing_load_run",
  status: "running",
  created_at: 1700000000,
  started_at: 1700000001,
  finished_at: null,
  duration_s: 1.5,
  exit_code: null,
  cli_command: "python -m frontier.main",
  log_lines: 10,
  has_runtime_timeline: true,
};

const SAVED_RUN: RunSummary = {
  compute_predictor: "random_forrest",
  run_id: "changing_load_run",
  relative_path: "changing_load_run",
  mtime: 1700000010,
  sys_arch: "pd-disaggregation",
  simulation_mode: "online",
  model: "Qwen3-30B-A3B",
  device: "H200",
  cluster_roles: ["PREFILL", "DECODE"],
  total_gpus: 2,
  total_requests: 50,
  completed_requests: 50,
  ttft_p50_ms: 25,
  ttft_p95_ms: 90,
  ttft_p99_ms: 140,
  tpot_p50_ms: 3.5,
  tpot_p95_ms: 4.5,
  tpot_p99_ms: 5.0,
  e2e_p50_ms: 120,
  requests_per_second: 10,
  tokens_per_second: 300,
  tokens_per_second_per_gpu: 150,
  memory_utilization_percent: { PREFILL: 40, DECODE: 50 },
  has_request_metrics: true,
  has_chrome_trace: false,
  has_runtime_timeline: true,
  available_series: ["batch_tokens"],
};

describe("LiveRuntimeView", () => {
  const originalEventSource = globalThis.EventSource;

  beforeEach(() => {
    MockEventSource.instances = [];
    vi.stubGlobal("EventSource", MockEventSource);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/jobs/job_live_1/runtime")) {
          return new Response(
            JSON.stringify({
              source: "job",
              job_id: "job_live_1",
              run_id: "changing_load_run",
              status: "running",
              available: true,
              has_scheduler_state: true,
              meta: {
                sys_arch: "pd-disaggregation",
                window_s: 0.5,
                prefix_cache_enabled: false,
                roles: ["PREFILL", "DECODE"],
                replicas: [
                  { cluster_role: "PREFILL", replica_id: 0 },
                  { cluster_role: "DECODE", replica_id: 0 },
                ],
              },
              samples: [SAMPLE_0],
              next_index: 1,
            }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({ available: false, samples: [], next_index: 0 }), {
          status: 200,
        });
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    if (originalEventSource) globalThis.EventSource = originalEventSource;
  });

  it("streams incremental queue build-up and drain before job completion without manual refresh, renders all 4 groups, and marks disabled prefix cache N/A", async () => {
    render(
      <LiveRuntimeView
        jobs={[RUNNING_JOB]}
        runs={[SAVED_RUN]}
        selectedJobId="job_live_1"
        selectedRunId={null}
        onSelectJob={() => {}}
        onSelectRun={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    // Wait for initial sample & SSE subscription
    await waitFor(() => {
      expect(screen.getByText(/LIVE · running \(1 windows\)/i)).toBeInTheDocument();
    });

    // All 4 chart groups and separate TTFT / TPOT panels exist
    expect(screen.getByText("Compute · Roofline")).toBeInTheDocument();
    expect(screen.getByText(/Demand & Scheduler/i)).toBeInTheDocument();
    expect(screen.getByText(/Arrival Rate \(req\/s\) · Global Demand/i)).toBeInTheDocument();
    expect(screen.getByText(/Waiting & Running Requests/i)).toBeInTheDocument();
    expect(screen.getByText(/N\/A — Prefix caching is disabled/i)).toBeInTheDocument();
    expect(screen.getByText(/TTFT \(ms · p50 \/ p95\)/i)).toBeInTheDocument();
    expect(screen.getByText(/TPOT \(ms · p50 \/ p95\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Completed Requests\/s/i)).toBeInTheDocument();
    expect(screen.getByText(/Output & Total Tokens\/s/i)).toBeInTheDocument();

    // Stream burst sample BEFORE job finishes -> queue builds up without manual refresh
    const es = MockEventSource.instances[0];
    expect(es).toBeDefined();
    act(() => {
      es.emit("sample", SAMPLE_1_BURST);
    });
    expect(screen.getByText(/LIVE · running \(2 windows\)/i)).toBeInTheDocument();
    expect(screen.getByText("14 / 4")).toBeInTheDocument();

    // Stream drain + done event -> persists the exact same timeline after completion
    act(() => {
      es.emit("sample", SAMPLE_2_DRAIN);
      es.emit("done", { status: "completed", exit_code: 0, run_id: "changing_load_run" });
    });
    expect(screen.getByText(/PERSISTED · completed \(3 windows\)/i)).toBeInTheDocument();
    expect(screen.getByText("14 / 4")).toBeInTheDocument();

    // Role filter narrows scheduler metrics to PREFILL only (12 waiting / 2 running)
    const roleSelect = screen.getByLabelText("Runtime cluster role filter");
    fireEvent.change(roleSelect, { target: { value: "PREFILL" } });
    expect(screen.getByText("12 / 2")).toBeInTheDocument();
    expect(screen.getByText(/Global demand \(unfiltered\)/i)).toBeInTheDocument();
  });

  it("projects prefix cache hit rate accurately when enabled and N/A when no blocks are queried", () => {
    const withCache: RuntimeTimelineSample = {
      ...SAMPLE_0,
      prefix_cache_enabled: true,
      prefix_cache_query_blocks: 8,
      prefix_cache_hit_blocks: 6,
      prefix_cache_hit_rate: 0.75,
      by_replica: [
        {
          ...SAMPLE_0.by_replica[0],
          prefix_cache_query_blocks: 8,
          prefix_cache_hit_blocks: 6,
          prefix_cache_hit_rate: 0.75,
        },
        {
          ...SAMPLE_0.by_replica[1],
          prefix_cache_query_blocks: 0,
          prefix_cache_hit_blocks: 0,
          prefix_cache_hit_rate: null,
        },
      ],
    };

    const allProj = projectSampleForFilter(withCache, "ALL", "ALL");
    expect(allProj.prefixCacheHitRatePct).toBe(75);

    const prefillProj = projectSampleForFilter(withCache, "PREFILL", "0");
    expect(prefillProj.prefixCacheHitRatePct).toBe(75);

    const decodeProj = projectSampleForFilter(withCache, "DECODE", "0");
    expect(decodeProj.prefixCacheHitRatePct).toBeNull();
  });

  it("uses pooled role observations and weights prefix hits by queried blocks", () => {
    const fast = {
      ...SAMPLE_0.by_replica[0],
      ttft_p50_ms: 10, ttft_p95_ms: 10, tpot_p50_ms: 1, tpot_p95_ms: 1,
      prefix_cache_hit_blocks: 1, prefix_cache_query_blocks: 1, prefix_cache_hit_rate: 1,
    };
    const slow = {
      ...fast, replica_id: 1,
      ttft_p50_ms: 1000, ttft_p95_ms: 1000, tpot_p50_ms: 100, tpot_p95_ms: 100,
      prefix_cache_hit_blocks: 0, prefix_cache_query_blocks: 9, prefix_cache_hit_rate: 0,
    };
    const sample = {
      ...SAMPLE_0,
      prefix_cache_enabled: true,
      by_replica: [fast, slow],
      by_role: [{ ...fast, waiting_requests: 7, prefix_cache_query_blocks: 10, prefix_cache_hit_rate: 0.1 }],
    };
    expect(projectSampleForFilter(sample, "PREFILL", "ALL")).toMatchObject({
      prefixCacheHitRatePct: 10, waitingRequests: 7, arrivalRateRps: SAMPLE_0.arrival_rate_rps,
      ttftP50Ms: 10, ttftP95Ms: 10, tpotP50Ms: 1, tpotP95Ms: 1,
    });
    expect(projectSampleForFilter(sample, "PREFILL", "1")).toMatchObject({
      prefixCacheHitRatePct: 0, ttftP50Ms: 1000, tpotP95Ms: 100,
    });
    const legacy = { ...sample, by_role: undefined };
    expect(projectSampleForFilter(legacy, "PREFILL", "ALL")).toMatchObject({
      prefixCacheHitRatePct: 10, ttftP50Ms: null, ttftP95Ms: null, tpotP50Ms: null, tpotP95Ms: null,
    });
    const disabled = { ...sample, prefix_cache_enabled: false };
    expect(projectSampleForFilter(disabled, "PREFILL", "ALL").prefixCacheHitRatePct).toBeNull();
  });

  it("avoids phantom replica IDs when legacy metadata has per-cluster 0-based IDs", async () => {
    const legacyMeta: RuntimeTimelineMeta = {
      schema_version: 1,
      sys_arch: "pd-disaggregation",
      roles: ["PREFILL", "DECODE"],
      replicas: [
        { cluster_role: "PREFILL", replica_id: 0 },
        { cluster_role: "DECODE", replica_id: 0 },
      ],
    };
    const globalIdSample: RuntimeTimelineSample = {
      ...SAMPLE_0,
      by_replica: [
        { ...SAMPLE_0.by_replica[0], cluster_role: "PREFILL", replica_id: 0 },
        { ...SAMPLE_0.by_replica[1], cluster_role: "DECODE", replica_id: 1, waiting_requests: 3, running_requests: 2 },
      ],
    };

    // Before samples arrive, colliding legacy metadata must not emit phantom replica IDs
    expect(getAvailableReplicas(legacyMeta, [], "DECODE")).toEqual(["ALL"]);

    // Once samples arrive, only observed global replica IDs are offered per role
    expect(getAvailableReplicas(legacyMeta, [globalIdSample], "ALL")).toEqual(["ALL", "0", "1"]);
    expect(getAvailableReplicas(legacyMeta, [globalIdSample], "PREFILL")).toEqual(["ALL", "0"]);
    expect(getAvailableReplicas(legacyMeta, [globalIdSample], "DECODE")).toEqual(["ALL", "1"]);

    // Valid globally unique metadata still works before samples arrive
    const validMeta: RuntimeTimelineMeta = {
      ...legacyMeta,
      replicas: [
        { cluster_role: "PREFILL", replica_id: 0 },
        { cluster_role: "DECODE", replica_id: 1 },
      ],
    };
    expect(getAvailableReplicas(validMeta, [], "DECODE")).toEqual(["ALL", "1"]);

    // Verify rendered LiveRuntimeView dropdown does not show phantom replica 0 under DECODE
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/runs/legacy_pdd/runtime")) {
          return new Response(
            JSON.stringify({
              source: "run",
              run_id: "legacy_pdd",
              status: "completed",
              available: true,
              has_scheduler_state: true,
              meta: legacyMeta,
              samples: [globalIdSample],
              next_index: 1,
            }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({ available: false, samples: [], next_index: 0 }), { status: 200 });
      }),
    );

    render(
      <LiveRuntimeView
        jobs={[]}
        runs={[{ ...SAVED_RUN, run_id: "legacy_pdd" }]}
        selectedJobId={null}
        selectedRunId="legacy_pdd"
        onSelectJob={() => {}}
        onSelectRun={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Compute · Learned · Random Forest")).toBeInTheDocument();
      expect(screen.getByText(/PERSISTED · completed \(1 windows\)/i)).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText("Runtime cluster role filter"), {
      target: { value: "DECODE" },
    });
    const replicaSelect = screen.getByLabelText("Runtime replica filter") as HTMLSelectElement;
    const optionValues = Array.from(replicaSelect.options).map((o) => o.value);
    expect(optionValues).toEqual(["ALL", "1"]);
  });
});

describe("ConfigStudioView & ExplorerView PR85 review fixes", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("disables Dummy Check with explanation when request_generator_config_type is trace_replay", async () => {
    const schema: StudioSchemaResponse = {
      total_fields: 1,
      groups: [
        {
          id: "workload",
          title: "Workload",
          description: "Request generator",
          fields: ["request_generator_config_type"],
        },
      ],
      fields: {
        request_generator_config_type: {
          name: "request_generator_config_type",
          label: "Request Generator",
          cli_flag: "--request_generator_config_type",
          type: "string",
          default: "synthetic",
          choices: ["synthetic", "trace_replay"],
          group: "workload",
          is_core: true,
        },
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            valid: true,
            errors: [],
            warnings: [],
            locks: {},
            profiling_files: [],
            cli_args: [],
            cli_command: "python -m frontier.main",
          }),
          { status: 200 },
        ),
      ),
    );

    render(<ConfigStudioView schema={schema} presets={[]} onJobLaunched={() => {}} />);

    const dummyBtn = screen.getByRole("button", { name: /Dummy Check/i });
    const runBtn = screen.getByRole("button", { name: /Run Sim/i });
    await waitFor(() => {
      expect(dummyBtn).toBeEnabled();
      expect(runBtn).toBeEnabled();
    });

    fireEvent.change(screen.getByDisplayValue("synthetic"), {
      target: { value: "trace_replay" },
    });

    expect(dummyBtn).toBeDisabled();
    await waitFor(() => {
      expect(runBtn).toBeEnabled();
    });
    expect(screen.getByText(/Dummy Check is disabled for trace_replay/i)).toBeInTheDocument();

    fireEvent.change(screen.getByDisplayValue("trace_replay"), {
      target: { value: "synthetic" },
    });
    await waitFor(() => {
      expect(dummyBtn).toBeEnabled();
    });
    expect(screen.queryByText(/Dummy Check is disabled for trace_replay/i)).not.toBeInTheDocument();
  });

  it("hides unavailable client_ttft CDF option for runs without that field and resets when switching runs", async () => {
    const colocRun: RunSummary = {
      ...SAVED_RUN,
      run_id: "coloc_no_client_ttft",
      sys_arch: "co-location",
      cluster_roles: ["MONOLITHIC"],
    };
    const pddRun: RunSummary = {
      ...SAVED_RUN,
      run_id: "pdd_with_client_ttft",
      sys_arch: "pd-disaggregation",
      cluster_roles: ["PREFILL", "DECODE"],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/cdf")) {
          if (url.includes("pdd_with_client_ttft")) {
            return new Response(
              JSON.stringify({
                run_id: "pdd_with_client_ttft",
                cdfs: {
                  ttft: [[10, 0], [20, 100]],
                  client_ttft: [[15, 0], [30, 100]],
                  tpot: [[2, 0], [4, 100]],
                },
                stats: {},
                breakdown: {
                  ttft: { request_first_scheduling_delay: 5, ttft_prefill_only: 15 },
                  client_ttft: { ttft: 20, ttft_kv_transfer: 5, client_ttft_decode_handoff: 5 },
                  tpot: {},
                },
                available_columns: ["ttft", "client_ttft", "tpot"],
              }),
              { status: 200 },
            );
          }
          return new Response(
            JSON.stringify({
              run_id: "coloc_no_client_ttft",
              cdfs: { ttft: [[10, 0], [20, 100]], tpot: [[2, 0], [4, 100]] },
              stats: {},
              breakdown: {
                ttft: { request_first_scheduling_delay: 5, ttft_prefill_only: 15 },
                client_ttft: {},
                tpot: {},
              },
              available_columns: ["ttft", "tpot"],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/series")) {
          return new Response(JSON.stringify({ metric: "batch_tokens", max_points: 500, series: [] }), { status: 200 });
        }
        if (url.includes("/api/pareto")) {
          return new Response(
            JSON.stringify({ x_metric: "tokens_per_second_per_gpu", y_metric: "ttft_p50", gpu_hour_cost: 4, points: [] }),
            { status: 200 },
          );
        }
        if (url.includes("/requests")) {
          return new Response(
            JSON.stringify({
              run_id: "coloc_no_client_ttft",
              total: 1,
              page: 1,
              page_size: 25,
              columns: ["Request Id", "ttft", "tpot"],
              rows: [{ "Request Id": 0, ttft: 15, tpot: 3 }],
            }),
            { status: 200 },
          );
        }
        return new Response("{}", { status: 200 });
      }),
    );

    const { rerender } = render(
      <ExplorerView
        runs={[colocRun, pddRun]}
        selectedRunIds={["coloc_no_client_ttft"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Request Metrics (1 total)")).toBeInTheDocument();
    });
    const cdfSelect = screen.getByLabelText("CDF metric") as HTMLSelectElement;
    expect(Array.from(cdfSelect.options).map((o) => o.value)).not.toContain("client_ttft");
    expect(screen.queryByText(/& Client TTFT/i)).not.toBeInTheDocument();

    rerender(
      <ExplorerView
        runs={[colocRun, pddRun]}
        selectedRunIds={["pdd_with_client_ttft"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(Array.from(cdfSelect.options).map((o) => o.value)).toContain("client_ttft");
    });
    fireEvent.change(cdfSelect, { target: { value: "client_ttft" } });
    expect(cdfSelect).toHaveValue("client_ttft");

    rerender(
      <ExplorerView
        runs={[colocRun, pddRun]}
        selectedRunIds={["coloc_no_client_ttft"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(Array.from(cdfSelect.options).map((o) => o.value)).not.toContain("client_ttft");
      expect(cdfSelect).toHaveValue("ttft");
    });
  });

  it("keeps terminal SSE done status monotonic even when an earlier getJobRuntime poll resolves later with running", async () => {
    MockEventSource.instances = [];
    vi.stubGlobal("EventSource", MockEventSource);

    let resolveInitialPoll: ((res: Response) => void) | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn(
        () =>
          new Promise<Response>((resolve) => {
            resolveInitialPoll = resolve;
          }),
      ),
    );

    const job: JobRecord = {
      job_id: "race_job",
      mode: "run",
      run_id: "race_run",
      status: "running",
      created_at: 1,
      started_at: 1,
      finished_at: null,
      duration_s: 0.5,
      exit_code: null,
      cli_command: "python -m frontier.main",
      log_lines: 1,
      has_runtime_timeline: true,
    };

    render(
      <LiveRuntimeView
        jobs={[job]}
        runs={[]}
        selectedJobId="race_job"
        selectedRunId={null}
        onSelectJob={() => {}}
        onSelectRun={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    expect(MockEventSource.instances).toHaveLength(1);
    const es = MockEventSource.instances[0];
    act(() => {
      es.emit("meta", { sys_arch: "co-location", roles: ["MONOLITHIC"], replicas: [] });
      es.emit("done", { status: "completed", exit_code: 0, run_id: "race_run" });
    });

    await waitFor(() => {
      expect(screen.getByText(/PERSISTED · completed/i)).toBeInTheDocument();
    });

    // Now resolve the stale earlier poll that still says status: "running"
    act(() => {
      resolveInitialPoll?.(
        new Response(
          JSON.stringify({
            source: "job",
            job_id: "race_job",
            run_id: "race_run",
            status: "running",
            available: true,
            has_scheduler_state: true,
            meta: null,
            samples: [],
            next_index: 0,
          }),
          { status: 200 },
        ),
      );
    });

    // Terminal status must NOT regress back to running!
    await waitFor(() => {
      expect(screen.getByText(/PERSISTED · completed/i)).toBeInTheDocument();
      expect(screen.queryByText(/LIVE · running/i)).not.toBeInTheDocument();
    });
    vi.unstubAllGlobals();
  });

  it("resets streamStatus when switching from a completed saved run to a running live job (G2-P1-13)", async () => {
    MockEventSource.instances = [];
    vi.stubGlobal("EventSource", MockEventSource);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/runs/saved_done/runtime")) {
          return new Response(
            JSON.stringify({
              source: "run",
              run_id: "saved_done",
              status: "completed",
              available: true,
              has_scheduler_state: true,
              meta: { sys_arch: "co-location", roles: ["MONOLITHIC"], replicas: [] },
              samples: [SAMPLE_0],
              next_index: 1,
            }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({
            source: "job",
            job_id: "live_running_job",
            run_id: "live_running_run",
            status: "running",
            available: true,
            has_scheduler_state: true,
            meta: { sys_arch: "co-location", roles: ["MONOLITHIC"], replicas: [] },
            samples: [SAMPLE_0],
            next_index: 1,
          }),
          { status: 200 },
        );
      }),
    );

    const liveJob: JobRecord = {
      job_id: "live_running_job",
      mode: "run",
      run_id: "live_running_run",
      status: "running",
      created_at: 10,
      started_at: 10,
      finished_at: null,
      duration_s: 1,
      exit_code: null,
      cli_command: "python -m frontier.main",
      log_lines: 1,
      has_runtime_timeline: true,
    };

    const { rerender } = render(
      <LiveRuntimeView
        jobs={[liveJob]}
        runs={[{ ...SAVED_RUN, run_id: "saved_done" }]}
        selectedJobId={null}
        selectedRunId="saved_done"
        onSelectJob={() => {}}
        onSelectRun={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(screen.getByText(/PERSISTED · completed/i)).toBeInTheDocument();
    });

    // Switch from the completed run to the running job
    rerender(
      <LiveRuntimeView
        jobs={[liveJob]}
        runs={[{ ...SAVED_RUN, run_id: "saved_done" }]}
        selectedJobId="live_running_job"
        selectedRunId={null}
        onSelectJob={() => {}}
        onSelectRun={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(screen.getByText(/LIVE · running/i)).toBeInTheDocument();
      expect(screen.queryByText(/PERSISTED · completed/i)).not.toBeInTheDocument();
    });
    vi.unstubAllGlobals();
  });

  it("recovers final samples via HTTP poll when SSE drops between status:completed and done (R2-P1-13)", async () => {
    MockEventSource.instances = [];
    vi.stubGlobal("EventSource", MockEventSource);
    let pollCount = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/jobs/drop_job/runtime")) {
          pollCount += 1;
          if (pollCount === 1) {
            // Initial poll while job is running returns only sample 0
            return new Response(
              JSON.stringify({
                source: "job",
                job_id: "drop_job",
                run_id: "drop_run",
                status: "running",
                available: true,
                has_scheduler_state: true,
                meta: { sys_arch: "co-location", roles: ["MONOLITHIC"], replicas: [] },
                samples: [SAMPLE_0],
                next_index: 1,
              }),
              { status: 200 },
            );
          }
          // Recovery poll after SSE drop returns final flushed samples 1 & 2
          return new Response(
            JSON.stringify({
              source: "job",
              job_id: "drop_job",
              run_id: "drop_run",
              status: "completed",
              available: true,
              has_scheduler_state: true,
              meta: { sys_arch: "co-location", roles: ["MONOLITHIC"], replicas: [] },
              samples: [SAMPLE_1_BURST, SAMPLE_2_DRAIN],
              next_index: 3,
            }),
            { status: 200 },
          );
        }
        return new Response("{}", { status: 200 });
      }),
    );

    const dropJob: JobRecord = {
      job_id: "drop_job",
      mode: "run",
      run_id: "drop_run",
      status: "running",
      created_at: 1,
      started_at: 1,
      finished_at: null,
      duration_s: 1,
      exit_code: null,
      cli_command: "python -m frontier.main",
      log_lines: 1,
      has_runtime_timeline: true,
    };

    render(
      <LiveRuntimeView
        jobs={[dropJob]}
        runs={[]}
        selectedJobId="drop_job"
        selectedRunId={null}
        onSelectJob={() => {}}
        onSelectRun={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(screen.getByText(/LIVE · running \(1 windows\)/i)).toBeInTheDocument();
    });

    // Server sends status=completed BEFORE final samples + done, then SSE connection drops!
    const es = MockEventSource.instances[0];
    act(() => {
      es.emit("status", { status: "completed", run_id: "drop_run" });
      es.onerror?.(new Event("error"));
    });

    // Fallback HTTP poll must recover samples 1 & 2 -> 3 windows total!
    await waitFor(() => {
      expect(screen.getByText(/PERSISTED · completed \(3 windows\)/i)).toBeInTheDocument();
    });
    expect(pollCount).toBeGreaterThanOrEqual(2);
    vi.unstubAllGlobals();
  });
});

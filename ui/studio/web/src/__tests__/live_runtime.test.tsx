import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import { LiveRuntimeView, projectSampleForFilter } from "../views/LiveRuntimeView";
import type { JobRecord, RunSummary, RuntimeTimelineSample } from "../api/client";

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
    expect(screen.getByText(/Demand & Scheduler/i)).toBeInTheDocument();
    expect(screen.getByText(/Arrival Rate \(req\/s\)/i)).toBeInTheDocument();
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
});

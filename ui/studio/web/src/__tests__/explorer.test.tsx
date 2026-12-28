import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { ExplorerView, escapeHtml, formatParetoTooltip } from "../views/ExplorerView";
import type { RunSummary } from "../api/client";

const MOCK_RUNS: RunSummary[] = [
  {
    run_id: "moe_coloc_run",
    relative_path: "examples/co-location/moe_coloc_run",
    mtime: 1700000000,
    sys_arch: "co-location",
    simulation_mode: "online",
    model: "Phi-tiny-MoE-instruct",
    device: "A100",
    cluster_roles: ["MONOLITHIC"],
    total_gpus: 4,
    total_requests: 8,
    completed_requests: 8,
    ttft_p50_ms: 120.5,
    ttft_p95_ms: 180.0,
    ttft_p99_ms: 210.0,
    tpot_p50_ms: 18.2,
    tpot_p95_ms: 21.0,
    tpot_p99_ms: 24.5,
    e2e_p50_ms: 1200.0,
    requests_per_second: 1.5,
    tokens_per_second: 480.0,
    tokens_per_second_per_gpu: 120.0,
    memory_utilization_percent: { MONOLITHIC: 35.4 },
    has_request_metrics: true,
    has_chrome_trace: true,
    available_series: ["batch_tokens", "stage_execution_time_ms", "request_ttft_ms"],
  },
];

describe("Track B ExplorerView", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/series")) {
          return new Response(
            JSON.stringify({
              metric: "batch_tokens",
              max_points: 500,
              series: [
                {
                  metric: "batch_tokens",
                  labels: {
                    run_id: "moe_coloc_run",
                    cluster_role: "MONOLITHIC",
                    replica_id: "0",
                    stage_id: "0",
                  },
                  x_label: "sim_time_s",
                  y_unit: "tokens",
                  raw_points: 2,
                  points: [
                    [0, 32],
                    [1, 64],
                  ],
                },
              ],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/cdf")) {
          return new Response(
            JSON.stringify({
              run_id: "moe_coloc_run",
              cdfs: { ttft: [[100, 0], [120, 50], [210, 100]], tpot: [[15, 0], [18, 50], [24, 100]] },
              stats: {},
              breakdown: {
                ttft: { request_first_scheduling_delay: 20, ttft_prefill_only: 100 },
                client_ttft: { ttft: 120, ttft_kv_transfer: 15, client_ttft_decode_handoff: 10 },
                tpot: { tpot_computation: 15, tpot_transfer: 3 },
              },
              available_columns: ["ttft", "client_ttft", "tpot"],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/requests")) {
          return new Response(
            JSON.stringify({
              run_id: "moe_coloc_run",
              total: 1,
              page: 1,
              page_size: 25,
              columns: ["Request Id", "ttft", "tpot", "request_e2e_time"],
              rows: [{ "Request Id": 0, ttft: 120.5, tpot: 18.2, request_e2e_time: 1200 }],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/pareto")) {
          return new Response(
            JSON.stringify({
              x_metric: "tokens_per_second_per_gpu",
              y_metric: "ttft_p50",
              gpu_hour_cost: 4.0,
              points: [
                {
                  run_id: "moe_coloc_run",
                  model: "Phi-tiny-MoE-instruct",
                  sys_arch: "co-location",
                  total_gpus: 4,
                  x: 120,
                  y: 120.5,
                  higher_x_better: true,
                  is_pareto_optimal: true,
                },
              ],
            }),
            { status: 200 },
          );
        }
        return new Response("{}", { status: 200 });
      }),
    );
  });

  it("renders empty state when zero runs exist", () => {
    render(
      <ExplorerView
        runs={[]}
        selectedRunIds={[]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );
    expect(screen.getByText(/No simulation outputs indexed/i)).toBeInTheDocument();
  });

  it("renders Prometheus selector, KPIs, telemetry charts, and Perfetto handoff for runs", async () => {
    render(
      <ExplorerView
        runs={MOCK_RUNS}
        selectedRunIds={["moe_coloc_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    expect(screen.getByText("120.5 ms")).toBeInTheDocument();
    expect(screen.getByText("480.0 tok/s")).toBeInTheDocument();
    expect(screen.getByText(/Download Trace \/ Perfetto/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Filter replica_id")).toBeInTheDocument();
    expect(screen.getByLabelText("Filter stage_id")).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("Request Metrics (1 total)")).toBeInTheDocument();
    });
    const exportLink = screen.getByRole("link", { name: /Export Full CSV/i });
    expect(exportLink).toHaveAttribute("href", "/api/runs/moe_coloc_run/requests.csv");
  });

  it("resets request pagination to page 1 when switching primary run", async () => {
    const twoRuns: RunSummary[] = [
      { ...MOCK_RUNS[0], run_id: "big_run", total_requests: 30, completed_requests: 30 },
      { ...MOCK_RUNS[0], run_id: "small_run", total_requests: 2, completed_requests: 2 },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/requests")) {
          const parsed = new URL(url, "http://localhost");
          const page = Number(parsed.searchParams.get("page") || "1");
          const isSmall = url.includes("small_run");
          const total = isSmall ? 2 : 30;
          const rows =
            isSmall && page > 1
              ? []
              : [{ "Request Id": page, ttft: 100, tpot: 10, request_e2e_time: 500 }];
          return new Response(
            JSON.stringify({
              run_id: isSmall ? "small_run" : "big_run",
              total,
              page,
              page_size: 25,
              columns: ["Request Id", "ttft", "tpot", "request_e2e_time"],
              rows,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/series")) {
          return new Response(JSON.stringify({ metric: "batch_tokens", max_points: 500, series: [] }), { status: 200 });
        }
        if (url.includes("/cdf")) {
          return new Response(
            JSON.stringify({ run_id: "big_run", cdfs: {}, stats: {}, breakdown: { ttft: {}, tpot: {} }, available_columns: [] }),
            { status: 200 },
          );
        }
        if (url.includes("/api/pareto")) {
          return new Response(JSON.stringify({ x_metric: "tokens_per_second_per_gpu", y_metric: "ttft_p50", gpu_hour_cost: 4, points: [] }), { status: 200 });
        }
        return new Response("{}", { status: 200 });
      }),
    );

    const { rerender } = render(
      <ExplorerView
        runs={twoRuns}
        selectedRunIds={["big_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => expect(screen.getByText("Page 1 of 2")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => expect(screen.getByText("Page 2 of 2")).toBeInTheDocument());

    rerender(
      <ExplorerView
        runs={twoRuns}
        selectedRunIds={["small_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => expect(screen.getByText("Page 1 of 1")).toBeInTheDocument());
  });

  it("resets request pagination to page 1 when toggling sort order", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/requests")) {
          const parsed = new URL(url, "http://localhost");
          const page = Number(parsed.searchParams.get("page") || "1");
          const order = parsed.searchParams.get("order") || "desc";
          return new Response(
            JSON.stringify({
              run_id: "moe_coloc_run",
              total: 40,
              page,
              page_size: 25,
              sort_order: order,
              columns: ["Request Id", "ttft", "tpot", "request_e2e_time"],
              rows: [{ "Request Id": page, ttft: 120.5, tpot: 18.2, request_e2e_time: 1200 }],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/series")) {
          return new Response(JSON.stringify({ metric: "batch_tokens", max_points: 500, series: [] }), { status: 200 });
        }
        if (url.includes("/cdf")) {
          return new Response(
            JSON.stringify({ run_id: "moe_coloc_run", cdfs: {}, stats: {}, breakdown: { ttft: {}, tpot: {} }, available_columns: [] }),
            { status: 200 },
          );
        }
        if (url.includes("/api/pareto")) {
          return new Response(JSON.stringify({ x_metric: "tokens_per_second_per_gpu", y_metric: "ttft_p50", gpu_hour_cost: 4, points: [] }), { status: 200 });
        }
        return new Response("{}", { status: 200 });
      }),
    );

    render(
      <ExplorerView
        runs={MOCK_RUNS}
        selectedRunIds={["moe_coloc_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => expect(screen.getByText("Page 1 of 2")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => expect(screen.getByText("Page 2 of 2")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: "DESC" }));
    await waitFor(() => expect(screen.getByText("Page 1 of 2")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "ASC" })).toBeInTheDocument();

    const requestUrls = vi.mocked(fetch).mock.calls
      .map((call) => String(call[0]))
      .filter((url) => url.includes("/requests"));
    const last = requestUrls[requestUrls.length - 1];
    expect(last).toContain("page=1");
    expect(last).toContain("order=asc");
  });

  it("lets $/GPU-hr be cleared and retyped without snapping to a fallback", async () => {
    const paretoCosts: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/pareto")) {
          const parsed = new URL(url, "http://localhost");
          paretoCosts.push(parsed.searchParams.get("gpu_hour_cost") ?? "");
          return new Response(
            JSON.stringify({
              x_metric: "tokens_per_second_per_gpu",
              y_metric: "ttft_p50",
              gpu_hour_cost: Number(parsed.searchParams.get("gpu_hour_cost")),
              points: [],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/series")) {
          return new Response(JSON.stringify({ metric: "batch_tokens", max_points: 500, series: [] }), { status: 200 });
        }
        if (url.includes("/cdf")) {
          return new Response(
            JSON.stringify({ run_id: "moe_coloc_run", cdfs: {}, stats: {}, breakdown: { ttft: {}, tpot: {} }, available_columns: [] }),
            { status: 200 },
          );
        }
        if (url.includes("/requests")) {
          return new Response(
            JSON.stringify({
              run_id: "moe_coloc_run",
              total: 1,
              page: 1,
              page_size: 25,
              columns: ["Request Id", "ttft", "tpot", "request_e2e_time"],
              rows: [{ "Request Id": 0, ttft: 120.5, tpot: 18.2, request_e2e_time: 1200 }],
            }),
            { status: 200 },
          );
        }
        return new Response("{}", { status: 200 });
      }),
    );

    render(
      <ExplorerView
        runs={MOCK_RUNS}
        selectedRunIds={["moe_coloc_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    const costInput = screen.getByRole("spinbutton", { name: "$/GPU-hr" }) as HTMLInputElement;
    expect(costInput.value).toBe("4");

    fireEvent.change(costInput, { target: { value: "" } });
    expect(costInput.value).toBe("");
    expect(paretoCosts.every((cost) => cost !== "NaN" && cost !== "" && Number(cost) > 0)).toBe(true);

    fireEvent.change(costInput, { target: { value: "6.5" } });
    await waitFor(() => expect(paretoCosts.at(-1)).toBe("6.5"));

    fireEvent.change(costInput, { target: { value: "" } });
    expect(costInput.value).toBe("");
    fireEvent.blur(costInput);
    expect(costInput.value).toBe("6.5");

    fireEvent.change(costInput, { target: { value: "-1" } });
    fireEvent.blur(costInput);
    expect(costInput.value).toBe("6.5");
    expect(paretoCosts.every((cost) => Number.isFinite(Number(cost)) && Number(cost) > 0)).toBe(true);
  });

  it("escapes HTML in Pareto tooltip names and architectures", () => {
    expect(escapeHtml(`a&b<c>d"e'f`)).toBe("a&amp;b&lt;c&gt;d&quot;e&#39;f");
    expect(
      formatParetoTooltip({
        name: `<run&"' >`,
        arch: `pd<af>`,
        gpus: 4,
        value: [12, 3.5],
      }),
    ).toBe(
      `<strong>&lt;run&amp;&quot;&#39; &gt;</strong><br/>pd&lt;af&gt; (4 GPUs)<br/>X: 12<br/>Y: 3.5 ms`,
    );
  });

  it("resets replica and stage filters when the active run set changes", async () => {
    const runs: RunSummary[] = [
      { ...MOCK_RUNS[0], run_id: "run_a" },
      { ...MOCK_RUNS[0], run_id: "run_b" },
    ];
    const { rerender } = render(
      <ExplorerView
        runs={runs}
        selectedRunIds={["run_a"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      const replica = screen.getByLabelText("Filter replica_id") as HTMLSelectElement;
      expect(Array.from(replica.options).some((opt) => opt.value === "0")).toBe(true);
    });
    fireEvent.change(screen.getByLabelText("Filter replica_id"), { target: { value: "0" } });
    fireEvent.change(screen.getByLabelText("Filter stage_id"), { target: { value: "0" } });
    expect(screen.getByLabelText("Filter replica_id")).toHaveValue("0");
    expect(screen.getByLabelText("Filter stage_id")).toHaveValue("0");

    rerender(
      <ExplorerView
        runs={runs}
        selectedRunIds={["run_b"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(screen.getByLabelText("Filter replica_id")).toHaveValue("ALL");
      expect(screen.getByLabelText("Filter stage_id")).toHaveValue("ALL");
    });
  });

  it("does not refetch series/CDF/pareto on poll with identical run mtimes, but refetches when mtime changes", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    const countMatching = (needle: string) =>
      fetchMock.mock.calls.filter(([input]) => String(input).includes(needle)).length;

    const { rerender } = render(
      <ExplorerView
        runs={[{ ...MOCK_RUNS[0] }]}
        selectedRunIds={["moe_coloc_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(countMatching("/api/series")).toBe(2);
      expect(countMatching("/cdf")).toBe(1);
      expect(countMatching("/api/pareto")).toBe(1);
      expect(countMatching("/requests?")).toBe(1);
    });

    // Simulate 1.5s job poll passing a new runs array reference with unchanged mtime
    rerender(
      <ExplorerView
        runs={[{ ...MOCK_RUNS[0] }]}
        selectedRunIds={["moe_coloc_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await new Promise((r) => setTimeout(r, 30));
    expect(countMatching("/api/series")).toBe(2);
    expect(countMatching("/cdf")).toBe(1);
    expect(countMatching("/api/pareto")).toBe(1);
    expect(countMatching("/requests?")).toBe(1);

    // Overwriting the same run on disk bumps mtime and triggers fresh fetches
    rerender(
      <ExplorerView
        runs={[{ ...MOCK_RUNS[0], mtime: MOCK_RUNS[0].mtime + 10 }]}
        selectedRunIds={["moe_coloc_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(countMatching("/api/series")).toBe(4);
      expect(countMatching("/cdf")).toBe(2);
      expect(countMatching("/api/pareto")).toBe(2);
      expect(countMatching("/requests?")).toBe(2);
    });
  });

  it("renders prefill-bounded TTFT breakdown heading and separate Client TTFT CDF option", async () => {
    render(
      <ExplorerView
        runs={MOCK_RUNS}
        selectedRunIds={["moe_coloc_run"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    await waitFor(() => {
      expect(
        screen.getByText(/TTFT Breakdown \(Arrival → Prefill Completion\) & Client TTFT/i),
      ).toBeInTheDocument();
    });
    const cdfSelect = screen.getByLabelText("CDF metric") as HTMLSelectElement;
    const optionValues = Array.from(cdfSelect.options).map((o) => o.value);
    expect(optionValues).toContain("ttft");
    expect(optionValues).toContain("client_ttft");
  });

  it("renders real indexer array-shaped utilization_summaries without crashing (R2-P0-1)", async () => {
    const runWithPlots: RunSummary = {
      ...MOCK_RUNS[0],
      run_id: "run_with_util_arrays",
      utilization_summaries: {
        busy_time_percent: [
          {
            cluster_role: "MONOLITHIC",
            replica_id: "0",
            stage_id: "0",
            lane: "local_0",
            has_time_series: false,
            min: 10.0,
            max: 90.0,
            weighted_mean: 50.0,
          },
          {
            cluster_role: "MONOLITHIC",
            replica_id: "1",
            stage_id: "0",
            lane: "local_0",
            has_time_series: false,
            min: 20.0,
            max: 95.0,
            weighted_mean: 70.0,
          },
        ],
        mfu: [
          {
            cluster_role: "MONOLITHIC",
            replica_id: "0",
            stage_id: "0",
            lane: "local_0",
            has_time_series: true,
            min: 0.1,
            max: 0.55,
            weighted_mean: 0.42,
          },
        ],
        memory_usage_percent: [
          {
            cluster_role: "MONOLITHIC",
            replica_id: "0",
            stage_id: "0",
            lane: "local_0",
            has_time_series: false,
            min: null,
            max: null,
            weighted_mean: null,
          },
        ],
      },
    };

    render(
      <ExplorerView
        runs={[runWithPlots]}
        selectedRunIds={["run_with_util_arrays"]}
        onSelectRuns={() => {}}
        onRefresh={() => {}}
        onOpenStudio={() => {}}
        resolvedTheme="light"
      />,
    );

    expect(screen.getByText("Utilization (Mean)")).toBeInTheDocument();
    expect(screen.getByText(/busy time 60\.0% · MFU 0\.42/)).toBeInTheDocument();
    expect(screen.getByText(/max busy time 95\.0% · max MFU 0\.55/)).toBeInTheDocument();
  });
});

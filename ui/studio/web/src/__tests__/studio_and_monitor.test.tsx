import { describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { TopologyPreview, computeTopologySummary } from "../components/TopologyPreview";
import { GuardBanner } from "../components/GuardBanner";
import { AdvancedDrawer } from "../components/AdvancedDrawer";
import { ConfigStudioView } from "../views/ConfigStudioView";
import { RunMonitorView } from "../views/RunMonitorView";
import type { JobRecord, RunSummary, SchemaFieldMeta, StudioSchemaResponse } from "../api/client";

describe("Track B Studio components & RunMonitorView", () => {
  it("computes GPU counts across co-location, PDD, and PD-AF topologies", () => {
    const coloc = computeTopologySummary({
      sys_arch: "co-location",
      cluster_config_num_replicas: 2,
      replica_config_attn_tensor_parallel_size: 4,
      replica_config_moe_tensor_parallel_size: 2,
      replica_config_moe_expert_parallel_size: 2,
      replica_config_num_pipeline_stages: 1,
    });
    expect(coloc.totalGpus).toBe(8);
    expect(coloc.roles).toHaveLength(1);

    const pdd = computeTopologySummary({
      sys_arch: "pd-disaggregation",
      cluster_config_prefill_cluster_num_replicas: 1,
      cluster_config_decode_cluster_num_replicas: 2,
      replica_config_attn_tensor_parallel_size: 2,
      replica_config_num_pipeline_stages: 1,
    });
    expect(pdd.totalGpus).toBe(6);
    expect(pdd.roles.map((r) => r.role)).toEqual(["PREFILL", "DECODE"]);

    const pdaf = computeTopologySummary({
      sys_arch: "pd-af-disaggregation",
      cluster_config_prefill_cluster_num_replicas: 1,
      cluster_config_decode_attn_cluster_num_replicas: 1,
      cluster_config_decode_ffn_cluster_num_replicas: 2,
      replica_config_attn_tensor_parallel_size: 2,
      replica_config_moe_tensor_parallel_size: 2,
      replica_config_moe_expert_parallel_size: 2,
      replica_config_num_pipeline_stages: 1,
    });
    expect(pdaf.roles.map((r) => r.role)).toEqual(["PREFILL", "DECODE_ATTN", "DECODE_FFN"]);
    expect(pdaf.totalGpus).toBeGreaterThanOrEqual(8);

    render(<TopologyPreview params={{ sys_arch: "pd-disaggregation" }} />);
    expect(screen.getByText("KV Transfer")).toBeInTheDocument();
  });

  it("reads per-cluster PDD and PD-AF parallelism and device parameters in TopologyPreview", () => {
    const colocDefault = computeTopologySummary({ sys_arch: "co-location" });
    expect(colocDefault.roles[0].detail).toContain("A100");

    const pdafEp = computeTopologySummary({
      sys_arch: "pd-af-disaggregation",
      cluster_config_prefill_cluster_num_replicas: 1,
      cluster_config_prefill_replica_config_device: "a800",
      cluster_config_prefill_replica_config_attn_tensor_parallel_size: 2,
      cluster_config_prefill_replica_config_moe_tensor_parallel_size: 1,
      cluster_config_prefill_replica_config_moe_expert_parallel_size: 2,
      cluster_config_decode_attn_cluster_num_replicas: 1,
      cluster_config_decode_attn_replica_config_device: "a800",
      cluster_config_decode_attn_replica_config_attn_tensor_parallel_size: 1,
      cluster_config_decode_ffn_cluster_num_replicas: 1,
      cluster_config_decode_ffn_replica_config_device: "a800",
      cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size: 1,
      cluster_config_decode_ffn_replica_config_moe_expert_parallel_size: 4,
    });
    expect(pdafEp.totalGpus).toBe(7);
    expect(pdafEp.roles[0].detail).toContain("A800");
    expect(pdafEp.roles[2].detail).toContain("EP4");
    expect(pdafEp.roles[2].totalGpus).toBe(4);
  });

  it("renders blocking release_guards errors in GuardBanner", () => {
    render(
      <GuardBanner
        validation={{
          valid: false,
          errors: [
            {
              code: "PD_DISAGGREGATION_PARALLEL_CLUSTER",
              field: "enable_parallel_clusters",
              message: "Sequential PDD requires --no-enable_parallel_clusters",
            },
          ],
          warnings: [],
          locks: {
            enable_parallel_clusters: { value: false, reason: "Locked in v0.4" },
          },
          profiling_files: [],
          cli_args: [],
          cli_command: "",
        }}
      />,
    );
    expect(screen.getByText(/Blocking Guard Violation/i)).toBeInTheDocument();
    expect(screen.getByText(/Sequential PDD requires/i)).toBeInTheDocument();
  });

  it("submits only the selected compute predictor and restores the preset", async () => {
    const key = "execution_time_predictor_config_type";
    const rf = "random_forrest_execution_time_predictor_config_";
    const linear = "linear_regression_execution_time_predictor_config_";
    const field = (name: string, value: unknown): SchemaFieldMeta => ({
      name, label: name, cli_flag: "--" + name, type: "string", default: value,
      choices: null, group: "architecture", is_core: true,
    });
    const schema = {
      total_fields: 1,
      groups: [{ id: "architecture", title: "Architecture", description: "", fields: [key] }],
      fields: { [key]: field(key, "random_forrest") },
    };
    const preset = {
      id: "dense", title: "Dense", category: "co-location", mode: "offline",
      script_path: "dense.sh", description: "",
      params: { cc_backend_config_type: "analytical", [rf + "enable_dummy_mode"]: true,
        [rf + "dummy_execution_time_ms"]: 2, [rf + "max_depth"]: [8] },
    };
    const submissions: Record<string, unknown>[] = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
      if (url === "/api/runs") submissions.push(JSON.parse(String(init.body)).params);
      return Response.json({ job_id: "id", valid: true, errors: [], warnings: [], locks: {}, profiling_files: [] });
    }));
    render(<ConfigStudioView schema={schema} presets={[preset]} onJobLaunched={() => {}} />);
    const mode = screen.getByLabelText("Compute Predictor");
    const submit = async () => {
      const launch = screen.getByRole("button", { name: /Run Sim/ });
      fireEvent.click(launch);
      await waitFor(() => expect(launch).toBeEnabled());
      return submissions.at(-1);
    };
    expect(mode).toHaveValue("dummy");
    fireEvent.change(mode, { target: { value: "learned" } });
    expect(screen.getByLabelText("Regression model")).toHaveValue("random_forrest");
    expect(await submit()).toEqual({
      cc_backend_config_type: "analytical", [key]: "random_forrest",
      [rf + "enable_dummy_mode"]: false, [rf + "max_depth"]: [8],
    });
    fireEvent.change(screen.getByLabelText("Regression model"), { target: { value: "linear_regression" } });
    expect(await submit()).toEqual({
      cc_backend_config_type: "analytical", [key]: "linear_regression", [linear + "enable_dummy_mode"]: false,
    });
    fireEvent.change(mode, { target: { value: "roofline" } });
    expect(screen.queryByLabelText("Regression model")).toBeNull();
    expect(await submit()).toEqual({ cc_backend_config_type: "analytical", [key]: "roofline" });
    fireEvent.change(mode, { target: { value: "dummy" } });
    expect(await submit()).toEqual({
      cc_backend_config_type: "analytical", [key]: "random_forrest", [rf + "enable_dummy_mode"]: true,
    });
    fireEvent.click(screen.getByText("Dense"));
    expect(await submit()).toEqual(preset.params);
  });

  it("filters ~600+ fields inside AdvancedDrawer", () => {
    const fields: Record<string, SchemaFieldMeta> = {
      foo_alpha: {
        name: "foo_alpha",
        label: "Foo Alpha",
        cli_flag: "--foo_alpha",
        type: "integer",
        default: 1,
        choices: null,
        group: "advanced",
        is_core: false,
      },
      bar_beta: {
        name: "bar_beta",
        label: "Bar Beta",
        cli_flag: "--bar_beta",
        type: "boolean",
        default: false,
        choices: null,
        group: "advanced",
        is_core: false,
      },
    };
    const onChange = vi.fn();
    render(
      <AdvancedDrawer
        open
        fields={fields}
        params={{}}
        onChange={onChange}
        onClose={() => {}}
      />,
    );
    fireEvent.change(screen.getByPlaceholderText(/Search all/i), {
      target: { value: "beta" },
    });
    expect(screen.queryByText("--foo_alpha")).not.toBeInTheDocument();
    expect(screen.getByText("--bar_beta")).toBeInTheDocument();
  });

  it("edits array and object fields cleanly in AdvancedDrawer without string corruption", () => {
    const fields: Record<string, SchemaFieldMeta> = {
      cudagraph_capture_sizes: {
        name: "cudagraph_capture_sizes",
        label: "Cudagraph Capture Sizes",
        cli_flag: "--cudagraph_capture_sizes",
        type: "array",
        default: [8, 16],
        choices: null,
        group: "advanced",
        is_core: false,
      },
      proposer_overhead: {
        name: "proposer_overhead",
        label: "Proposer Overhead",
        cli_flag: "--proposer_overhead",
        type: "object",
        default: { ngram: 0.0 },
        choices: null,
        group: "advanced",
        is_core: false,
      },
    };
    const onChange = vi.fn();
    render(
      <AdvancedDrawer
        open
        fields={fields}
        params={{}}
        onChange={onChange}
        onClose={() => {}}
      />,
    );

    const arrInput = screen.getByDisplayValue("8, 16");
    fireEvent.change(arrInput, { target: { value: "8, 16, 32, 64" } });
    expect(onChange).toHaveBeenCalledWith("cudagraph_capture_sizes", [8, 16, 32, 64]);

    const objInput = screen.getByDisplayValue('{"ngram":0}');
    fireEvent.change(objInput, { target: { value: '{"ngram":0.5}' } });
    expect(onChange).toHaveBeenCalledWith("proposer_overhead", { ngram: 0.5 });
  });

  it("rejects non-finite numeric edits and allows fractional steps in AdvancedDrawer", () => {
    const fields: Record<string, SchemaFieldMeta> = {
      float_budget: {
        name: "float_budget",
        label: "Float Budget",
        cli_flag: "--float_budget",
        type: "number",
        default: 1.5,
        choices: null,
        group: "advanced",
        is_core: false,
      },
      int_budget: {
        name: "int_budget",
        label: "Int Budget",
        cli_flag: "--int_budget",
        type: "integer",
        default: 4,
        choices: null,
        group: "advanced",
        is_core: false,
      },
    };
    const onChange = vi.fn();
    render(
      <AdvancedDrawer open fields={fields} params={{}} onChange={onChange} onClose={() => {}} />,
    );

    const floatInput = screen.getByDisplayValue("1.5");
    const intInput = screen.getByDisplayValue("4");
    expect(floatInput).toHaveAttribute("step", "any");
    expect(intInput).toHaveAttribute("step", "1");

    fireEvent.change(floatInput, { target: { value: "2.25" } });
    expect(onChange).toHaveBeenCalledWith("float_budget", 2.25);

    fireEvent.change(floatInput, { target: { value: "" } });
    expect(onChange).toHaveBeenCalledWith("float_budget", "");

    onChange.mockClear();
    fireEvent.change(floatInput, { target: { value: "not-a-number" } });
    fireEvent.change(intInput, { target: { value: "nope" } });
    for (const call of onChange.mock.calls) {
      expect(Number.isNaN(call[1])).toBe(false);
    }
    expect(onChange).not.toHaveBeenCalledWith("float_budget", Number.NaN);
    expect(onChange).not.toHaveBeenCalledWith("int_budget", Number.NaN);
  });

  it("counts DECODE_ATTN attn_dp and shows PD-AF CUDA graph from use_cuda_graph", () => {
    const pdaf = computeTopologySummary({
      sys_arch: "pd-af-disaggregation",
      cluster_config_prefill_cluster_num_replicas: 1,
      cluster_config_prefill_replica_config_attn_tensor_parallel_size: 2,
      cluster_config_prefill_replica_config_attn_dp: 1,
      cluster_config_prefill_replica_config_moe_tensor_parallel_size: 1,
      cluster_config_prefill_replica_config_moe_expert_parallel_size: 2,
      cluster_config_prefill_replica_config_num_pipeline_stages: 1,
      cluster_config_decode_attn_cluster_num_replicas: 2,
      cluster_config_decode_attn_replica_config_attn_tensor_parallel_size: 4,
      cluster_config_decode_attn_replica_config_attn_dp: 2,
      cluster_config_decode_attn_replica_config_num_pipeline_stages: 1,
      cluster_config_decode_ffn_cluster_num_replicas: 1,
      cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size: 1,
      cluster_config_decode_ffn_replica_config_moe_expert_parallel_size: 2,
      cluster_config_decode_ffn_replica_config_num_pipeline_stages: 1,
      use_cuda_graph: true,
    });
    expect(pdaf.roles.map((r) => r.role)).toEqual(["PREFILL", "DECODE_ATTN", "DECODE_FFN"]);
    expect(pdaf.roles[1].gpusPerReplica).toBe(8);
    expect(pdaf.roles[1].totalGpus).toBe(16);
    expect(pdaf.roles[1].detail).toContain("TP4 DP2");
    expect(pdaf.totalGpus).toBe(20);

    const { unmount } = render(
      <TopologyPreview
        params={{
          sys_arch: "pd-af-disaggregation",
          cluster_config_decode_attn_replica_config_attn_tensor_parallel_size: 4,
          cluster_config_decode_attn_replica_config_attn_dp: 2,
          use_cuda_graph: true,
        }}
      />,
    );
    expect(screen.getByText(/TP4 DP2/)).toBeInTheDocument();
    expect(screen.getAllByText(/CG=af/).length).toBeGreaterThan(0);
    unmount();

    render(
      <TopologyPreview
        params={{
          sys_arch: "co-location",
          decode_cuda_graph_mode: "full_decode_only",
          use_cuda_graph: true,
        }}
      />,
    );
    expect(screen.getByText(/CG=full_decode_only/)).toBeInTheDocument();
    expect(screen.queryByText(/CG=af/)).not.toBeInTheDocument();
  });

  it("clears incompatible CUDA graph flags when ConfigStudioView switches sys_arch", async () => {
    const schema: StudioSchemaResponse = {
      total_fields: 3,
      groups: [
        {
          id: "topology",
          title: "Topology",
          description: "Architecture and CUDA graph",
          fields: ["sys_arch", "use_cuda_graph", "numeric_limit"],
        },
      ],
      fields: {
        sys_arch: {
          name: "sys_arch",
          label: "System Architecture",
          cli_flag: "--sys_arch",
          type: "string",
          default: "co-location",
          choices: ["co-location", "pd-disaggregation", "pd-af-disaggregation"],
          group: "topology",
          is_core: true,
        },
        use_cuda_graph: {
          name: "use_cuda_graph",
          label: "Use CUDA Graph",
          cli_flag: "--use_cuda_graph",
          type: "boolean",
          default: false,
          choices: null,
          group: "topology",
          is_core: true,
        },
        numeric_limit: {
          name: "numeric_limit",
          label: "Numeric Limit",
          cli_flag: "--numeric_limit",
          type: "number",
          default: 1.5,
          choices: null,
          group: "topology",
          is_core: true,
        },
      },
    };
    const seen: Record<string, unknown>[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        if (init?.body) seen.push(JSON.parse(String(init.body)).params as Record<string, unknown>);
        return new Response(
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
        );
      }),
    );

    render(<ConfigStudioView schema={schema} presets={[]} onJobLaunched={() => {}} />);

    fireEvent.change(screen.getByDisplayValue("co-location"), {
      target: { value: "pd-af-disaggregation" },
    });
    await waitFor(() => {
      const latest = seen.at(-1);
      expect(latest?.sys_arch).toBe("pd-af-disaggregation");
      expect(latest?.decode_cuda_graph_mode).toBe("none");
    });

    fireEvent.click(screen.getByRole("checkbox"));
    await waitFor(() => expect(seen.at(-1)?.use_cuda_graph).toBe(true));

    fireEvent.change(screen.getByDisplayValue("pd-af-disaggregation"), {
      target: { value: "co-location" },
    });
    await waitFor(() => {
      const latest = seen.at(-1);
      expect(latest?.sys_arch).toBe("co-location");
      expect(latest?.use_cuda_graph).toBe(false);
    });

    fireEvent.click(screen.getByRole("checkbox"));
    await waitFor(() => expect(seen.at(-1)?.use_cuda_graph).toBe(true));
    fireEvent.change(screen.getByDisplayValue("co-location"), {
      target: { value: "pd-disaggregation" },
    });
    await waitFor(() => {
      const latest = seen.at(-1);
      expect(latest?.sys_arch).toBe("pd-disaggregation");
      expect(latest?.use_cuda_graph).toBe(false);
    });

    const limit = screen.getByDisplayValue("1.5") as HTMLInputElement;
    expect(limit).toHaveAttribute("step", "any");
    fireEvent.change(limit, { target: { value: "" } });
    await waitFor(() => expect(seen.at(-1)?.numeric_limit).toBe(""));
    fireEvent.change(limit, { target: { value: "2.25" } });
    await waitFor(() => expect(seen.at(-1)?.numeric_limit).toBe(2.25));
    fireEvent.change(limit, { target: { value: "not-a-number" } });
    await waitFor(() => expect(Number.isNaN(seen.at(-1)?.numeric_limit)).toBe(false));
    expect(seen.some((params) => Number.isNaN(params.numeric_limit as number))).toBe(false);

    vi.unstubAllGlobals();
  });

  it("accounts for attn_dp in TopologyPreview GPU totals", () => {
    const dpColoc = computeTopologySummary({
      sys_arch: "co-location",
      cluster_config_num_replicas: 1,
      replica_config_num_pipeline_stages: 2,
      replica_config_attn_tensor_parallel_size: 2,
      replica_config_attn_dp: 2,
      replica_config_moe_tensor_parallel_size: 1,
      replica_config_moe_expert_parallel_size: 4,
    });
    expect(dpColoc.totalGpus).toBe(8);
  });

  it("renders RunMonitorView job rows and inspect callback", () => {
    const onInspect = vi.fn();
    const jobs: JobRecord[] = [
      {
        job_id: "job123",
        mode: "dummy_check",
        run_id: "smoke_dummy",
        status: "completed",
        created_at: 1700000000,
        started_at: 1700000001,
        finished_at: 1700000003,
        duration_s: 2.0,
        exit_code: 0,
        cli_command: "python -m frontier.main",
        log_lines: 12,
      },
    ];
    const runs: RunSummary[] = [];
    render(
      <RunMonitorView
        jobs={jobs}
        runs={runs}
        selectedJobId="job123"
        onSelectJob={() => {}}
        onCancelJob={() => {}}
        onInspectRun={onInspect}
      />,
    );
    expect(screen.getByText("smoke_dummy")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Inspect Results/i }));
    expect(onInspect).toHaveBeenCalledWith("smoke_dummy");
  });

  it("indicates truncation and allows expanding when config diffs exceed 60 rows", async () => {
    const diffs = Array.from({ length: 75 }, (_, i) => ({
      key: `cluster_config.param_${i}`,
      base: i,
      head: i + 1,
    }));
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            base_id: "run_a",
            head_id: "run_b",
            config_diffs: diffs,
            metric_diffs: [],
          }),
          { status: 200 },
        ),
      ),
    );
    const makeRun = (run_id: string): RunSummary => ({
      run_id,
      relative_path: run_id,
      mtime: 1,
      sys_arch: "co-location",
      simulation_mode: "online",
      model: "m",
      device: "a100",
      cluster_roles: ["MONOLITHIC"],
      total_gpus: 1,
      total_requests: 1,
      completed_requests: 1,
      ttft_p50_ms: 10,
      ttft_p95_ms: 10,
      ttft_p99_ms: 10,
      tpot_p50_ms: 5,
      tpot_p95_ms: 5,
      tpot_p99_ms: 5,
      e2e_p50_ms: 50,
      requests_per_second: 1,
      tokens_per_second: 10,
      tokens_per_second_per_gpu: 10,
      memory_utilization_percent: {},
      has_request_metrics: true,
      has_chrome_trace: false,
      available_series: [],
    });

    render(
      <RunMonitorView
        jobs={[]}
        runs={[makeRun("run_b"), makeRun("run_a")]}
        selectedJobId={null}
        onSelectJob={() => {}}
        onCancelJob={() => {}}
        onInspectRun={() => {}}
      />,
    );

    expect(await screen.findByText(/Showing 60 of 75/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Show all 75/i }));
    expect(screen.getByText("cluster_config.param_74")).toBeInTheDocument();
    vi.unstubAllGlobals();
  });
});

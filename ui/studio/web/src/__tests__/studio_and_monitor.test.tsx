import { describe, expect, it, vi } from "vitest";
import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";
import { TopologyPreview, computeTopologySummary } from "../components/TopologyPreview";
import { GuardBanner } from "../components/GuardBanner";
import { AdvancedDrawer, advancedFields } from "../components/AdvancedDrawer";
import { ConfigStudioView } from "../views/ConfigStudioView";
import { RunMonitorView } from "../views/RunMonitorView";
import type { JobRecord, RunSummary, SchemaFieldMeta, StudioSchemaResponse } from "../api/client";

describe("Track B Studio components & RunMonitorView", () => {
  it("filters inactive roles and derived parallelism from Advanced Overrides", () => {
    const names = ["cluster_config_prefill_replica_config_network_device",
      "cluster_config_decode_replica_config_network_device",
      "cluster_config_decode_attn_replica_config_network_device",
      "cluster_config_decode_ffn_replica_config_network_device",
      "collective_sim_cc_backend_config_runtime_num_replicas",
      "cluster_config_decode_ffn_af_pipeline_num_micro_batch"];
    const fields = Object.fromEntries(names.map(name => [name, { name, is_core: false }])) as Record<string, SchemaFieldMeta>;
    const visible = (sys_arch: string) => advancedFields(fields, { sys_arch }).map(f => f.name);
    expect(visible("co-location")).toEqual([]);
    expect(visible("pd-disaggregation")).toEqual(names.slice(0, 2));
    expect(visible("pd-af-disaggregation")).toEqual([names[0], names[2], names[3]]);
  });

  it("shows collective_sim parallel fields when enabled per active role only", () => {
    const parallelKey = "collective_sim_cc_backend_config_parallel_strategy";
    const fields: Record<string, SchemaFieldMeta> = {
      [parallelKey]: {
        name: parallelKey,
        label: "Parallel Strategy",
        cli_flag: `--${parallelKey}`,
        type: "string",
        default: "",
        choices: null,
        group: "advanced",
        is_core: false,
      },
    };
    expect(
      advancedFields(fields, {
        sys_arch: "pd-disaggregation",
        cc_backend_config_type: "analytical",
        cluster_config_prefill_cc_backend_config_type: "collective_sim",
      }).map((f) => f.name),
    ).toEqual([parallelKey]);
    expect(
      advancedFields(fields, {
        sys_arch: "co-location",
        cc_backend_config_type: "analytical",
        cluster_config_prefill_cc_backend_config_type: "collective_sim",
      }),
    ).toEqual([]);
  });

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
      const before = submissions.length;
      await waitFor(() => expect(launch).toBeEnabled());
      fireEvent.click(launch);
      await waitFor(() => expect(submissions.length).toBeGreaterThan(before));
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

  it("ignores unregistered role DP keys and shows PD-AF CUDA graph from use_cuda_graph", () => {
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
    expect(pdaf.roles[1].gpusPerReplica).toBe(4);
    expect(pdaf.roles[1].totalGpus).toBe(8);
    expect(pdaf.roles[1].detail).not.toContain("DP2");
    expect(pdaf.totalGpus).toBe(12);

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
    expect(screen.getByText(/TP4 PP1/)).toBeInTheDocument();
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

  it("shows only active roles, applies locks immediately and clears stale parameters", async () => {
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

    const topology = {
      cluster_config_num_replicas: "Monolithic Replicas",
      cluster_config_prefill_cluster_num_replicas: "Prefill Replicas",
      cluster_config_decode_cluster_num_replicas: "Decode Replicas",
      cluster_config_decode_attn_cluster_num_replicas: "Decode-Attn Replicas",
      cluster_config_decode_ffn_cluster_num_replicas: "Decode-FFN Replicas",
      cluster_config_prefill_replica_config_num_pipeline_stages: "Prefill PP",
      cluster_config_decode_attn_replica_config_num_pipeline_stages: "Decode-Attn PP",
      cluster_config_decode_ffn_replica_config_num_pipeline_stages: "Decode-FFN PP",
      replica_config_attn_dp: "Attention DP",
      cluster_config_decode_attn_af_pipeline_num_micro_batch: "AF Microbatches",
    };
    for (const [name, label] of Object.entries(topology)) {
      schema.groups[0].fields.push(name);
      schema.fields[name] = { name, label, cli_flag: "--" + name, group: "topology",
        type: "integer", default: 1, choices: null, is_core: true };
    }
    render(<ConfigStudioView schema={schema} presets={[]} onJobLaunched={() => {}} />);

    expect(screen.getByLabelText("Monolithic Replicas")).toBeEnabled();
    expect(screen.queryByLabelText("Decode Replicas")).toBeNull();
    expect(screen.queryByLabelText("Prefill Replicas")).toBeNull();
    fireEvent.change(screen.getByDisplayValue("co-location"), {
      target: { value: "pd-af-disaggregation" },
    });
    expect(screen.queryByLabelText("Monolithic Replicas")).toBeNull();
    expect(screen.queryByLabelText("Decode Replicas")).toBeNull();
    expect(screen.getByLabelText("Prefill PP")).toBeEnabled();
    for (const label of ["Decode-Attn PP", "Decode-FFN PP", "Attention DP"]) {
      expect(screen.getByLabelText(label)).toBeDisabled();
      expect(screen.getByLabelText(label)).toHaveValue(1);
    }
    fireEvent.change(screen.getByLabelText("AF Microbatches"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("Decode-FFN Replicas"), { target: { value: "3" } });
    await waitFor(() => {
      const latest = seen.at(-1);
      expect(latest?.cluster_config_decode_attn_af_pipeline_num_micro_batch).toBe(2);
      expect(latest?.cluster_config_decode_ffn_af_pipeline_num_micro_batch).toBe(2);
      expect(latest?.cluster_config_decode_ffn_cluster_num_replicas).toBe(3);
      expect(latest?.cluster_config_num_replicas).toBeUndefined();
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
      expect(latest?.use_cuda_graph).toBeUndefined();
      expect(Object.keys(latest ?? {}).some(k => k.startsWith("cluster_config_decode"))).toBe(false);
    });

    expect(screen.queryByRole("checkbox")).toBeNull();
    fireEvent.change(screen.getByDisplayValue("co-location"), {
      target: { value: "pd-disaggregation" },
    });
    expect(screen.getByLabelText("Attention DP")).toBeEnabled();
    expect(screen.queryByLabelText("Monolithic Replicas")).toBeNull();
    expect(screen.queryByLabelText("Decode-Attn Replicas")).toBeNull();
    expect(screen.getByLabelText("Prefill Replicas")).toBeEnabled();
    fireEvent.change(screen.getByLabelText("Decode Replicas"), { target: { value: "4" } });
    await waitFor(() => {
      const latest = seen.at(-1);
      expect(latest?.sys_arch).toBe("pd-disaggregation");
      expect(latest?.cluster_config_decode_cluster_num_replicas).toBe(4);
      expect(latest?.replica_config_attn_tensor_parallel_size).toBeUndefined();
      expect(latest?.cluster_config_decode_replica_config_attn_tensor_parallel_size).toBe(4);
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

  it("seeds PD-AF defaults when switching sys_arch with omitted simulation_mode", async () => {
    const seen: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (url === "/api/validate") {
          seen.push(JSON.parse(String(init?.body)).params);
        }
        return Response.json({ valid: true, errors: [], warnings: [], locks: {}, profiling_files: [] });
      }),
    );
    const schema: StudioSchemaResponse = {
      total_fields: 2,
      groups: [
        {
          id: "architecture",
          title: "Architecture",
          description: "",
          fields: ["sys_arch"],
        },
      ],
      fields: {
        sys_arch: {
          name: "sys_arch",
          label: "Architecture",
          cli_flag: "--sys_arch",
          type: "string",
          default: "co-location",
          choices: ["co-location", "pd-disaggregation", "pd-af-disaggregation"],
          group: "architecture",
          is_core: true,
        },
        simulation_mode: {
          name: "simulation_mode",
          label: "Simulation Mode",
          cli_flag: "--simulation_mode",
          type: "string",
          default: "online",
          choices: ["online", "offline"],
          group: "architecture",
          is_core: false,
        },
      },
    };
    const presets = [
      {
        id: "co-location/online/no_mode",
        title: "No Mode Preset",
        category: "co-location",
        mode: "online",
        script_path: "no_mode.sh",
        description: "",
        params: { sys_arch: "co-location", replica_config_total_expert_num: 1 },
      },
      {
        id: "pd-af-disagg/online/dense_model_basic_online",
        title: "AF Dense Online",
        category: "pd-af-disagg",
        mode: "online",
        script_path: "af_dense.sh",
        description: "",
        params: {
          sys_arch: "pd-af-disaggregation",
          cluster_config_decode_attn_af_pipeline_num_micro_batch: 2,
          cluster_config_decode_attn_micro_batch_size: 8,
          cluster_config_decode_ffn_replica_scheduler_config_type: "vllm_v1",
        },
      },
    ];
    render(<ConfigStudioView schema={schema} presets={presets} onJobLaunched={() => {}} />);
    fireEvent.change(screen.getByDisplayValue("co-location"), {
      target: { value: "pd-af-disaggregation" },
    });
    await waitFor(() => {
      const latest = seen.at(-1);
      expect(latest?.sys_arch).toBe("pd-af-disaggregation");
      expect(latest?.cluster_config_decode_attn_micro_batch_size).toBe(8);
      expect(latest?.cluster_config_decode_attn_af_pipeline_num_micro_batch).toBe(2);
    });
    vi.unstubAllGlobals();
  });

  it("clears stale MoE fields across all roles on model switch, keeps PDD MoE attn_dp, and clears cudagraph_capture_sizes when toggled off", async () => {
    const { changeTopology } = await import("../topology");
    const initial = {
      sys_arch: "pd-disaggregation",
      replica_config_model_name: "Phi-tiny-MoE-instruct",
      replica_config_attn_dp: 2,
      replica_config_total_expert_num: 8,
      replica_config_moe_expert_parallel_size: 2,
      replica_config_moe_tensor_parallel_size: 2,
      cluster_config_prefill_replica_config_total_expert_num: 8,
      cluster_config_prefill_replica_config_moe_tensor_parallel_size: 2,
      cluster_config_decode_replica_config_router_topk: 2,
      cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size: 4,
      decode_cuda_graph_mode: "full_decode_only",
      use_cuda_graph: false,
      cudagraph_capture_sizes: [8, 16, 32],
    };

    const switched = changeTopology(initial, "replica_config_model_name", "Qwen3-30B-A3B", true);
    expect(switched.replica_config_total_expert_num).toBeUndefined();
    expect(switched.replica_config_moe_expert_parallel_size).toBeUndefined();
    expect(switched.replica_config_moe_tensor_parallel_size).toBeUndefined();
    expect(switched.cluster_config_prefill_replica_config_total_expert_num).toBeUndefined();
    expect(switched.cluster_config_prefill_replica_config_moe_tensor_parallel_size).toBeUndefined();
    expect(switched.cluster_config_decode_replica_config_router_topk).toBeUndefined();
    // decode_ffn TP is preserved
    expect(switched.cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size).toBe(4);
    // PDD attn_dp is not forced to 1 on MoE model switch
    expect(switched.replica_config_attn_dp).toBe(2);

    // Toggling CUDA Graph off clears orphan cudagraph_capture_sizes (P1-9(f))
    const cgOff = changeTopology(switched, "decode_cuda_graph_mode", "none", true);
    expect(cgOff.cudagraph_capture_sizes).toBeUndefined();
  });

  it("sends X-Frontier-Studio header on mutating API calls and disables Copy CLI Cmd while validation is pending or errored", async () => {
    const seenHeaders: Array<Headers> = [];
    let rejectValidation = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        if (init?.headers) seenHeaders.push(new Headers(init.headers));
        if (rejectValidation) {
          return new Response("Validation unavailable", { status: 503 });
        }
        return new Response(
          JSON.stringify({
            valid: true,
            errors: [],
            warnings: [],
            locks: {},
            profiling_files: [],
            cli_args: ["--sys_arch", "co-location"],
            cli_command: "python -m frontier.main --sys_arch co-location",
          }),
          { status: 200 },
        );
      }),
    );

    const schema: StudioSchemaResponse = {
      total_fields: 1,
      groups: [{ id: "architecture", title: "Arch", description: "", fields: ["sys_arch"] }],
      fields: {
        sys_arch: {
          name: "sys_arch",
          label: "Architecture",
          cli_flag: "--sys_arch",
          type: "string",
          default: "co-location",
          choices: ["co-location", "pd-disaggregation"],
          group: "architecture",
          is_core: true,
        },
      },
    };

    render(<ConfigStudioView schema={schema} presets={[]} onJobLaunched={() => {}} />);
    const copyBtn = screen.getByRole("button", { name: /Copy CLI Cmd/i });
    // Disabled while initial debounced validation is pending
    expect(copyBtn).toBeDisabled();

    await waitFor(() => {
      expect(copyBtn).toBeEnabled();
    });
    expect(seenHeaders.some((h) => h.get("X-Frontier-Studio") === "1")).toBe(true);

    // Change params while validation errors -> Copy CLI Cmd becomes disabled and error shows
    rejectValidation = true;
    fireEvent.change(screen.getByDisplayValue("co-location"), {
      target: { value: "pd-disaggregation" },
    });
    expect(copyBtn).toBeDisabled();
    await waitFor(() => {
      expect(screen.getByText(/Configuration validation failed/i)).toBeInTheDocument();
    });
    expect(copyBtn).toBeDisabled();
    vi.unstubAllGlobals();
  });

  it("reconnects RunMonitorView SSE log stream with deduplication on transient errors", async () => {
    vi.useFakeTimers();
    try {
      class ReconnectES {
        static instances: ReconnectES[] = [];
        onmessage: ((ev: MessageEvent) => void) | null = null;
        onerror: ((ev: Event) => void) | null = null;
        listeners: Record<string, Array<(ev: MessageEvent) => void>> = {};
        closed = false;
        constructor(public url: string) {
          ReconnectES.instances.push(this);
        }
        addEventListener(type: string, cb: (ev: MessageEvent) => void) {
          (this.listeners[type] ??= []).push(cb);
        }
        close() {
          this.closed = true;
        }
      }
      vi.stubGlobal("EventSource", ReconnectES);

      const jobs: JobRecord[] = [
        {
          job_id: "job_sse",
          mode: "run",
          run_id: "run_sse",
          status: "running",
          created_at: 1,
          started_at: 1,
          finished_at: null,
          duration_s: 1,
          exit_code: null,
          cli_command: "python -m frontier.main",
          log_lines: 0,
        },
      ];

      const { container } = render(
        <RunMonitorView
          jobs={jobs}
          runs={[]}
          selectedJobId="job_sse"
          onSelectJob={() => {}}
          onCancelJob={() => {}}
          onInspectRun={() => {}}
        />,
      );

      expect(ReconnectES.instances).toHaveLength(1);
      const first = ReconnectES.instances[0];
      act(() => {
        first.onmessage?.(new MessageEvent("message", { data: JSON.stringify({ line: "line-1" }) }));
        first.onerror?.(new Event("error"));
      });
      expect(first.closed).toBe(true);

      act(() => {
        vi.advanceTimersByTime(600);
      });
      expect(ReconnectES.instances).toHaveLength(2);
      const second = ReconnectES.instances[1];
      act(() => {
        // Server replays line-1 then emits line-2; line-1 must be deduplicated
        second.onmessage?.(new MessageEvent("message", { data: JSON.stringify({ line: "line-1" }) }));
        second.onmessage?.(new MessageEvent("message", { data: JSON.stringify({ line: "line-2" }) }));
      });
      expect(container.querySelector("pre")?.textContent).toBe("line-1\nline-2");
    } finally {
      vi.useRealTimers();
      vi.unstubAllGlobals();
    }
  });

  it("matches exact or hash-suffixed run_id in App handleInspectRun without substring collisions and surfaces missing runs", async () => {
    const { App } = await import("../App");
    window.history.replaceState({}, "", "/?tab=monitor&job=job_missing");
    const runsList = [
      {
        run_id: "prefix_my_run_other",
        relative_path: "prefix_my_run_other",
        mtime: 100,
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
        tpot_p50_ms: 1,
        tpot_p95_ms: 1,
        tpot_p99_ms: 1,
        e2e_p50_ms: 20,
        requests_per_second: 1,
        tokens_per_second: 10,
        tokens_per_second_per_gpu: 10,
        memory_utilization_percent: {},
        has_request_metrics: true,
        has_chrome_trace: false,
        available_series: [],
      },
      {
        run_id: "my_run__abc123",
        relative_path: "sub/my_run",
        mtime: 200,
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
        tpot_p50_ms: 1,
        tpot_p95_ms: 1,
        tpot_p99_ms: 1,
        e2e_p50_ms: 20,
        requests_per_second: 1,
        tokens_per_second: 10,
        tokens_per_second_per_gpu: 10,
        memory_utilization_percent: {},
        has_request_metrics: true,
        has_chrome_trace: false,
        available_series: [],
      },
    ];
    const jobsList = [
      {
        job_id: "job_missing",
        mode: "run",
        run_id: "missing_run",
        status: "completed",
        created_at: 1,
        started_at: 1,
        finished_at: 2,
        duration_s: 1,
        exit_code: 0,
        cli_command: "python -m frontier.main",
        log_lines: 0,
      },
      {
        job_id: "job_hashed",
        mode: "run",
        run_id: "my_run",
        status: "completed",
        created_at: 2,
        started_at: 2,
        finished_at: 3,
        duration_s: 1,
        exit_code: 0,
        cli_command: "python -m frontier.main",
        log_lines: 0,
      },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/health")) {
          return new Response(
            JSON.stringify({ status: "ok", outputs_dir: "outputs", repo_root: ".", indexed_runs: 2, active_jobs: 0 }),
            { status: 200 },
          );
        }
        if (url.includes("/api/runs/refresh")) {
          return new Response(JSON.stringify({ runs: runsList, count: runsList.length }), { status: 200 });
        }
        if (url.includes("/api/runs/diff")) {
          return new Response(JSON.stringify({ base_id: "a", head_id: "b", config_diffs: [], metric_diffs: [] }), { status: 200 });
        }
        if (url.includes("/api/runs")) {
          return new Response(JSON.stringify({ runs: runsList, outputs_dir: "outputs" }), { status: 200 });
        }
        if (url.includes("/api/jobs")) {
          return new Response(JSON.stringify({ jobs: jobsList }), { status: 200 });
        }
        if (url.includes("/api/presets")) {
          return new Response(JSON.stringify({ presets: [] }), { status: 200 });
        }
        if (url.includes("/api/schema")) {
          return new Response(JSON.stringify({ total_fields: 0, groups: [], fields: {} }), { status: 200 });
        }
        return new Response("{}", { status: 200 });
      }),
    );

    render(<App />);
    const inspectButtons = await screen.findAllByRole("button", { name: /Inspect Results/i });
    // First job is missing_run -> must surface missing notice instead of matching unrelated run
    fireEvent.click(inspectButtons[0]);
    expect(await screen.findByText(/Run "missing_run" was not found/i)).toBeInTheDocument();

    // Second job is my_run -> must select hash-suffixed my_run__abc123, NOT prefix_my_run_other
    fireEvent.click(inspectButtons[1]);
    await waitFor(() => {
      expect(window.location.search).toContain("runs=my_run__abc123");
    });
    window.history.replaceState({}, "", "/");
    vi.unstubAllGlobals();
  });

  it("parses boolean and string array inputs according to schema item_type (G2-P1-4)", async () => {
    const { parseArrayInput } = await import("../components/AdvancedDrawer");
    expect(parseArrayInput("true, false, 1, 0", "boolean")).toEqual([true, false, true, false]);
    expect(parseArrayInput("123, foo", "string")).toEqual(["123", "foo"]);
    expect(parseArrayInput("8, 16, 32", "integer")).toEqual([8, 16, 32]);
    expect(parseArrayInput("0.5, 1.25", "number")).toEqual([0.5, 1.25]);
  });

  it("bootstraps bearer token session via POST /api/auth/session on HTTP 401 and never puts tokens in URLs (G2-P1-5)", async () => {
    const { App } = await import("../App");
    const { api, clearAuthToken } = await import("../api/client");
    clearAuthToken();
    window.history.replaceState({}, "", "/");

    let authed = false;
    let sessionCalls = 0;
    const calledUrls: string[] = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        calledUrls.push(url);
        const headers = new Headers(init?.headers ?? {});
        if (url === "/api/auth/session") {
          sessionCalls += 1;
          if (
            headers.get("Authorization") === "Bearer my-secret" &&
            headers.get("X-Frontier-Studio") === "1"
          ) {
            authed = true;
            return new Response(JSON.stringify({ authenticated: true }), { status: 200 });
          }
          return new Response("Unauthorized", { status: 401 });
        }
        if (!authed) {
          return new Response("Unauthorized", { status: 401 });
        }
        if (url.includes("/api/health")) {
          return new Response(
            JSON.stringify({ status: "ok", outputs_dir: "outputs", repo_root: ".", indexed_runs: 0, active_jobs: 0 }),
            { status: 200 },
          );
        }
        if (url.includes("/api/runs")) {
          return new Response(JSON.stringify({ runs: [], outputs_dir: "outputs" }), { status: 200 });
        }
        if (url.includes("/api/jobs")) {
          return new Response(JSON.stringify({ jobs: [] }), { status: 200 });
        }
        if (url.includes("/api/presets")) {
          return new Response(JSON.stringify({ presets: [] }), { status: 200 });
        }
        if (url.includes("/api/schema")) {
          return new Response(JSON.stringify({ total_fields: 0, groups: [], fields: {} }), { status: 200 });
        }
        return new Response("{}", { status: 200 });
      }),
    );

    render(<App />);
    expect(await screen.findByText(/Authentication Required/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Bearer Token/i), {
      target: { value: "my-secret" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Sign In/i }));

    await waitFor(() => {
      expect(screen.getByText(/0 runs indexed/i)).toBeInTheDocument();
    });
    expect(sessionCalls).toBeGreaterThanOrEqual(1);
    expect(calledUrls.some((u) => u.includes("/api/schema"))).toBe(true);
    expect(calledUrls.some((u) => u.includes("/api/presets"))).toBe(true);
    // Streaming and download URLs must NEVER include ?token=
    expect(api.logsUrl("j1")).not.toContain("token=");
    expect(api.traceUrl("r1")).not.toContain("token=");
    expect(api.requestsCsvUrl("r1")).not.toContain("token=");
    expect(api.jobRuntimeStreamUrl("j1")).not.toContain("token=");

    clearAuthToken();
    vi.unstubAllGlobals();
  });

  it("reconciles hidden replica_config_attn_dp to 1 when switching PDD from MoE to dense while preserving MoE-to-MoE attn_dp (G2-P1-12)", async () => {
    const validatedParams: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")).params as Record<string, unknown>;
        validatedParams.push(body);
        const model = String(body.replica_config_model_name ?? "");
        const isMoe = model.includes("MoE") || model.includes("Qwen3-30B-A3B");
        const valid = !(body.sys_arch === "pd-disaggregation" && !isMoe && Number(body.replica_config_attn_dp ?? 1) > 1);
        return new Response(
          JSON.stringify({
            valid,
            model_is_moe: isMoe,
            errors: valid ? [] : [{ code: "FIXED_TOPOLOGY", field: "replica_config_attn_dp", message: "Dense PDD requires Attention DP = 1." }],
            warnings: [],
            locks: body.sys_arch === "pd-disaggregation" && !isMoe
              ? { replica_config_attn_dp: { value: 1, reason: "Dense PDD requires Attention DP = 1." } }
              : {},
            profiling_files: [],
            cli_args: [],
            cli_command: "python -m frontier.main",
          }),
          { status: 200 },
        );
      }),
    );

    const schema: StudioSchemaResponse = {
      total_fields: 3,
      groups: [
        {
          id: "topology",
          title: "Topology",
          description: "",
          fields: ["sys_arch", "replica_config_model_name", "replica_config_attn_dp"],
        },
      ],
      fields: {
        sys_arch: {
          name: "sys_arch",
          label: "Architecture",
          cli_flag: "--sys_arch",
          type: "string",
          default: "pd-disaggregation",
          choices: ["co-location", "pd-disaggregation"],
          group: "topology",
          is_core: true,
        },
        replica_config_model_name: {
          name: "replica_config_model_name",
          label: "Model Name",
          cli_flag: "--replica_config_model_name",
          type: "string",
          default: "Phi-tiny-MoE-instruct",
          choices: null,
          group: "topology",
          is_core: true,
        },
        replica_config_attn_dp: {
          name: "replica_config_attn_dp",
          label: "Attention DP",
          cli_flag: "--replica_config_attn_dp",
          type: "integer",
          default: 1,
          choices: null,
          group: "topology",
          is_core: true,
        },
      },
    };
    const pddMoePreset = {
      id: "pdd/online/moe_dp",
      title: "PDD MoE DP2",
      category: "pdd",
      mode: "online",
      description: "",
      script_path: "pdd_moe.sh",
      params: {
        sys_arch: "pd-disaggregation",
        enable_parallel_clusters: false,
        replica_config_model_name: "Phi-tiny-MoE-instruct",
        replica_config_attn_dp: 2,
        replica_config_total_expert_num: 8,
      },
    };

    render(<ConfigStudioView schema={schema} presets={[pddMoePreset]} onJobLaunched={() => {}} />);
    await waitFor(() => {
      expect(validatedParams.at(-1)?.replica_config_attn_dp).toBe(2);
    });

    // Switch to another MoE model -> preserves attn_dp = 2
    fireEvent.change(screen.getByLabelText("Model Name"), {
      target: { value: "Qwen3-30B-A3B" },
    });
    await waitFor(() => {
      expect(validatedParams.at(-1)?.replica_config_model_name).toBe("Qwen3-30B-A3B");
      expect(validatedParams.at(-1)?.replica_config_attn_dp).toBe(2);
    });

    // Switch to dense model -> backend reports model_is_moe=false, ConfigStudioView reconciles attn_dp=1
    fireEvent.change(screen.getByLabelText("Model Name"), {
      target: { value: "meta-llama/Llama-2-7b-hf" },
    });
    await waitFor(() => {
      expect(validatedParams.at(-1)?.replica_config_model_name).toBe("meta-llama/Llama-2-7b-hf");
      expect(validatedParams.at(-1)?.replica_config_attn_dp).toBe(1);
    });
    // Copy CLI Cmd must be enabled only after reconciled validation is valid
    const copyBtn = screen.getByRole("button", { name: /Copy CLI Cmd/i });
    await waitFor(() => expect(copyBtn).toBeEnabled());
    vi.unstubAllGlobals();
  });

  it("uses monotonic after_seq cursor when reconnecting RunMonitorView SSE after server truncation (G2-P1-14)", async () => {
    vi.useFakeTimers();
    try {
      class SeqES {
        static instances: SeqES[] = [];
        onmessage: ((ev: MessageEvent) => void) | null = null;
        onerror: ((ev: Event) => void) | null = null;
        listeners: Record<string, Array<(ev: MessageEvent) => void>> = {};
        closed = false;
        constructor(public url: string) {
          SeqES.instances.push(this);
        }
        addEventListener(type: string, cb: (ev: MessageEvent) => void) {
          (this.listeners[type] ??= []).push(cb);
        }
        close() {
          this.closed = true;
        }
      }
      vi.stubGlobal("EventSource", SeqES);

      const jobs: JobRecord[] = [
        {
          job_id: "job_trunc",
          mode: "run",
          run_id: "run_trunc",
          status: "running",
          created_at: 1,
          started_at: 1,
          finished_at: null,
          duration_s: 1,
          exit_code: null,
          cli_command: "python -m frontier.main",
          log_lines: 5000,
        },
      ];

      const { container } = render(
        <RunMonitorView
          jobs={jobs}
          runs={[]}
          selectedJobId="job_trunc"
          onSelectJob={() => {}}
          onCancelJob={() => {}}
          onInspectRun={() => {}}
        />,
      );

      expect(SeqES.instances[0].url).toBe("/api/jobs/job_trunc/logs");
      act(() => {
        SeqES.instances[0].onmessage?.(
          new MessageEvent("message", { data: JSON.stringify({ seq: 5000, line: "line-5000" }) }),
        );
        SeqES.instances[0].onerror?.(new Event("error"));
      });
      act(() => {
        vi.advanceTimersByTime(600);
      });
      expect(SeqES.instances).toHaveLength(2);
      expect(SeqES.instances[1].url).toBe("/api/jobs/job_trunc/logs?after_seq=5000");
      act(() => {
        SeqES.instances[1].onmessage?.(
          new MessageEvent("message", { data: JSON.stringify({ seq: 5000, line: "dup-5000" }) }),
        );
        SeqES.instances[1].onmessage?.(
          new MessageEvent("message", { data: JSON.stringify({ seq: 5001, line: "line-5001" }) }),
        );
      });
      expect(container.querySelector("pre")?.textContent).toBe("line-5000\nline-5001");
    } finally {
      vi.useRealTimers();
      vi.unstubAllGlobals();
    }
  });

  it("keeps Copy CLI Cmd disabled when validation returns valid=false", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            valid: false,
            errors: [{ code: "BAD", field: "sys_arch", message: "Invalid" }],
            warnings: [],
            locks: {},
            profiling_files: [],
            cli_args: [],
            cli_command: "python -m frontier.main --bad",
          }),
          { status: 200 },
        ),
      ),
    );
    const schema: StudioSchemaResponse = {
      total_fields: 1,
      groups: [{ id: "architecture", title: "Arch", description: "", fields: ["sys_arch"] }],
      fields: {
        sys_arch: {
          name: "sys_arch",
          label: "Architecture",
          cli_flag: "--sys_arch",
          type: "string",
          default: "co-location",
          choices: ["co-location"],
          group: "architecture",
          is_core: true,
        },
      },
    };
    render(<ConfigStudioView schema={schema} presets={[]} onJobLaunched={() => {}} />);
    await waitFor(() => {
      expect(screen.getByText(/Invalid/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Copy CLI Cmd/i })).toBeDisabled();
    vi.unstubAllGlobals();
  });

  it("preserves PDD attn_dp=2 while incrementally typing a partial then full MoE model name (R2-P1-12)", async () => {
    const validatedParams: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")).params as Record<string, unknown>;
        validatedParams.push(body);
        const model = String(body.replica_config_model_name ?? "");
        const modelIsMoe: boolean | null =
          model === "Phi-tiny-MoE-instruct" || model === "Qwen3-30B-A3B"
            ? true
            : model === "meta-llama/Llama-2-7b-hf"
              ? false
              : null;
        return new Response(
          JSON.stringify({
            valid: true,
            model_is_moe: modelIsMoe,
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

    const schema: StudioSchemaResponse = {
      total_fields: 3,
      groups: [
        {
          id: "topology",
          title: "Topology",
          description: "",
          fields: ["sys_arch", "replica_config_model_name", "replica_config_attn_dp"],
        },
      ],
      fields: {
        sys_arch: {
          name: "sys_arch",
          label: "Architecture",
          cli_flag: "--sys_arch",
          type: "string",
          default: "pd-disaggregation",
          choices: ["co-location", "pd-disaggregation"],
          group: "topology",
          is_core: true,
        },
        replica_config_model_name: {
          name: "replica_config_model_name",
          label: "Model Name",
          cli_flag: "--replica_config_model_name",
          type: "string",
          default: "Phi-tiny-MoE-instruct",
          choices: null,
          group: "topology",
          is_core: true,
        },
        replica_config_attn_dp: {
          name: "replica_config_attn_dp",
          label: "Attention DP",
          cli_flag: "--replica_config_attn_dp",
          type: "integer",
          default: 1,
          choices: null,
          group: "topology",
          is_core: true,
        },
      },
    };
    const preset = {
      id: "pdd/online/moe_dp",
      title: "PDD MoE DP2",
      category: "pdd",
      mode: "online",
      description: "",
      script_path: "pdd_moe.sh",
      params: {
        sys_arch: "pd-disaggregation",
        enable_parallel_clusters: false,
        replica_config_model_name: "Phi-tiny-MoE-instruct",
        replica_config_attn_dp: 2,
        replica_config_total_expert_num: 8,
      },
    };

    render(<ConfigStudioView schema={schema} presets={[preset]} onJobLaunched={() => {}} />);
    await waitFor(() => {
      expect(validatedParams.at(-1)?.replica_config_attn_dp).toBe(2);
    });

    // Cycle 1: user clears Model Name to "" -> backend returns model_is_moe: null & MODEL_NAME_REQUIRED
    fireEvent.change(screen.getByLabelText("Model Name"), {
      target: { value: "" },
    });
    await waitFor(() => {
      expect(validatedParams.at(-1)?.replica_config_model_name).toBe("");
    });
    expect(validatedParams.at(-1)?.replica_config_attn_dp).toBe(2);
    expect(screen.getByLabelText("Attention DP")).toBeEnabled();

    // Cycle 2: user types a partial MoE model name -> backend returns model_is_moe: null
    fireEvent.change(screen.getByLabelText("Model Name"), {
      target: { value: "Qwen3-30B-A3B-ti" },
    });
    await waitFor(() => {
      expect(validatedParams.at(-1)?.replica_config_model_name).toBe("Qwen3-30B-A3B-ti");
    });
    expect(validatedParams.at(-1)?.replica_config_attn_dp).toBe(2);
    expect(screen.getByLabelText("Attention DP")).toBeEnabled();

    // Cycle 3: user completes the full MoE model name -> attn_dp is still 2!
    fireEvent.change(screen.getByLabelText("Model Name"), {
      target: { value: "Qwen3-30B-A3B" },
    });
    await waitFor(() => {
      expect(validatedParams.at(-1)?.replica_config_model_name).toBe("Qwen3-30B-A3B");
      expect(validatedParams.at(-1)?.replica_config_attn_dp).toBe(2);
    });
    vi.unstubAllGlobals();
  });

  it("keeps log gap banner visible across 2,000+ replayed lines and deduplicates stale/overlapping gaps (R3-P1-6 / R4-P1-5)", async () => {
    vi.useFakeTimers();
    class GapES {
      static instances: GapES[] = [];
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: Event) => void) | null = null;
      listeners: Record<string, Array<(ev: MessageEvent) => void>> = {};
      constructor(public url: string) {
        GapES.instances.push(this);
      }
      addEventListener(type: string, cb: (ev: MessageEvent) => void) {
        (this.listeners[type] ??= []).push(cb);
      }
      emit(type: string, data: unknown) {
        const ev = new MessageEvent(type, { data: JSON.stringify(data) });
        for (const cb of this.listeners[type] ?? []) cb(ev);
      }
      close() {}
    }
    vi.stubGlobal("EventSource", GapES);

    const jobs: JobRecord[] = [
      {
        job_id: "job_gap",
        mode: "run",
        run_id: "run_gap",
        status: "running",
        created_at: 1,
        started_at: 1,
        finished_at: null,
        duration_s: 1,
        exit_code: null,
        cli_command: "python -m frontier.main",
        log_lines: 4000,
      },
      {
        job_id: "job_other",
        mode: "run",
        run_id: "run_other",
        status: "running",
        created_at: 2,
        started_at: 2,
        finished_at: null,
        duration_s: 1,
        exit_code: null,
        cli_command: "python -m frontier.main",
        log_lines: 10,
      },
    ];

    const { container, rerender } = render(
      <RunMonitorView
        jobs={jobs}
        runs={[]}
        selectedJobId="job_gap"
        onSelectJob={() => {}}
        onCancelJob={() => {}}
        onInspectRun={() => {}}
      />,
    );

    const es = GapES.instances[0];
    act(() => {
      es.emit("gap", { dropped_from: 11, dropped_to: 1001, dropped_count: 991 });
      // Deliver 2,000 log lines (> 1,500 logLines slice limit)
      for (let seq = 1002; seq <= 3001; seq += 1) {
        es.onmessage?.(
          new MessageEvent("message", { data: JSON.stringify({ seq, line: `line-${seq}` }) }),
        );
      }
    });

    // Dedicated banner remains visible even after 2,000 lines evict earlier lines from <pre>
    expect(screen.getByRole("status")).toHaveTextContent(
      "[frontier-ui] Log gap: skipped 991 truncated lines (seq 11..1001)",
    );
    const preText = container.querySelector("pre")?.textContent ?? "";
    expect(preText).toContain("line-3001");
    expect(preText).not.toContain("line-1002");

    // Stale duplicate gap (dropped_to <= lastSeq=3001) is ignored; partial overlap trims to 3002..3010
    act(() => {
      es.emit("gap", { dropped_from: 11, dropped_to: 1001, dropped_count: 991 });
      es.emit("gap", { dropped_from: 2990, dropped_to: 3010, dropped_count: 21 });
    });
    expect(screen.getByRole("status")).toHaveTextContent(
      "[frontier-ui] Log gap: skipped 1000 truncated lines (seq 11..3010)",
    );

    // Reconnect advances after_seq to 3010
    act(() => {
      es.onerror?.(new Event("error"));
      vi.advanceTimersByTime(600);
    });
    expect(GapES.instances.length).toBeGreaterThanOrEqual(2);
    expect(GapES.instances[1].url).toContain("after_seq=3010");

    // Switching jobs clears the gap banner
    rerender(
      <RunMonitorView
        jobs={jobs}
        runs={[]}
        selectedJobId="job_other"
        onSelectJob={() => {}}
        onCancelJob={() => {}}
        onInspectRun={() => {}}
      />,
    );
    expect(screen.queryByRole("status")).not.toBeInTheDocument();

    vi.useRealTimers();
    vi.unstubAllGlobals();
  });
});

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Check, CheckCircle2, Copy, FlaskConical, Play, SlidersHorizontal, XCircle } from "lucide-react";
import { EmptyState, StatusBadge } from "@frontier/ui-shared";
import { api } from "../api/client";
import type {
  PresetEntry,
  SchemaFieldMeta,
  StudioSchemaResponse,
  ValidationResponse,
} from "../api/client";
import { TopologyPreview } from "../components/TopologyPreview";
import { GuardBanner } from "../components/GuardBanner";
import { AdvancedDrawer, advancedFields } from "../components/AdvancedDrawer";
import { af, changeTopology, fixedFields, visibleField } from "../topology";
import { algorithms, predictorOwner, selectPredictor } from "../computePredictor";

export interface ConfigStudioViewProps {
  schema: StudioSchemaResponse | null;
  presets: PresetEntry[];
  onJobLaunched: (jobId: string) => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  "co-location": "Co-location (Monolithic)",
  pdd: "PDD (Sequential)",
  "pd-af-disagg": "PD-AF Disaggregation",
};

export const ConfigStudioView: React.FC<ConfigStudioViewProps> = ({
  schema,
  presets,
  onJobLaunched,
}) => {
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [params, setParams] = useState<Record<string, unknown>>({
    sys_arch: "co-location",
    simulation_mode: "online",
    cc_backend_config_type: "analytical",
    replica_config_model_name: "Phi-tiny-MoE-instruct",
    replica_config_device: "a100",
    cluster_config_num_replicas: 1,
    replica_config_attn_tensor_parallel_size: 4,
    replica_config_moe_tensor_parallel_size: 2,
    replica_config_moe_expert_parallel_size: 2,
    replica_config_num_pipeline_stages: 1,
    replica_config_total_expert_num: 8,
    replica_config_router_topk: 2,
    replica_scheduler_config_type: "vllm_v1",
    decode_cuda_graph_mode: "full_decode_only",
    vllm_v1_scheduler_config_enable_chunked_prefill: true,
    vllm_v1_scheduler_config_max_tokens_in_batch: 1024,
    vllm_v1_scheduler_config_long_prefill_token_threshold: 64,
    request_generator_config_type: "synthetic",
    synthetic_request_generator_config_num_requests: 8,
    fixed_request_length_generator_config_prefill_tokens: 256,
    fixed_request_length_generator_config_decode_tokens: 64,
    poisson_request_interval_generator_config_qps: 1.0,
    random_forrest_execution_time_predictor_config_enable_dummy_mode: true,
    random_forrest_execution_time_predictor_config_dummy_execution_time_ms: 1.0,
    metrics_config_run_id: "studio_run",
  });
  const [validation, setValidation] = useState<ValidationResponse | null>(null);
  const [paramsRevision, setParamsRevision] = useState<number>(0);
  const [validatedRevision, setValidatedRevision] = useState<number>(-1);
  const [validationError, setValidationError] = useState<string | null>(null);
  const paramsRevisionRef = useRef<number>(0);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);

  // Seed default preset on initial load
  useEffect(() => {
    if (presets.length > 0 && !selectedPresetId) {
      const def =
        presets.find((p) => p.id === "co-location/online/moe_model_basic_online") ?? presets[0];
      setSelectedPresetId(def.id);
      setParams({ ...def.params });
    }
  }, [presets, selectedPresetId]);

  // Debounced live validation against release_guards.py & profiling CSVs (tracked per params revision, P1-15)
  useEffect(() => {
    let alive = true;
    const rev = ++paramsRevisionRef.current;
    setParamsRevision(rev);
    setValidationError(null);
    const timer = setTimeout(() => {
      api
        .validateConfig(params)
        .then((res) => {
          if (alive && rev === paramsRevisionRef.current) {
            setValidation(res);
            setValidatedRevision(rev);
            setValidationError(null);
          }
        })
        .catch((err) => {
          if (alive && rev === paramsRevisionRef.current) {
            setValidation(null);
            setValidatedRevision(-1);
            setValidationError(err instanceof Error ? err.message : String(err));
          }
        });
    }, 180);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [params]);

  const isValidationCurrent = validation !== null && validatedRevision === paramsRevision && !validationError;
  const activeValidation = isValidationCurrent ? validation : null;
  const validationPending = !isValidationCurrent && !validationError;

  // Reconcile fixed topology fields (e.g. dense PDD requires replica_config_attn_dp=1)
  // ONLY when backend validation explicitly resolves model_is_moe to a boolean AND the
  // active model input is not blank (never while clearing or mid-typing a model name).
  useEffect(() => {
    if (!isValidationCurrent || typeof validation?.model_is_moe !== "boolean") return;
    if (
      typeof params.replica_config_model_name === "string" &&
      params.replica_config_model_name.trim() === ""
    ) {
      return;
    }
    const resolvedMoe = validation.model_is_moe;
    const required = fixedFields(params.sys_arch, resolvedMoe);
    const needsReconcile = Object.entries(required).some(([k, v]) => params[k] !== v);
    if (!needsReconcile) return;
    setParams((prev) => {
      const nextRequired = fixedFields(prev.sys_arch, resolvedMoe);
      const changed = Object.entries(nextRequired).some(([k, v]) => prev[k] !== v);
      return changed ? { ...prev, ...nextRequired } : prev;
    });
  }, [isValidationCurrent, validation?.model_is_moe, params]);

  const inferredMoe =
    Number(
      params.cluster_config_prefill_replica_config_total_expert_num ??
        params.cluster_config_decode_replica_config_total_expert_num ??
        params.cluster_config_decode_ffn_replica_config_total_expert_num ??
        params.replica_config_total_expert_num ??
        1,
    ) > 1;
  const moe =
    typeof validation?.model_is_moe === "boolean"
      ? validation.model_is_moe
      : inferredMoe || Number(params.replica_config_attn_dp ?? 1) > 1;
  // Do not lock dense PDD attn_dp while model_is_moe is unresolved (null).
  const fixed = fixedFields(
    params.sys_arch,
    validation?.model_is_moe === false ? false : true,
  );
  const advancedCount = useMemo(
    () => (schema ? advancedFields(schema.fields, params, moe).length : 0),
    [schema, params, moe],
  );

  const groupedPresets = useMemo(() => {
    const map = new Map<string, PresetEntry[]>();
    for (const p of presets) {
      if (!map.has(p.category)) map.set(p.category, []);
      map.get(p.category)!.push(p);
    }
    return Array.from(map.entries());
  }, [presets]);

  const handleSelectPreset = (preset: PresetEntry) => {
    setValidation(null);
    setSelectedPresetId(preset.id);
    setParams({ ...preset.params });
    setLaunchError(null);
  };

  const handleFieldChange = (name: string, value: unknown) => {
    if (name === "sys_arch" || name === "replica_config_model_name") setValidation(null);
    const simMode = params.simulation_mode ?? schema?.fields.simulation_mode?.default ?? "online";
    const afDefaults = name === "sys_arch" && value === af ? presets.find((p) =>
      p.params.sys_arch === af && p.mode === simMode && !p.params.use_cuda_graph &&
      (Number(p.params.cluster_config_prefill_replica_config_total_expert_num) > 1) === moe
    )?.params : undefined;
    setParams((prev) => changeTopology(prev, name, value, moe, afDefaults));
  };

  const handleCopyCli = async () => {
    if (!activeValidation?.cli_command) return;
    try {
      await navigator.clipboard.writeText(activeValidation.cli_command);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard fallback ignored in non-secure test contexts
    }
  };

  const requestGeneratorType = String(
    params.request_generator_config_type ||
      schema?.fields.request_generator_config_type?.default ||
      "synthetic",
  )
    .trim()
    .toLowerCase();
  const dummyCheckDisabledReason =
    requestGeneratorType !== "synthetic"
      ? requestGeneratorType === "trace_replay"
        ? "Dummy Check is disabled for trace_replay workloads because trace replay cannot be capped to a bounded 2-request synthetic smoke check. Use Run Sim instead."
        : `Dummy Check requires synthetic requests and is disabled for ${requestGeneratorType} workloads. Use Run Sim instead.`
      : null;

  const handleLaunch = async (mode: "run" | "dummy_check") => {
    if (mode === "dummy_check" && dummyCheckDisabledReason) return;
    setSubmitting(true);
    setLaunchError(null);
    try {
      const job = await api.launchRun(params, mode);
      onJobLaunched(job.job_id);
    } catch (err) {
      setLaunchError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  if (!schema) {
    return <EmptyState title="Loading Frontier flat_dataclass schema..." />;
  }

  const predictorKey = "execution_time_predictor_config_type";
  const predictor = String(params[predictorKey] ?? schema.fields[predictorKey]?.default);
  const dummy = params[`${predictor}_execution_time_predictor_config_enable_dummy_mode`] === true;
  const mode = predictor === "roofline" ? "roofline" : dummy ? "dummy" : "learned";

  const renderFieldInput = (meta: SchemaFieldMeta) => {
    const lock = validation?.locks[meta.name];
    const shared = meta.name.replace(/^cluster_config_.*?_replica_config_/, "replica_config_");
    const value = fixed[meta.name] ?? lock?.value ?? params[meta.name] ?? meta.default ??
      params[shared] ?? schema.fields[shared]?.default;
    const isLocked = meta.name in fixed || Boolean(lock);

    if (meta.name === predictorKey) {
      return (
        <>
          <select
            className="fr-select"
            aria-label="Compute Predictor"
            value={mode}
            onChange={(e) => {
              const next = e.target.value;
              const trained = predictor === "roofline" ? String(meta.default) : predictor;
              setParams(selectPredictor(params, next === "roofline" ? next : trained, next === "dummy"));
            }}
          >
            <option value="roofline">Roofline</option>
            <option value="learned">Learned</option>
            <option value="dummy">Dummy</option>
          </select>
          {mode === "learned" && (
            <select
              className="fr-select"
              aria-label="Regression model"
              value={predictor}
              onChange={(e) => setParams(selectPredictor(params, e.target.value, false))}
            >
              {Object.entries(algorithms).map(([key, label]) => (
                <option key={key} value={key}>{label}</option>
              ))}
            </select>
          )}
          <small style={{ color: "var(--fr-text-muted)" }}>
            {mode === "roofline" && "Uses peak compute rates and memory bandwidth."}
            {mode === "learned" && "Predicts operator time from measured profiles."}
            {mode === "dummy" && "Uses fixed timing for smoke tests."}
          </small>
        </>
      );
    }

    if (meta.type === "boolean") {
      return (
        <label
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 8,
            fontSize: 12.5,
            cursor: isLocked ? "not-allowed" : "pointer",
          }}
        >
          <input
            aria-label={meta.label}
            type="checkbox"
            checked={Boolean(value)}
            disabled={isLocked}
            onChange={(e) => handleFieldChange(meta.name, e.target.checked)}
          />
          <span>{isLocked ? `Locked (${String(value)})` : Boolean(value) ? "Enabled" : "Disabled"}</span>
        </label>
      );
    }

    if (meta.choices && meta.choices.length > 0) {
      const strVal = String(value ?? "");
      const hasMatch = meta.choices.some((c) => String(c) === strVal);
      return (
        <select
          className="fr-select"
          aria-label={meta.label}
          value={strVal}
          disabled={isLocked}
          onChange={(e) => handleFieldChange(meta.name, e.target.value)}
          style={{ width: "100%" }}
        >
          {!hasMatch && strVal !== "" && (
            <option value={strVal}>{strVal} (custom)</option>
          )}
          {meta.choices.map((c) => (
            <option key={String(c)} value={String(c)}>
              {String(c)}
            </option>
          ))}
        </select>
      );
    }

    return (
      <input
        aria-label={meta.label}
        type={meta.type === "integer" || meta.type === "number" ? "number" : "text"}
        className="fr-input"
        style={{ width: "100%" }}
        disabled={isLocked}
        value={value === null || value === undefined ? "" : String(value)}
        step={meta.type === "number" ? "any" : 1}
        onChange={(e) => {
          const raw = e.target.value;
          if (meta.type === "integer" || meta.type === "number") {
            if (raw === "") {
              handleFieldChange(meta.name, "");
              return;
            }
            const parsed = meta.type === "integer" ? parseInt(raw, 10) : parseFloat(raw);
            if (Number.isFinite(parsed)) handleFieldChange(meta.name, parsed);
            return;
          }
          handleFieldChange(meta.name, raw);
        }}
      />
    );
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Action bar */}
      <div
        className="fr-card"
        style={{
          padding: "10px 14px",
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 10,
          }}
        >
          <div style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <StatusBadge label={`${schema.total_fields} flat_dataclass fields`} tone="info" />
            <StatusBadge label={`${presets.length} official presets`} tone="neutral" />
          </div>
          <div style={{ display: "inline-flex", gap: 8, flexWrap: "wrap" }}>
            <button type="button" className="fr-btn" onClick={() => setDrawerOpen(true)}>
              <SlidersHorizontal size={14} />
              Advanced Overrides ({advancedCount})
            </button>
            <button
              type="button"
              className="fr-btn"
              disabled={!isValidationCurrent || !activeValidation?.valid || !activeValidation?.cli_command}
              title={
                validationError
                  ? `Validation failed: ${validationError}`
                  : validationPending
                    ? "Waiting for latest configuration validation..."
                    : activeValidation?.valid === false
                      ? "Resolve configuration guard errors before copying CLI command"
                      : "Copy validated Frontier CLI command"
              }
              onClick={handleCopyCli}
            >
              {copied ? <Check size={14} /> : <Copy size={14} />}
              {copied ? "Copied CLI!" : "Copy CLI Cmd"}
            </button>
            <button
              type="button"
              className="fr-btn fr-btn-warning"
              disabled={
                submitting ||
                !isValidationCurrent ||
                activeValidation?.valid === false ||
                Boolean(dummyCheckDisabledReason)
              }
              title={dummyCheckDisabledReason ?? "Runs a short check with fixed timing, regardless of the selected predictor."}
              onClick={() => handleLaunch("dummy_check")}
            >
              <FlaskConical size={14} />
              Dummy Check
            </button>
            <button
              type="button"
              className="fr-btn fr-btn-success"
              disabled={submitting || !isValidationCurrent || activeValidation?.valid === false}
              onClick={() => handleLaunch("run")}
            >
              <Play size={14} />
              Run Sim
            </button>
          </div>
        </div>
        {dummyCheckDisabledReason && (
          <div role="note" style={{ fontSize: 12, color: "var(--fr-text-muted)" }}>
            {dummyCheckDisabledReason}
          </div>
        )}
      </div>

      {launchError && <EmptyState title="Launch failed" description={launchError} tone="error" />}
      {validationError && (
        <EmptyState
          title="Configuration validation failed"
          description={validationError}
          tone="error"
        />
      )}

      {/* 3-column Studio Layout */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "240px minmax(0, 1fr) 360px",
          gap: 14,
          alignItems: "start",
        }}
      >
        {/* Left: Official Presets Sidebar */}
        <aside className="fr-card" style={{ padding: "12px 10px", maxHeight: "78vh", overflowY: "auto" }}>
          <div style={{ fontSize: 12.5, fontWeight: 700, padding: "0 6px 8px", borderBottom: "1px solid var(--fr-border)" }}>
            Official Presets (examples/)
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 10 }}>
            {groupedPresets.map(([cat, list]) => (
              <div key={cat}>
                <div
                  style={{
                    fontSize: 11,
                    fontWeight: 700,
                    textTransform: "uppercase",
                    color: "var(--fr-text-muted)",
                    padding: "0 6px 4px",
                  }}
                >
                  {CATEGORY_LABELS[cat] ?? cat}
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  {list.map((p) => {
                    const active = p.id === selectedPresetId;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => handleSelectPreset(p)}
                        style={{
                          textAlign: "left",
                          padding: "6px 8px",
                          borderRadius: 6,
                          border: "none",
                          cursor: "pointer",
                          fontSize: 12,
                          fontWeight: active ? 600 : 400,
                          backgroundColor: active ? "var(--fr-surface-selected)" : "transparent",
                          color: active ? "var(--fr-accent)" : "var(--fr-text-secondary)",
                        }}
                        title={p.script_path}
                      >
                        <div>{p.title}</div>
                        <div className="fr-mono" style={{ fontSize: 10.5, opacity: 0.7 }}>
                          {p.mode}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </aside>

        {/* Center: Schema-Driven 5-Group Config Form */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12, minWidth: 0 }}>
          <GuardBanner validation={validation} />

          {schema.groups.map((group) => (
            <section key={group.id} className="fr-card" style={{ padding: "14px 16px" }}>
              <h3 style={{ margin: "0 0 2px", fontSize: 13.5, fontWeight: 700 }}>{group.title}</h3>
              <p style={{ margin: "0 0 12px", fontSize: 12, color: "var(--fr-text-muted)" }}>
                {group.description}
              </p>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
                  gap: "10px 14px",
                }}
              >
                {group.fields.map((fname) => {
                  const meta = schema.fields[fname];
                  if (!meta || !visibleField(fname, params.sys_arch, moe)) return null;
                  const roleStart = fname.endsWith("_cluster_num_replicas");
                  const owner = predictorOwner(fname);
                  if (owner && (mode !== "dummy" || owner !== predictor || fname.endsWith("_enable_dummy_mode"))) {
                    return null;
                  }
                  const hasErr = validation?.errors.some((e) => e.field === fname);
                  return (
                    <div key={fname} style={{
                      display: "flex", flexDirection: "column", gap: 4,
                      gridColumnStart: roleStart ? 1 : undefined,
                    }}>
                      <label
                        style={{
                          fontSize: 12,
                          fontWeight: 600,
                          color: hasErr ? "var(--fr-danger)" : "var(--fr-text-secondary)",
                        }}
                        title={meta.cli_flag}
                      >
                        {meta.label}
                        {fname in fixed && meta.type !== "boolean" && (
                          <small title={validation?.locks[fname]?.reason}> · Locked</small>
                        )}
                      </label>
                      {renderFieldInput(meta)}
                    </div>
                  );
                })}
              </div>
            </section>
          ))}
        </div>

        {/* Right: Topology Preview, Profiling CSV Check & CLI Preview */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <TopologyPreview params={params} />

          <section className="fr-card" style={{ padding: "12px 14px" }}>
            <h3 style={{ margin: "0 0 8px", fontSize: 13.5, fontWeight: 700 }}>
              Profiling Input Auto-Resolution
            </h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12 }}>
              {(validation?.profiling_files ?? []).map((pf, idx) => (
                <div
                  key={`${pf.path}-${idx}`}
                  style={{ display: "flex", alignItems: "flex-start", gap: 6 }}
                >
                  {pf.exists ? (
                    <CheckCircle2 size={14} style={{ color: "var(--fr-success)", flexShrink: 0, marginTop: 2 }} />
                  ) : (
                    <XCircle size={14} style={{ color: "var(--fr-warning)", flexShrink: 0, marginTop: 2 }} />
                  )}
                  <div style={{ minWidth: 0 }}>
                    <div className="fr-mono" style={{ wordBreak: "break-all", fontSize: 11.5 }}>
                      {pf.path}
                    </div>
                    <div style={{ color: "var(--fr-text-muted)", fontSize: 11 }}>{pf.note}</div>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="fr-card" style={{ padding: "12px 14px" }}>
            <h3 style={{ margin: "0 0 6px", fontSize: 13.5, fontWeight: 700 }}>
              Generated CLI Command
            </h3>
            <pre
              className="fr-mono"
              style={{
                margin: 0,
                padding: 10,
                borderRadius: 6,
                backgroundColor: "var(--fr-surface-subtle)",
                fontSize: 11,
                whiteSpace: "pre-wrap",
                wordBreak: "break-all",
                maxHeight: 220,
                overflowY: "auto",
              }}
            >
              {activeValidation?.cli_command || (validationPending ? "Validating configuration..." : "python -m frontier.main ...")}
            </pre>
          </section>
        </div>
      </div>

      {drawerOpen && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            backgroundColor: "rgba(15, 23, 42, 0.35)",
            zIndex: 50,
            display: "flex",
            justifyContent: "flex-end",
            padding: 16,
          }}
        >
          <AdvancedDrawer
            open
            moe={moe}
            fields={schema.fields}
            params={params}
            onChange={handleFieldChange}
            onClose={() => setDrawerOpen(false)}
          />
        </div>
      )}
    </div>
  );
};

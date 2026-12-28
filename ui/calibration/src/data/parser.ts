import type {
  CalibrationDataset,
  CaseGroup,
  ErrorBand,
  ExcludedCell,
  ModePoolEntry,
  NormalizedCell,
  RawCoverageGap,
  RawGatedMetric,
  RawPublishedCell,
  RawPublishedReadings,
  RawScenarioCase,
  RawScenarioMatrix,
} from "./types";

export const GATE_THRESHOLD = 0.1;
export const WARN_THRESHOLD = 0.05;
const ALLOWED_VERDICTS = new Set(["PASS", "FAIL", "INSUFFICIENT_EVIDENCE"]);

export function classifyErrorBand(relErr: number | null): ErrorBand {
  if (typeof relErr !== "number" || !Number.isFinite(relErr)) return "none";
  if (relErr > GATE_THRESHOLD) return "crimson";
  if (relErr >= WARN_THRESHOLD) return "amber";
  return "green";
}

export function formatPct(relErr: number | null, digits = 2): string {
  if (typeof relErr !== "number" || !Number.isFinite(relErr)) return "—";
  return `${(relErr * 100).toFixed(digits)}%`;
}

function splitCellId(cellId: string): { caseId: string; cellLabel: string } {
  const idx = cellId.indexOf("/");
  if (idx === -1) return { caseId: cellId, cellLabel: cellId };
  return { caseId: cellId.slice(0, idx), cellLabel: cellId.slice(idx + 1) };
}

function inferArchFromCaseId(caseId: string): string {
  if (caseId.includes("pdd")) return "pd-disaggregation";
  if (caseId.includes("pdaf")) return "pd-af-disaggregation";
  return "co-location";
}

function maxNullable(values: Array<number | null | undefined>): number | null {
  let maxVal: number | null = null;
  for (const v of values) {
    if (typeof v === "number" && !Number.isNaN(v)) {
      if (maxVal === null || v > maxVal) maxVal = v;
    }
  }
  return maxVal;
}

function asString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function asFiniteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === "string");
}

function asFiniteNumberMap(value: unknown): Record<string, number> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (typeof v === "number" && Number.isFinite(v)) {
      out[k] = v;
    }
  }
  return out;
}

function asNestedFiniteNumberMap(value: unknown): Record<string, Record<string, number>> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, Record<string, number>> = {};
  for (const [outerKey, inner] of Object.entries(value as Record<string, unknown>)) {
    if (inner && typeof inner === "object" && !Array.isArray(inner)) {
      out[outerKey] = asFiniteNumberMap(inner);
    }
  }
  return out;
}

function normalizeCoverageGaps(value: unknown): RawCoverageGap[] {
  if (!Array.isArray(value)) return [];
  const gaps: RawCoverageGap[] = [];
  for (const item of value) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const rawGap = item as Record<string, unknown>;
    gaps.push({
      run: asString(rawGap.run, "unknown"),
      model: asString(rawGap.model, "unknown"),
      kinds: asStringArray(rawGap.kinds),
      formal_batches_out_of_range: asFiniteNumber(rawGap.formal_batches_out_of_range) ?? 0,
      formal_batches_sparse: asFiniteNumber(rawGap.formal_batches_sparse) ?? 0,
      formal_time_ms_out_of_range: asFiniteNumber(rawGap.formal_time_ms_out_of_range) ?? 0,
      formal_time_ms_sparse: asFiniteNumber(rawGap.formal_time_ms_sparse) ?? 0,
    });
  }
  return gaps;
}

function normalizeArtifactRef(value: unknown): { path: string; sha256: string } | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const obj = value as Record<string, unknown>;
  const sha = asString(obj.sha256);
  const pathVal = asString(obj.path);
  if (!sha && !pathVal) return undefined;
  return { path: pathVal, sha256: sha };
}

function normalizeCaseMeta(rawCase: RawScenarioCase | undefined): RawScenarioCase | undefined {
  if (!rawCase || typeof rawCase !== "object" || Array.isArray(rawCase)) return undefined;
  const model =
    rawCase.model && typeof rawCase.model === "object" && !Array.isArray(rawCase.model)
      ? {
          ...rawCase.model,
          name: asString(rawCase.model.name) || undefined,
          frontier_model_name: asString(rawCase.model.frontier_model_name) || undefined,
          config: asString(rawCase.model.config) || undefined,
          config_sha256: asString(rawCase.model.config_sha256) || undefined,
          dtype: asString(rawCase.model.dtype) || undefined,
        }
      : undefined;
  return {
    ...rawCase,
    architecture: asString(rawCase.architecture),
    devices: asString(rawCase.devices) || undefined,
    measurement_families: asString(rawCase.measurement_families) || undefined,
    model,
    manifest: normalizeArtifactRef(rawCase.manifest),
    engine_config: normalizeArtifactRef(rawCase.engine_config),
    frontier_settings: normalizeArtifactRef(rawCase.frontier_settings),
  };
}

function normalizeCell(
  raw: RawPublishedCell,
  casesMap: Record<string, RawScenarioCase>,
): NormalizedCell {
  const { caseId, cellLabel } = splitCellId(raw.cell_id);
  const caseMeta = normalizeCaseMeta(casesMap[caseId]);
  const rawGated =
    raw.gated && typeof raw.gated === "object" && !Array.isArray(raw.gated) ? raw.gated : {};
  const gated: Record<string, RawGatedMetric> = {};
  for (const [metric, entry] of Object.entries(rawGated)) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
    const relErr = asFiniteNumber(entry.relative_error);
    if (relErr === null) continue;
    const pairsN = asFiniteNumber(entry.pairs_n);
    const requestsN = asFiniteNumber(entry.requests_n);
    gated[metric] = {
      relative_error: relErr,
      status: asString(entry.status, "FAIL"),
      ...(pairsN !== null ? { pairs_n: pairsN } : {}),
      ...(requestsN !== null ? { requests_n: requestsN } : {}),
    };
  }

  let ttftErr: number | null = gated.ttft_ms?.relative_error ?? null;
  let tpotErr: number | null = gated.tpot_ms?.relative_error ?? null;
  const e2eErr: number | null = gated.request_e2e_time_ms?.relative_error ?? null;
  const rpsErr: number | null = gated.request_throughput_rps?.relative_error ?? null;
  const tpsErr: number | null = gated.token_throughput_tps?.relative_error ?? null;

  let dpPp: NormalizedCell["dpPp"];
  if (raw.gate === "dp_pp_pairs") {
    const modePools: ModePoolEntry[] = [];
    const ttftPools: number[] = [];
    const tpotPools: number[] = [];

    for (const [key, entry] of Object.entries(gated)) {
      const dotIdx = key.indexOf(".");
      const mode = dotIdx >= 0 ? key.slice(0, dotIdx) : "unknown";
      const metric = dotIdx >= 0 ? key.slice(dotIdx + 1) : key;
      modePools.push({
        key,
        mode,
        metric,
        relativeError: entry.relative_error,
        status: entry.status,
        pairsN: asFiniteNumber(entry.pairs_n),
        requestsN: asFiniteNumber(entry.requests_n),
      });
      if (metric === "ttft_ms") ttftPools.push(entry.relative_error);
      if (metric === "tpot_ms") tpotPools.push(entry.relative_error);
    }
    modePools.sort((a, b) => a.key.localeCompare(b.key));
    ttftErr = maxNullable(ttftPools);
    tpotErr = maxNullable(tpotPools);

    const missingRefModes = asStringArray(raw.reference_modes_without_gated_pairs);
    dpPp = {
      modeOutcome: asString(raw.mode_outcome, "unknown"),
      modePools,
      windowsPerRun: asNestedFiniteNumberMap(raw.windows_per_run),
      vllmWindowShare: asFiniteNumberMap(raw.vllm_window_share),
      referenceModes: asStringArray(raw.reference_modes),
      referenceModesWithoutGatedPairs: missingRefModes,
      hasUngatedReferenceModes: missingRefModes.length > 0,
      cellMetricsReported: asFiniteNumberMap(raw.cell_metrics_reported),
    };
  }

  let peakError: number | null = null;
  let peakMetric: string | null = null;
  for (const [metric, entry] of Object.entries(gated)) {
    if (typeof entry?.relative_error === "number" && !Number.isNaN(entry.relative_error)) {
      if (peakError === null || entry.relative_error > peakError) {
        peakError = entry.relative_error;
        peakMetric = metric;
      }
    }
  }

  return {
    cellId: raw.cell_id,
    caseId,
    cellLabel,
    architecture: asString(caseMeta?.architecture) || inferArchFromCaseId(caseId),
    modelName:
      asString(caseMeta?.model?.frontier_model_name) || asString(caseMeta?.model?.name) || caseId,
    devices: asString(caseMeta?.devices, "Unknown"),
    vllmTopology: asString(caseMeta?.parallel?.vllm_topology),
    gate: asString(raw.gate),
    routingStatus: asString(raw.routing_status, "NOT_APPLICABLE"),
    coverageClass: asString(raw.coverage?.class, "in_profile"),
    coverageGaps: normalizeCoverageGaps(raw.coverage?.gaps),
    coverageSource: asString(raw.coverage?.source),
    checkedRuns: asStringArray(raw.coverage?.checked_runs),
    verdict: raw.verdict,
    gated,
    ttftErr,
    tpotErr,
    e2eErr,
    rpsErr,
    tpsErr,
    peakError,
    peakMetric,
    ttftS33: raw.ttft_s33,
    dpPp,
    requestIdGaps: raw.request_id_gaps ?? {},
    tokenCountMismatches: raw.token_count_mismatches ?? {},
    caseMeta,
  };
}

export function parseCalibrationDataset(
  readings: RawPublishedReadings,
  matrix?: RawScenarioMatrix,
): CalibrationDataset {
  if (!readings || typeof readings !== "object" || Array.isArray(readings) || !Array.isArray(readings.cells)) {
    throw new Error("Invalid published_readings JSON: expected top-level `cells` array.");
  }

  const seenCellIds = new Set<string>();
  for (const raw of readings.cells) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new Error("Invalid published_readings JSON: each entry in `cells` must be an object.");
    }
    if (typeof raw.cell_id !== "string" || !raw.cell_id.trim()) {
      throw new Error("Invalid published_readings JSON: each cell must have a non-empty string `cell_id`.");
    }
    if (seenCellIds.has(raw.cell_id)) {
      throw new Error(`Invalid published_readings JSON: duplicate cell_id '${raw.cell_id}'.`);
    }
    seenCellIds.add(raw.cell_id);
    if (typeof raw.verdict !== "string" || !ALLOWED_VERDICTS.has(raw.verdict)) {
      throw new Error(
        `Invalid published_readings JSON: cell '${raw.cell_id}' has invalid verdict (expected PASS, FAIL, or INSUFFICIENT_EVIDENCE).`,
      );
    }
  }

  const casesMap =
    matrix?.cases && typeof matrix.cases === "object" && !Array.isArray(matrix.cases)
      ? matrix.cases
      : {};
  const cells = readings.cells.map((raw) => normalizeCell(raw, casesMap));

  const excludedCells: ExcludedCell[] = (Array.isArray(matrix?.cells) ? matrix.cells : [])
    .filter((c) => Boolean(c) && typeof c === "object" && c.status !== "claimed")
    .map((c) => ({
      cellId: asString(c.cell_id),
      caseId: asString(c.case_id),
      cellLabel: asString(c.cell),
      reason: asString(c.reason, "Excluded from claimed gate matrix."),
    }));

  // Group cells by caseId preserving original appearance order
  const groupOrder: string[] = [];
  const groupRows = new Map<string, NormalizedCell[]>();
  for (const cell of cells) {
    if (!groupRows.has(cell.caseId)) {
      groupOrder.push(cell.caseId);
      groupRows.set(cell.caseId, []);
    }
    groupRows.get(cell.caseId)!.push(cell);
  }

  const cases: CaseGroup[] = groupOrder.map((caseId) => {
    const rows = groupRows.get(caseId)!;
    const first = rows[0];
    return {
      id: caseId,
      caseId,
      architecture: first.architecture,
      modelName: first.modelName,
      devices: first.devices,
      vllmTopology: first.vllmTopology,
      passCount: rows.filter((r) => r.verdict === "PASS").length,
      failCount: rows.filter((r) => r.verdict === "FAIL").length,
      insufficientCount: rows.filter((r) => r.verdict === "INSUFFICIENT_EVIDENCE").length,
      outsideProfileCount: rows.filter((r) => r.coverageClass === "outside_profile").length,
      peakTtft: maxNullable(rows.map((r) => r.ttftErr)),
      peakTpot: maxNullable(rows.map((r) => r.tpotErr)),
      peakError: maxNullable(rows.map((r) => r.peakError)),
      rows,
    };
  });

  const passCount = cells.filter((c) => c.verdict === "PASS").length;
  const failCount = cells.filter((c) => c.verdict === "FAIL").length;
  const insufficientCount = cells.filter((c) => c.verdict === "INSUFFICIENT_EVIDENCE").length;
  const inProfileCount = cells.filter((c) => c.coverageClass === "in_profile").length;
  const outsideProfileCount = cells.filter((c) => c.coverageClass === "outside_profile").length;

  let peakError = 0;
  let peakCellId = "";
  let peakMetric = "";
  for (const cell of cells) {
    if (cell.peakError !== null && cell.peakError > peakError) {
      peakError = cell.peakError;
      peakCellId = cell.cellId;
      peakMetric = cell.peakMetric ?? "";
    }
  }

  return {
    description: asString(readings.description),
    platform: asString(matrix?.platform, "H200"),
    cells,
    excludedCells,
    cases,
    summary: {
      totalCells: cells.length,
      excludedCount: excludedCells.length,
      passCount,
      failCount,
      insufficientCount,
      inProfileCount,
      outsideProfileCount,
      passRate: cells.length > 0 ? passCount / cells.length : 0,
      peakError,
      peakCellId,
      peakMetric,
    },
  };
}

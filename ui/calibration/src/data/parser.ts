import type {
  CalibrationDataset,
  CaseGroup,
  ErrorBand,
  ExcludedCell,
  ModePoolEntry,
  NormalizedCell,
  RawPublishedCell,
  RawPublishedReadings,
  RawScenarioCase,
  RawScenarioMatrix,
} from "./types";

export const GATE_THRESHOLD = 0.1;
export const WARN_THRESHOLD = 0.05;

export function classifyErrorBand(relErr: number | null): ErrorBand {
  if (relErr === null || Number.isNaN(relErr)) return "none";
  if (relErr > GATE_THRESHOLD) return "crimson";
  if (relErr >= WARN_THRESHOLD) return "amber";
  return "green";
}

export function formatPct(relErr: number | null, digits = 2): string {
  if (relErr === null || Number.isNaN(relErr)) return "—";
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

function normalizeCell(
  raw: RawPublishedCell,
  casesMap: Record<string, RawScenarioCase>,
): NormalizedCell {
  const { caseId, cellLabel } = splitCellId(raw.cell_id);
  const caseMeta = casesMap[caseId];
  const gated = raw.gated ?? {};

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
        pairsN: entry.pairs_n ?? null,
        requestsN: entry.requests_n ?? null,
      });
      if (metric === "ttft_ms") ttftPools.push(entry.relative_error);
      if (metric === "tpot_ms") tpotPools.push(entry.relative_error);
    }
    modePools.sort((a, b) => a.key.localeCompare(b.key));
    ttftErr = maxNullable(ttftPools);
    tpotErr = maxNullable(tpotPools);

    const missingRefModes = raw.reference_modes_without_gated_pairs ?? [];
    dpPp = {
      modeOutcome: raw.mode_outcome ?? "unknown",
      modePools,
      windowsPerRun: raw.windows_per_run ?? {},
      vllmWindowShare: raw.vllm_window_share ?? {},
      referenceModes: raw.reference_modes ?? [],
      referenceModesWithoutGatedPairs: missingRefModes,
      hasUngatedReferenceModes: missingRefModes.length > 0,
      cellMetricsReported: raw.cell_metrics_reported ?? {},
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
    coverageGaps: Array.isArray(raw.coverage?.gaps) ? raw.coverage.gaps : [],
    coverageSource: asString(raw.coverage?.source),
    checkedRuns: Array.isArray(raw.coverage?.checked_runs) ? raw.coverage.checked_runs : [],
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
  if (!readings || !Array.isArray(readings.cells)) {
    throw new Error("Invalid published_readings JSON: expected top-level `cells` array.");
  }

  const casesMap = matrix?.cases ?? {};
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

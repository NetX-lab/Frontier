export type GateKind = "single" | "pd_s33" | "dp_pp_pairs" | string;
export type Verdict = "PASS" | "FAIL" | "INSUFFICIENT_EVIDENCE" | string;
export type RoutingStatus = "MATCH" | "MISMATCH" | "NOT_APPLICABLE" | string;
export type CoverageClass = "in_profile" | "outside_profile" | string;
export type ErrorBand = "green" | "amber" | "crimson" | "none";

export interface RawCoverageGap {
  run: string;
  model: string;
  kinds: string[];
  formal_batches_out_of_range: number;
  formal_batches_sparse: number;
  formal_time_ms_out_of_range: number;
  formal_time_ms_sparse: number;
}

export interface RawGatedMetric {
  relative_error: number;
  status: string;
  pairs_n?: number;
  requests_n?: number;
}

export interface RawPublishedCell {
  cell_id: string;
  gate: GateKind;
  routing_status: RoutingStatus;
  coverage?: {
    class: CoverageClass;
    gaps?: RawCoverageGap[];
    source?: string;
    checked_runs?: string[];
  };
  verdict: Verdict;
  request_id_gaps?: Record<string, unknown>;
  token_count_mismatches?: Record<string, unknown>;
  gated: Record<string, RawGatedMetric>;
  ttft_s33?: Record<string, unknown>;
  mode_outcome?: string;
  windows_per_run?: Record<string, Record<string, number>>;
  vllm_window_share?: Record<string, number>;
  reference_modes?: string[];
  reference_modes_without_gated_pairs?: string[];
  cell_metrics_reported?: Record<string, number>;
}

export interface RawPublishedReadings {
  description?: string;
  cells: RawPublishedCell[];
}

export interface RawScenarioCase {
  architecture: string;
  model?: {
    name?: string;
    frontier_model_name?: string;
    config?: string;
    config_sha256?: string;
    dtype?: string;
  };
  devices?: string;
  parallel?: {
    vllm?: Record<string, unknown>;
    vllm_topology?: string;
    frontier?: Record<string, unknown>;
  };
  scheduler?: Record<string, unknown>;
  graph_mode?: Record<string, unknown>;
  routing?: Record<string, unknown>;
  kv_transfer?: Record<string, unknown>;
  measurement_families?: string;
  manifest?: { path: string; sha256: string };
  engine_config?: { path: string; sha256: string };
  frontier_settings?: { path: string; sha256: string };
}

export interface RawScenarioMatrixCell {
  cell_id: string;
  case_id: string;
  cell: string;
  status: "claimed" | "excluded" | string;
  reason?: string;
  gate?: string;
}

export interface RawScenarioMatrix {
  description?: string;
  platform?: string;
  artifacts_root?: string;
  cases: Record<string, RawScenarioCase>;
  cells: RawScenarioMatrixCell[];
}

export interface ModePoolEntry {
  key: string;
  mode: string;
  metric: string;
  relativeError: number;
  status: string;
  pairsN: number | null;
  requestsN: number | null;
}

export interface DpPpDetails {
  modeOutcome: string;
  modePools: ModePoolEntry[];
  windowsPerRun: Record<string, Record<string, number>>;
  vllmWindowShare: Record<string, number>;
  referenceModes: string[];
  referenceModesWithoutGatedPairs: string[];
  hasUngatedReferenceModes: boolean;
  cellMetricsReported: Record<string, number>;
}

export interface NormalizedCell {
  cellId: string;
  caseId: string;
  cellLabel: string;
  architecture: string;
  modelName: string;
  devices: string;
  vllmTopology: string;
  gate: GateKind;
  routingStatus: RoutingStatus;
  coverageClass: CoverageClass;
  coverageGaps: RawCoverageGap[];
  coverageSource: string;
  checkedRuns: string[];
  verdict: Verdict;
  gated: Record<string, RawGatedMetric>;
  ttftErr: number | null;
  tpotErr: number | null;
  e2eErr: number | null;
  rpsErr: number | null;
  tpsErr: number | null;
  peakError: number | null;
  peakMetric: string | null;
  ttftS33?: Record<string, unknown>;
  dpPp?: DpPpDetails;
  requestIdGaps: Record<string, unknown>;
  tokenCountMismatches: Record<string, unknown>;
  caseMeta?: RawScenarioCase;
}

export interface ExcludedCell {
  cellId: string;
  caseId: string;
  cellLabel: string;
  reason: string;
}

export interface CaseGroup {
  id: string;
  caseId: string;
  architecture: string;
  modelName: string;
  devices: string;
  vllmTopology: string;
  passCount: number;
  failCount: number;
  insufficientCount: number;
  outsideProfileCount: number;
  peakTtft: number | null;
  peakTpot: number | null;
  peakError: number | null;
  rows: NormalizedCell[];
}

export interface DatasetSummary {
  totalCells: number;
  excludedCount: number;
  passCount: number;
  failCount: number;
  insufficientCount: number;
  inProfileCount: number;
  outsideProfileCount: number;
  passRate: number;
  peakError: number;
  peakCellId: string;
  peakMetric: string;
}

export interface CalibrationDataset {
  description: string;
  platform: string;
  cells: NormalizedCell[];
  excludedCells: ExcludedCell[];
  cases: CaseGroup[];
  summary: DatasetSummary;
}

export interface SnapshotManifest {
  id: string;
  label: string;
  branch: string;
  commitSha: string;
  timestamp: string;
  description: string;
  summary: {
    totalCells: number;
    passCount: number;
    failCount: number;
    inProfileCount: number;
    peakError: number;
    peakCell: string;
    peakMetric: string;
  };
}

export interface HistoryIndex {
  updatedAt: string;
  snapshots: SnapshotManifest[];
}

export type DiffCategory =
  | "REGRESSION"
  | "STATUS_CHANGE"
  | "DRIFT"
  | "GAIN"
  | "CELL_ADDED"
  | "CELL_REMOVED"
  | "UNCHANGED";

export interface CellDiffRow {
  cellId: string;
  caseId: string;
  category: DiffCategory;
  baseVerdict: Verdict | null;
  headVerdict: Verdict | null;
  baseCoverage: CoverageClass | null;
  headCoverage: CoverageClass | null;
  coverageChanged: boolean;
  coverageRegressed: boolean;
  removedMetrics: string[];
  addedMetrics: string[];
  basePeakError: number | null;
  headPeakError: number | null;
  peakDelta: number | null;
  metricDeltas: Array<{
    metric: string;
    base: number | null;
    head: number | null;
    delta: number | null;
  }>;
}

export interface SnapshotDiffResult {
  rows: CellDiffRow[];
  counts: Record<DiffCategory, number>;
}

import type {
  CalibrationDataset,
  CellDiffRow,
  DiffCategory,
  NormalizedCell,
  SnapshotDiffResult,
} from "./types";

const DRIFT_THRESHOLD = 0.005; // 0.5 percentage points

const CATEGORY_ORDER: Record<DiffCategory, number> = {
  REGRESSION: 0,
  STATUS_CHANGE: 1,
  DRIFT: 2,
  CELL_ADDED: 3,
  CELL_REMOVED: 4,
  GAIN: 5,
  UNCHANGED: 6,
};

function computeMetricDeltas(
  base: NormalizedCell | undefined,
  head: NormalizedCell | undefined,
) {
  const keys = new Set<string>([
    ...Object.keys(base?.gated ?? {}),
    ...Object.keys(head?.gated ?? {}),
  ]);
  return Array.from(keys)
    .sort()
    .map((metric) => {
      const b = base?.gated[metric]?.relative_error ?? null;
      const h = head?.gated[metric]?.relative_error ?? null;
      return {
        metric,
        base: b,
        head: h,
        delta: b !== null && h !== null ? h - b : null,
      };
    });
}

function computeMetricStatusChanges(
  base: NormalizedCell | undefined,
  head: NormalizedCell | undefined,
) {
  const regressedMetrics: string[] = [];
  const recoveredMetrics: string[] = [];
  const otherChangedMetrics: string[] = [];
  if (!base || !head) {
    return { regressedMetrics, recoveredMetrics, otherChangedMetrics };
  }
  const sharedKeys = Object.keys(base.gated ?? {})
    .filter((k) => k in (head.gated ?? {}))
    .sort();
  for (const metric of sharedKeys) {
    const bs = base.gated[metric]?.status;
    const hs = head.gated[metric]?.status;
    if (!bs || !hs || bs === hs) continue;
    if (bs === "PASS" && hs === "FAIL") {
      regressedMetrics.push(metric);
    } else if (bs === "FAIL" && hs === "PASS") {
      recoveredMetrics.push(metric);
    } else {
      otherChangedMetrics.push(metric);
    }
  }
  return { regressedMetrics, recoveredMetrics, otherChangedMetrics };
}

function classifyCellDiff(
  base: NormalizedCell | undefined,
  head: NormalizedCell | undefined,
  peakDelta: number | null,
  metricDeltas: Array<{ metric: string; base: number | null; head: number | null; delta: number | null }>,
  removedMetrics: string[],
  addedMetrics: string[],
  coverageChanged: boolean,
  coverageRegressed: boolean,
  regressedMetrics: string[],
  recoveredMetrics: string[],
  otherChangedMetrics: string[],
): DiffCategory {
  if (!base && head) return "CELL_ADDED";
  if (base && !head) return "CELL_REMOVED";
  if (!base || !head) return "UNCHANGED";

  let maxMetricIncrease: number | null = null;
  let maxMetricDecrease: number | null = null;
  for (const m of metricDeltas) {
    if (m.delta === null) continue;
    if (maxMetricIncrease === null || m.delta > maxMetricIncrease) maxMetricIncrease = m.delta;
    if (maxMetricDecrease === null || m.delta < maxMetricDecrease) maxMetricDecrease = m.delta;
  }

  if (base.verdict === "PASS" && head.verdict === "FAIL") {
    return "REGRESSION";
  }
  if (regressedMetrics.length > 0) {
    return "REGRESSION";
  }
  if (
    base.verdict === "FAIL" &&
    head.verdict === "FAIL" &&
    ((peakDelta !== null && peakDelta > 0.01) ||
      (maxMetricIncrease !== null && maxMetricIncrease > 0.01))
  ) {
    return "REGRESSION";
  }
  if (removedMetrics.length > 0 || coverageRegressed) {
    return "REGRESSION";
  }
  if (
    base.verdict !== head.verdict ||
    recoveredMetrics.length > 0 ||
    otherChangedMetrics.length > 0 ||
    coverageChanged ||
    addedMetrics.length > 0
  ) {
    return "STATUS_CHANGE";
  }
  if (
    (peakDelta !== null && peakDelta >= DRIFT_THRESHOLD) ||
    (maxMetricIncrease !== null && maxMetricIncrease >= DRIFT_THRESHOLD)
  ) {
    return "DRIFT";
  }
  if (
    (peakDelta !== null && peakDelta <= -DRIFT_THRESHOLD) ||
    (maxMetricDecrease !== null && maxMetricDecrease <= -DRIFT_THRESHOLD)
  ) {
    return "GAIN";
  }
  return "UNCHANGED";
}

export function diffDatasets(
  base: CalibrationDataset,
  head: CalibrationDataset,
): SnapshotDiffResult {
  const baseMap = new Map(base.cells.map((c) => [c.cellId, c]));
  const headMap = new Map(head.cells.map((c) => [c.cellId, c]));
  const allIds = Array.from(new Set([...baseMap.keys(), ...headMap.keys()]));

  const counts: Record<DiffCategory, number> = {
    REGRESSION: 0,
    STATUS_CHANGE: 0,
    DRIFT: 0,
    GAIN: 0,
    CELL_ADDED: 0,
    CELL_REMOVED: 0,
    UNCHANGED: 0,
  };

  const rows: CellDiffRow[] = allIds.map((cellId) => {
    const b = baseMap.get(cellId);
    const h = headMap.get(cellId);
    const basePeak = b?.peakError ?? null;
    const headPeak = h?.peakError ?? null;
    const peakDelta =
      basePeak !== null && headPeak !== null ? headPeak - basePeak : null;
    const metricDeltas = computeMetricDeltas(b, h);
    const baseKeys = new Set(Object.keys(b?.gated ?? {}));
    const headKeys = new Set(Object.keys(h?.gated ?? {}));
    const removedMetrics = b && h ? Array.from(baseKeys).filter((k) => !headKeys.has(k)).sort() : [];
    const addedMetrics = b && h ? Array.from(headKeys).filter((k) => !baseKeys.has(k)).sort() : [];
    const baseCoverage = b?.coverageClass ?? null;
    const headCoverage = h?.coverageClass ?? null;
    const coverageChanged = Boolean(b && h && baseCoverage !== headCoverage);
    const coverageRegressed = Boolean(
      b && h && baseCoverage === "in_profile" && headCoverage === "outside_profile",
    );
    const { regressedMetrics, recoveredMetrics, otherChangedMetrics } =
      computeMetricStatusChanges(b, h);
    const category = classifyCellDiff(
      b,
      h,
      peakDelta,
      metricDeltas,
      removedMetrics,
      addedMetrics,
      coverageChanged,
      coverageRegressed,
      regressedMetrics,
      recoveredMetrics,
      otherChangedMetrics,
    );
    counts[category] += 1;

    return {
      cellId,
      caseId: h?.caseId ?? b?.caseId ?? cellId,
      category,
      baseVerdict: b?.verdict ?? null,
      headVerdict: h?.verdict ?? null,
      baseCoverage,
      headCoverage,
      coverageChanged,
      coverageRegressed,
      removedMetrics,
      addedMetrics,
      regressedMetrics,
      recoveredMetrics,
      otherStatusChangedMetrics: otherChangedMetrics,
      basePeakError: basePeak,
      headPeakError: headPeak,
      peakDelta,
      metricDeltas,
    };
  });

  const maxAbsDelta = (r: CellDiffRow): number => {
    let best = Math.abs(r.peakDelta ?? 0);
    for (const m of r.metricDeltas) {
      if (m.delta !== null && Math.abs(m.delta) > best) best = Math.abs(m.delta);
    }
    return best;
  };

  rows.sort((a, b) => {
    const catDiff = CATEGORY_ORDER[a.category] - CATEGORY_ORDER[b.category];
    if (catDiff !== 0) return catDiff;
    return maxAbsDelta(b) - maxAbsDelta(a);
  });

  return { rows, counts };
}

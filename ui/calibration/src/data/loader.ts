import { parseCalibrationDataset } from "./parser";
import type {
  CalibrationDataset,
  HistoryIndex,
  RawPublishedReadings,
  RawScenarioMatrix,
} from "./types";

function dataBase(): string {
  const base = import.meta.env.BASE_URL || "./";
  return base.endsWith("/") ? `${base}data` : `${base}/data`;
}

export async function loadHistoryIndex(): Promise<HistoryIndex> {
  const res = await fetch(`${dataBase()}/history/index.json`);
  if (!res.ok) {
    throw new Error(`Failed to load calibration history index (${res.status}).`);
  }
  return (await res.json()) as HistoryIndex;
}

export async function loadSnapshot(
  snapshotId: string,
): Promise<{ dataset: CalibrationDataset; rawMatrix?: RawScenarioMatrix }> {
  const dir =
    snapshotId === "latest"
      ? `${dataBase()}/latest`
      : `${dataBase()}/history/${encodeURIComponent(snapshotId)}`;
  const [readingsRes, matrixRes] = await Promise.all([
    fetch(`${dir}/published_readings.json`),
    fetch(`${dir}/scenario_matrix.json`),
  ]);
  if (!readingsRes.ok) {
    throw new Error(`Snapshot '${snapshotId}' readings not found (${readingsRes.status}).`);
  }
  const rawReadings = (await readingsRes.json()) as RawPublishedReadings;
  const rawMatrix = matrixRes.ok ? ((await matrixRes.json()) as RawScenarioMatrix) : undefined;
  return {
    dataset: parseCalibrationDataset(rawReadings, rawMatrix),
    rawMatrix,
  };
}

export function parseUploadedReadings(
  rawText: string,
  matrix?: RawScenarioMatrix,
): CalibrationDataset {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    throw new Error("Uploaded file is not valid JSON.");
  }
  return parseCalibrationDataset(parsed as RawPublishedReadings, matrix);
}

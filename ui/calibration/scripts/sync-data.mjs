import fs from "node:fs";
import path from "node:path";
import { execSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { validateMatrixDocument, validateReadingsDocument } from "./validate-data.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CALIBRATION_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(CALIBRATION_DIR, "..", "..");
const CASES_DIR = path.join(REPO_ROOT, "tests", "comparison", "e2e_gate", "cases");
const PUBLIC_DATA = path.join(CALIBRATION_DIR, "public", "data");
const LATEST_DIR = path.join(PUBLIC_DATA, "latest");
const HISTORY_DIR = path.join(PUBLIC_DATA, "history");

function git(cmd, fallback) {
  try {
    return execSync(cmd, { cwd: REPO_ROOT, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  } catch {
    return fallback;
  }
}

function summarizeReadings(readings) {
  const cells = readings.cells ?? [];
  const passCount = cells.filter((c) => c.verdict === "PASS").length;
  const failCount = cells.filter((c) => c.verdict === "FAIL").length;
  const inProfileCount = cells.filter((c) => c.coverage?.class === "in_profile").length;
  let peakError = 0;
  let peakCell = "";
  let peakMetric = "";
  for (const cell of cells) {
    for (const [metric, entry] of Object.entries(cell.gated ?? {})) {
      if (typeof entry?.relative_error === "number" && entry.relative_error > peakError) {
        peakError = entry.relative_error;
        peakCell = cell.cell_id;
        peakMetric = metric;
      }
    }
  }
  return {
    totalCells: cells.length,
    passCount,
    failCount,
    inProfileCount,
    peakError,
    peakCell,
    peakMetric,
  };
}

function main() {
  const readingsSrc = process.env.HEAD_READINGS
    ? path.resolve(process.env.HEAD_READINGS)
    : path.join(CASES_DIR, "published_readings.json");
  const matrixSrc = process.env.HEAD_MATRIX
    ? path.resolve(process.env.HEAD_MATRIX)
    : path.join(CASES_DIR, "scenario_matrix.json");

  if (!fs.existsSync(readingsSrc) || !fs.existsSync(matrixSrc)) {
    throw new Error(`Missing e2e_gate JSON files: ${readingsSrc}, ${matrixSrc}`);
  }

  const readings = JSON.parse(fs.readFileSync(readingsSrc, "utf8"));
  const matrix = JSON.parse(fs.readFileSync(matrixSrc, "utf8"));
  validateReadingsDocument(readings, path.basename(readingsSrc));
  validateMatrixDocument(matrix, path.basename(matrixSrc));

  fs.mkdirSync(LATEST_DIR, { recursive: true });
  fs.mkdirSync(HISTORY_DIR, { recursive: true });

  fs.copyFileSync(readingsSrc, path.join(LATEST_DIR, "published_readings.json"));
  fs.copyFileSync(matrixSrc, path.join(LATEST_DIR, "scenario_matrix.json"));

  const commitSha = process.env.FRONTIER_GIT_SHA || git("git rev-parse --short HEAD", "local");
  const branch = process.env.FRONTIER_GIT_BRANCH || git("git rev-parse --abbrev-ref HEAD", "main");
  const timestamp = process.env.FRONTIER_SNAPSHOT_TS || new Date().toISOString();
  const summary = summarizeReadings(readings);

  const latestManifest = {
    id: "latest",
    label: `${branch} (${commitSha})`,
    branch,
    commitSha,
    timestamp,
    description: readings.description ?? "",
    summary,
  };
  fs.writeFileSync(path.join(LATEST_DIR, "manifest.json"), JSON.stringify(latestManifest, null, 2) + "\n");

  // Optionally archive into history/<snapshotId> when ARCHIVE_SNAPSHOT_ID is passed (e.g., CI cron or PR preview)
  const archiveId = process.env.ARCHIVE_SNAPSHOT_ID;
  if (archiveId) {
    const snapDir = path.join(HISTORY_DIR, archiveId);
    fs.mkdirSync(snapDir, { recursive: true });
    fs.copyFileSync(readingsSrc, path.join(snapDir, "published_readings.json"));
    fs.copyFileSync(matrixSrc, path.join(snapDir, "scenario_matrix.json"));
    fs.writeFileSync(
      path.join(snapDir, "manifest.json"),
      JSON.stringify({ ...latestManifest, id: archiveId, label: `${archiveId} (${commitSha})` }, null, 2) + "\n",
    );
  }

  // Optionally bundle an extra base snapshot (e.g. `main`) for self-contained PR diff previews.
  // Never copy HEAD's scenario_matrix.json into BASE when BASE lacks a matrix (R3-P1-2);
  // loader.ts already handles missing scenario_matrix.json cleanly.
  const extraBaseId = process.env.EXTRA_BASE_ID;
  const extraBaseReadings = process.env.EXTRA_BASE_READINGS;
  const extraBaseMatrix = process.env.EXTRA_BASE_MATRIX;
  if (extraBaseId && extraBaseReadings && fs.existsSync(extraBaseReadings)) {
    const baseParsed = JSON.parse(fs.readFileSync(extraBaseReadings, "utf8"));
    validateReadingsDocument(baseParsed, path.basename(extraBaseReadings));
    const baseSnapDir = path.join(HISTORY_DIR, extraBaseId);
    fs.mkdirSync(baseSnapDir, { recursive: true });
    fs.copyFileSync(extraBaseReadings, path.join(baseSnapDir, "published_readings.json"));
    const baseMatrixDest = path.join(baseSnapDir, "scenario_matrix.json");
    if (extraBaseMatrix && fs.existsSync(extraBaseMatrix)) {
      const baseMatrixParsed = JSON.parse(fs.readFileSync(extraBaseMatrix, "utf8"));
      validateMatrixDocument(baseMatrixParsed, path.basename(extraBaseMatrix));
      fs.copyFileSync(extraBaseMatrix, baseMatrixDest);
    } else {
      fs.rmSync(baseMatrixDest, { force: true });
    }
    const baseBranch = process.env.EXTRA_BASE_BRANCH || extraBaseId;
    const baseSha = process.env.EXTRA_BASE_SHA || baseBranch;
    const baseManifest = {
      id: extraBaseId,
      label: `${baseBranch} (${baseSha})`,
      branch: baseBranch,
      commitSha: baseSha,
      timestamp: process.env.EXTRA_BASE_TS || timestamp,
      description: baseParsed.description ?? "",
      summary: summarizeReadings(baseParsed),
    };
    fs.writeFileSync(
      path.join(baseSnapDir, "manifest.json"),
      JSON.stringify(baseManifest, null, 2) + "\n",
    );
  }

  // Build history/index.json from latest + any archived snapshots
  const snapshots = [latestManifest];
  const entries = fs.readdirSync(HISTORY_DIR, { withFileTypes: true });
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const manifestPath = path.join(HISTORY_DIR, entry.name, "manifest.json");
    if (fs.existsSync(manifestPath)) {
      try {
        snapshots.push(JSON.parse(fs.readFileSync(manifestPath, "utf8")));
      } catch {
        // Skip corrupt historical manifest
      }
    }
  }
  snapshots.sort((a, b) => {
    if (a.id === "latest") return -1;
    if (b.id === "latest") return 1;
    return String(b.timestamp).localeCompare(String(a.timestamp));
  });

  fs.writeFileSync(
    path.join(HISTORY_DIR, "index.json"),
    JSON.stringify({ updatedAt: timestamp, snapshots }, null, 2) + "\n",
  );
  console.log(
    `[sync-data] synced ${summary.totalCells} cells (${summary.passCount} PASS, ${summary.failCount} FAIL) -> public/data/latest`,
  );
}

main();

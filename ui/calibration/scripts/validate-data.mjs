import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const ALLOWED_VERDICTS = new Set(["PASS", "FAIL", "INSUFFICIENT_EVIDENCE"]);

function isPlainObject(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function assertOptionalString(obj, field, context) {
  if (obj[field] !== undefined && obj[field] !== null && typeof obj[field] !== "string") {
    throw new Error(`${context}: '${field}' must be a string when present`);
  }
}

function assertOptionalFiniteNumber(obj, field, context) {
  if (obj[field] !== undefined && obj[field] !== null) {
    if (typeof obj[field] !== "number" || !Number.isFinite(obj[field])) {
      throw new Error(`${context}: '${field}' must be a finite number when present`);
    }
  }
}

function assertRequiredFiniteNumber(obj, field, context) {
  if (typeof obj[field] !== "number" || !Number.isFinite(obj[field])) {
    throw new Error(`${context}: '${field}' must be a finite number`);
  }
}

function assertOptionalStringArray(obj, field, context) {
  if (obj[field] === undefined || obj[field] === null) return;
  if (!Array.isArray(obj[field])) {
    throw new Error(`${context}: '${field}' must be an array of strings`);
  }
  for (const item of obj[field]) {
    if (typeof item !== "string") {
      throw new Error(`${context}: '${field}' entries must be strings`);
    }
  }
}

function assertOptionalFiniteNumberMap(obj, field, context) {
  if (obj[field] === undefined || obj[field] === null) return;
  if (!isPlainObject(obj[field])) {
    throw new Error(`${context}: '${field}' must be a plain object mapping to finite numbers`);
  }
  for (const [k, v] of Object.entries(obj[field])) {
    if (typeof v !== "number" || !Number.isFinite(v)) {
      throw new Error(`${context}: '${field}.${k}' must be a finite number`);
    }
  }
}

function assertOptionalNestedFiniteNumberMap(obj, field, context) {
  if (obj[field] === undefined || obj[field] === null) return;
  if (!isPlainObject(obj[field])) {
    throw new Error(`${context}: '${field}' must be a nested map of finite numbers`);
  }
  for (const [outerKey, inner] of Object.entries(obj[field])) {
    if (!isPlainObject(inner)) {
      throw new Error(`${context}: '${field}.${outerKey}' must be a plain object`);
    }
    for (const [innerKey, val] of Object.entries(inner)) {
      if (typeof val !== "number" || !Number.isFinite(val)) {
        throw new Error(`${context}: '${field}.${outerKey}.${innerKey}' must be a finite number`);
      }
    }
  }
}

function assertOptionalArtifactRef(obj, field, context) {
  if (obj[field] === undefined || obj[field] === null) return;
  if (!isPlainObject(obj[field])) {
    throw new Error(`${context}: '${field}' must be a plain object`);
  }
  assertOptionalString(obj[field], "path", `${context}.${field}`);
  assertOptionalString(obj[field], "sha256", `${context}.${field}`);
}

export function validateReadingsDocument(doc, label = "published_readings.json") {
  if (!isPlainObject(doc)) {
    throw new Error(`${label}: expected a JSON object`);
  }
  assertOptionalString(doc, "description", label);
  if (!Array.isArray(doc.cells)) {
    throw new Error(`${label}: expected array 'cells'`);
  }
  const seenIds = new Set();
  for (const cell of doc.cells) {
    if (!isPlainObject(cell)) {
      throw new Error(`${label}: cell entry must be a plain object`);
    }
    if (typeof cell.cell_id !== "string" || !cell.cell_id.trim()) {
      throw new Error(`${label}: cell must have non-empty string 'cell_id'`);
    }
    if (seenIds.has(cell.cell_id)) {
      throw new Error(`${label}: duplicate cell_id '${cell.cell_id}'`);
    }
    seenIds.add(cell.cell_id);
    if (typeof cell.verdict !== "string" || !ALLOWED_VERDICTS.has(cell.verdict)) {
      throw new Error(`${label}: cell '${cell.cell_id}' has unsupported verdict '${cell.verdict}'`);
    }
    const cellCtx = `${label} cell '${cell.cell_id}'`;
    assertOptionalString(cell, "gate", cellCtx);
    assertOptionalString(cell, "routing_status", cellCtx);
    assertOptionalString(cell, "mode_outcome", cellCtx);
    assertOptionalStringArray(cell, "reference_modes", cellCtx);
    assertOptionalStringArray(cell, "reference_modes_without_gated_pairs", cellCtx);
    assertOptionalFiniteNumberMap(cell, "vllm_window_share", cellCtx);
    assertOptionalFiniteNumberMap(cell, "cell_metrics_reported", cellCtx);
    assertOptionalNestedFiniteNumberMap(cell, "windows_per_run", cellCtx);

    if (!isPlainObject(cell.gated)) {
      throw new Error(`${label}: cell '${cell.cell_id}' must have plain object 'gated'`);
    }
    for (const [metric, entry] of Object.entries(cell.gated)) {
      if (!metric.trim() || !isPlainObject(entry)) {
        throw new Error(`${label}: cell '${cell.cell_id}' gated metric '${metric}' must be an object`);
      }
      const metricCtx = `${cellCtx} gated metric '${metric}'`;
      if (typeof entry.relative_error !== "number" || !Number.isFinite(entry.relative_error)) {
        throw new Error(`${metricCtx} relative_error must be a finite number`);
      }
      if (typeof entry.status !== "string" || !ALLOWED_VERDICTS.has(entry.status)) {
        throw new Error(`${metricCtx} has unsupported status '${entry.status}'`);
      }
      assertOptionalFiniteNumber(entry, "requests_n", metricCtx);
      assertOptionalFiniteNumber(entry, "pairs_n", metricCtx);
    }
    if (cell.coverage !== undefined && cell.coverage !== null) {
      if (!isPlainObject(cell.coverage)) {
        throw new Error(`${cellCtx} coverage must be a plain object`);
      }
      const covCtx = `${cellCtx} coverage`;
      assertOptionalString(cell.coverage, "class", covCtx);
      assertOptionalString(cell.coverage, "source", covCtx);
      assertOptionalStringArray(cell.coverage, "checked_runs", covCtx);
      if (cell.coverage.gaps !== undefined && cell.coverage.gaps !== null) {
        if (!Array.isArray(cell.coverage.gaps)) {
          throw new Error(`${covCtx}: 'gaps' must be an array`);
        }
        for (let i = 0; i < cell.coverage.gaps.length; i += 1) {
          const gap = cell.coverage.gaps[i];
          const gapCtx = `${covCtx}.gaps[${i}]`;
          if (!isPlainObject(gap)) {
            throw new Error(`${gapCtx}: coverage gap entry must be a plain object`);
          }
          if (typeof gap.run !== "string") {
            throw new Error(`${gapCtx}: 'run' must be a string`);
          }
          if (typeof gap.model !== "string") {
            throw new Error(`${gapCtx}: 'model' must be a string`);
          }
          if (!Array.isArray(gap.kinds) || gap.kinds.some((k) => typeof k !== "string")) {
            throw new Error(`${gapCtx}: 'kinds' must be an array of strings`);
          }
          assertRequiredFiniteNumber(gap, "formal_batches_out_of_range", gapCtx);
          assertRequiredFiniteNumber(gap, "formal_batches_sparse", gapCtx);
          assertRequiredFiniteNumber(gap, "formal_time_ms_out_of_range", gapCtx);
          assertRequiredFiniteNumber(gap, "formal_time_ms_sparse", gapCtx);
        }
      }
    }
  }
}

export function validateMatrixDocument(doc, label = "scenario_matrix.json") {
  if (!isPlainObject(doc)) {
    throw new Error(`${label}: expected a JSON object`);
  }
  assertOptionalString(doc, "description", label);
  assertOptionalString(doc, "platform", label);
  assertOptionalString(doc, "artifacts_root", label);

  if (!isPlainObject(doc.cases)) {
    throw new Error(`${label}: expected plain object 'cases'`);
  }
  for (const [caseId, caseMeta] of Object.entries(doc.cases)) {
    if (!isPlainObject(caseMeta)) {
      throw new Error(`${label}: case '${caseId}' must be a plain object`);
    }
    const ctx = `${label} case '${caseId}'`;
    assertOptionalString(caseMeta, "architecture", ctx);
    assertOptionalString(caseMeta, "devices", ctx);
    assertOptionalString(caseMeta, "measurement_families", ctx);
    if (caseMeta.model !== undefined && caseMeta.model !== null) {
      if (!isPlainObject(caseMeta.model)) {
        throw new Error(`${ctx}: 'model' must be a plain object`);
      }
      assertOptionalString(caseMeta.model, "name", `${ctx}.model`);
      assertOptionalString(caseMeta.model, "frontier_model_name", `${ctx}.model`);
      assertOptionalString(caseMeta.model, "config", `${ctx}.model`);
      assertOptionalString(caseMeta.model, "config_sha256", `${ctx}.model`);
      assertOptionalString(caseMeta.model, "dtype", `${ctx}.model`);
    }
    if (caseMeta.parallel !== undefined && caseMeta.parallel !== null) {
      if (!isPlainObject(caseMeta.parallel)) {
        throw new Error(`${ctx}: 'parallel' must be a plain object`);
      }
      assertOptionalString(caseMeta.parallel, "vllm_topology", `${ctx}.parallel`);
    }
    assertOptionalArtifactRef(caseMeta, "manifest", ctx);
    assertOptionalArtifactRef(caseMeta, "frontier_settings", ctx);
    assertOptionalArtifactRef(caseMeta, "engine_config", ctx);
  }

  if (!Array.isArray(doc.cells)) {
    throw new Error(`${label}: expected array 'cells'`);
  }
  const seenIds = new Set();
  for (const cell of doc.cells) {
    if (!isPlainObject(cell)) {
      throw new Error(`${label}: matrix cell entry must be a non-null plain object`);
    }
    if (typeof cell.cell_id !== "string" || !cell.cell_id.trim()) {
      throw new Error(`${label}: matrix cell must have non-empty string 'cell_id'`);
    }
    if (seenIds.has(cell.cell_id)) {
      throw new Error(`${label}: duplicate matrix cell_id '${cell.cell_id}'`);
    }
    seenIds.add(cell.cell_id);
    if (typeof cell.status !== "string" || !cell.status.trim()) {
      throw new Error(`${label}: matrix cell '${cell.cell_id}' must have non-empty string 'status'`);
    }
    const ctx = `${label} matrix cell '${cell.cell_id}'`;
    assertOptionalString(cell, "case_id", ctx);
    assertOptionalString(cell, "cell", ctx);
    assertOptionalString(cell, "reason", ctx);
    assertOptionalString(cell, "gate", ctx);
  }
}

function readRegularJson(filePath, label) {
  const stat = fs.lstatSync(filePath);
  if (stat.isSymbolicLink() || !stat.isFile()) {
    throw new Error(`${label}: refusing non-regular or symlinked file '${filePath}'`);
  }
  return JSON.parse(fs.readFileSync(filePath, "utf8"));
}

function parseCliArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) {
    args[argv[i].replace(/^--/, "")] = argv[i + 1];
  }
  return args;
}

const isMain =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isMain) {
  const args = parseCliArgs(process.argv.slice(2));
  let checked = 0;
  if (args.readings) {
    validateReadingsDocument(readRegularJson(args.readings, "head_readings.json"), "head_readings.json");
    checked += 1;
  }
  if (args.matrix) {
    validateMatrixDocument(readRegularJson(args.matrix, "head_matrix.json"), "head_matrix.json");
    checked += 1;
  }
  if (args["base-readings"] && fs.existsSync(args["base-readings"])) {
    validateReadingsDocument(
      readRegularJson(args["base-readings"], "base_readings.json"),
      "base_readings.json",
    );
    checked += 1;
  }
  if (args["base-matrix"] && fs.existsSync(args["base-matrix"])) {
    validateMatrixDocument(
      readRegularJson(args["base-matrix"], "base_matrix.json"),
      "base_matrix.json",
    );
    checked += 1;
  }
  if (checked === 0) {
    throw new Error("[validate-data] expected at least one --readings/--matrix input file");
  }
  console.log(`[validate-data] calibration JSON validation passed (${checked} files)`);
}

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
    assertOptionalString(cell, "gate", `${label} cell '${cell.cell_id}'`);
    assertOptionalString(cell, "routing_status", `${label} cell '${cell.cell_id}'`);
    assertOptionalString(cell, "mode_outcome", `${label} cell '${cell.cell_id}'`);
    if (!isPlainObject(cell.gated)) {
      throw new Error(`${label}: cell '${cell.cell_id}' must have plain object 'gated'`);
    }
    for (const [metric, entry] of Object.entries(cell.gated)) {
      if (!metric.trim() || !isPlainObject(entry)) {
        throw new Error(`${label}: cell '${cell.cell_id}' gated metric '${metric}' must be an object`);
      }
      if (typeof entry.relative_error !== "number" || !Number.isFinite(entry.relative_error)) {
        throw new Error(
          `${label}: cell '${cell.cell_id}' gated metric '${metric}' relative_error must be a finite number`,
        );
      }
      if (typeof entry.status !== "string" || !ALLOWED_VERDICTS.has(entry.status)) {
        throw new Error(
          `${label}: cell '${cell.cell_id}' gated metric '${metric}' has unsupported status '${entry.status}'`,
        );
      }
    }
    if (cell.coverage !== undefined && cell.coverage !== null) {
      if (!isPlainObject(cell.coverage)) {
        throw new Error(`${label}: cell '${cell.cell_id}' coverage must be a plain object`);
      }
      assertOptionalString(cell.coverage, "class", `${label} cell '${cell.cell_id}' coverage`);
      assertOptionalString(cell.coverage, "source", `${label} cell '${cell.cell_id}' coverage`);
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
    }
    if (caseMeta.parallel !== undefined && caseMeta.parallel !== null) {
      if (!isPlainObject(caseMeta.parallel)) {
        throw new Error(`${ctx}: 'parallel' must be a plain object`);
      }
      assertOptionalString(caseMeta.parallel, "vllm_topology", `${ctx}.parallel`);
    }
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

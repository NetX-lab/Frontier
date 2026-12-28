import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DRIFT_THRESHOLD = 0.005;
const ALLOWED_VERDICTS = new Set(["PASS", "FAIL", "INSUFFICIENT_EVIDENCE"]);
const CATEGORY_ORDER = {
  REGRESSION: 0,
  STATUS_CHANGE: 1,
  DRIFT: 2,
  CELL_ADDED: 3,
  CELL_REMOVED: 4,
  GAIN: 5,
  UNCHANGED: 6,
};

function isPlainObject(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

export function validateReadingsDocument(doc, label = "readings") {
  if (!isPlainObject(doc) || !Array.isArray(doc.cells)) {
    throw new Error(`${label}: expected JSON object with array 'cells'`);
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
    if (!isPlainObject(cell.gated)) {
      throw new Error(`${label}: cell '${cell.cell_id}' must have plain object 'gated'`);
    }
    for (const [metric, entry] of Object.entries(cell.gated)) {
      if (!metric.trim() || !isPlainObject(entry)) {
        throw new Error(`${label}: cell '${cell.cell_id}' gated metric '${metric}' must be an object`);
      }
      if (typeof entry.relative_error !== "number" || !Number.isFinite(entry.relative_error)) {
        throw new Error(`${label}: cell '${cell.cell_id}' gated metric '${metric}' relative_error must be a finite number`);
      }
      if (typeof entry.status !== "string" || !ALLOWED_VERDICTS.has(entry.status)) {
        throw new Error(`${label}: cell '${cell.cell_id}' gated metric '${metric}' has unsupported status '${entry.status}'`);
      }
    }
    if (cell.coverage !== undefined && cell.coverage !== null) {
      if (!isPlainObject(cell.coverage)) {
        throw new Error(`${label}: cell '${cell.cell_id}' coverage must be a plain object`);
      }
      if (cell.coverage.class !== undefined && typeof cell.coverage.class !== "string") {
        throw new Error(`${label}: cell '${cell.cell_id}' coverage.class must be a string`);
      }
    }
  }
}

function peakErrorOf(cell) {
  let peak = null;
  for (const entry of Object.values(cell?.gated ?? {})) {
    if (typeof entry?.relative_error === "number" && !Number.isNaN(entry.relative_error)) {
      if (peak === null || entry.relative_error > peak) peak = entry.relative_error;
    }
  }
  return peak;
}

function metricDeltaExtremes(baseCell, headCell) {
  const keys = new Set([
    ...Object.keys(baseCell?.gated ?? {}),
    ...Object.keys(headCell?.gated ?? {}),
  ]);
  let maxIncrease = null;
  let maxDecrease = null;
  for (const k of keys) {
    const bv = baseCell?.gated?.[k]?.relative_error;
    const hv = headCell?.gated?.[k]?.relative_error;
    if (typeof bv === "number" && typeof hv === "number" && !Number.isNaN(bv) && !Number.isNaN(hv)) {
      const d = hv - bv;
      if (maxIncrease === null || d > maxIncrease) maxIncrease = d;
      if (maxDecrease === null || d < maxDecrease) maxDecrease = d;
    }
  }
  return { maxIncrease, maxDecrease };
}

function fmtPct(v) {
  return v === null || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(2)}%`;
}

export function escapeMdCell(value) {
  return String(value ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/\r\n/g, " ")
    .replace(/[\r\n]/g, " ")
    .replace(/\|/g, "\\|")
    .replace(/`/g, "'")
    .replace(/\[/g, "\\[")
    .replace(/\]/g, "\\]")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*/g, "\\*")
    .replace(/_/g, "\\_")
    .replace(/~/g, "\\~")
    .replace(/:\/\//g, "&#58;//")
    .replace(/\bwww\./gi, "www&#46;");
}

function escapeMdCodeSpan(value) {
  return String(value ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/\r\n/g, " ")
    .replace(/[\r\n]/g, " ")
    .replace(/\|/g, "\\|")
    .replace(/`/g, "'")
    .replace(/\[/g, "\\[")
    .replace(/\]/g, "\\]")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function formatCodeList(items) {
  return items.map((item) => `\`${escapeMdCodeSpan(item)}\``).join(", ");
}

function sanitizeUrlPart(value) {
  return encodeURIComponent(String(value ?? "").replace(/[\r\n]/g, ""));
}

function metricStatusChanges(baseCell, headCell) {
  const regressed = [];
  const recovered = [];
  const otherChanged = [];
  if (!baseCell || !headCell) {
    return { regressed, recovered, otherChanged };
  }
  const sharedKeys = Object.keys(baseCell.gated ?? {})
    .filter((k) => k in (headCell.gated ?? {}))
    .sort();
  for (const k of sharedKeys) {
    const bs = baseCell.gated?.[k]?.status;
    const hs = headCell.gated?.[k]?.status;
    if (!bs || !hs || bs === hs) continue;
    if (bs === "PASS" && hs === "FAIL") regressed.push(k);
    else if (bs === "FAIL" && hs === "PASS") recovered.push(k);
    else otherChanged.push(k);
  }
  return { regressed, recovered, otherChanged };
}

export function generatePrDiffMarkdown(baseReadings, headReadings, opts = {}) {
  validateReadingsDocument(headReadings, "head_readings");
  if (baseReadings !== null && baseReadings !== undefined) {
    validateReadingsDocument(baseReadings, "base_readings");
  }

  const { prNumber = "0", sha = "head", previewUrl = "", baseRef = "main" } = opts;
  const safePrNumber = escapeMdCell(prNumber);
  const safeSha = escapeMdCodeSpan(sha);
  const safeBaseRef = escapeMdCodeSpan(baseRef);
  const safePreviewBase =
    typeof previewUrl === "string" && /^https?:\/\/[^\s()<>]+$/i.test(previewUrl.trim())
      ? previewUrl.trim().replace(/\/+$/, "")
      : "";
  const queryTail = `?tab=diff&base=main&head=pr-${sanitizeUrlPart(prNumber)}&v=${sanitizeUrlPart(sha)}`;
  const deepLink = safePreviewBase ? `${safePreviewBase}/${queryTail}` : queryTail;

  const headPass = (headReadings?.cells ?? []).filter((c) => c.verdict === "PASS").length;
  const headTotal = (headReadings?.cells ?? []).length;

  if (!baseReadings || !Array.isArray(baseReadings.cells)) {
    const unavailableLines = [
      "<!-- frontier-calibration-pr-preview -->",
      `### Frontier E2E Calibration Accuracy Preview (\`${safeSha}\`)`,
      "",
      `- **Claimed Cells:** ${headPass}/${headTotal} PASS`,
      `- **Comparison Status:** Unavailable — base calibration readings (\`${safeBaseRef}\`) were not found.`,
      `- **Interactive Dashboard:** [Open PR #${safePrNumber} Calibration Preview](${deepLink})`,
      "",
      `Base comparison is unavailable because \`published_readings.json\` could not be loaded from \`${safeBaseRef}\`. No diff claims are made.`,
    ];
    return unavailableLines.join("\n") + "\n";
  }

  const baseMap = new Map((baseReadings.cells ?? []).map((c) => [c.cell_id, c]));
  const headMap = new Map((headReadings?.cells ?? []).map((c) => [c.cell_id, c]));
  const allIds = Array.from(new Set([...baseMap.keys(), ...headMap.keys()]));

  const rows = [];
  const counts = {
    REGRESSION: 0,
    STATUS_CHANGE: 0,
    DRIFT: 0,
    GAIN: 0,
    CELL_ADDED: 0,
    CELL_REMOVED: 0,
    UNCHANGED: 0,
  };

  for (const cellId of allIds) {
    const b = baseMap.get(cellId);
    const h = headMap.get(cellId);
    const bp = peakErrorOf(b);
    const hp = peakErrorOf(h);
    const delta = bp !== null && hp !== null ? hp - bp : null;
    const { maxIncrease, maxDecrease } = metricDeltaExtremes(b, h);

    const baseKeys = new Set(Object.keys(b?.gated ?? {}));
    const headKeys = new Set(Object.keys(h?.gated ?? {}));
    const removedMetrics = b && h ? Array.from(baseKeys).filter((k) => !headKeys.has(k)).sort() : [];
    const addedMetrics = b && h ? Array.from(headKeys).filter((k) => !baseKeys.has(k)).sort() : [];
    const baseCoverage = b?.coverage?.class ?? null;
    const headCoverage = h?.coverage?.class ?? null;
    const coverageChanged = Boolean(b && h && baseCoverage !== headCoverage);
    const coverageRegressed = Boolean(
      b && h && baseCoverage === "in_profile" && headCoverage === "outside_profile",
    );
    const {
      regressed: regressedMetrics,
      recovered: recoveredMetrics,
      otherChanged: otherStatusMetrics,
    } = metricStatusChanges(b, h);

    let category = "UNCHANGED";
    if (!b && h) category = "CELL_ADDED";
    else if (b && !h) category = "CELL_REMOVED";
    else if (b.verdict === "PASS" && h.verdict === "FAIL") category = "REGRESSION";
    else if (regressedMetrics.length > 0) category = "REGRESSION";
    else if (
      b.verdict === "FAIL" &&
      h.verdict === "FAIL" &&
      ((delta !== null && delta > 0.01) || (maxIncrease !== null && maxIncrease > 0.01))
    )
      category = "REGRESSION";
    else if (removedMetrics.length > 0 || coverageRegressed) category = "REGRESSION";
    else if (
      b.verdict !== h.verdict ||
      recoveredMetrics.length > 0 ||
      otherStatusMetrics.length > 0 ||
      coverageChanged ||
      addedMetrics.length > 0
    )
      category = "STATUS_CHANGE";
    else if (
      (delta !== null && delta >= DRIFT_THRESHOLD) ||
      (maxIncrease !== null && maxIncrease >= DRIFT_THRESHOLD)
    )
      category = "DRIFT";
    else if (
      (delta !== null && delta <= -DRIFT_THRESHOLD) ||
      (maxDecrease !== null && maxDecrease <= -DRIFT_THRESHOLD)
    )
      category = "GAIN";

    const sortDelta =
      category === "REGRESSION" &&
      (delta === null || delta < 0.01) &&
      maxIncrease !== null &&
      maxIncrease > 0.01
        ? maxIncrease
        : delta !== null && Math.abs(delta) >= DRIFT_THRESHOLD
          ? delta
          : category === "DRIFT"
            ? maxIncrease
            : category === "GAIN"
              ? maxDecrease
              : delta;

    const notes = [];
    if (regressedMetrics.length > 0) {
      notes.push(`metric PASS → FAIL: ${formatCodeList(regressedMetrics)}`);
    }
    if (recoveredMetrics.length > 0) {
      notes.push(`metric FAIL → PASS: ${formatCodeList(recoveredMetrics)}`);
    }
    if (otherStatusMetrics.length > 0) {
      notes.push(`metric status changed: ${formatCodeList(otherStatusMetrics)}`);
    }
    if (coverageChanged) {
      const bCov = baseCoverage ? `\`${escapeMdCodeSpan(baseCoverage)}\`` : "∅";
      const hCov = headCoverage ? `\`${escapeMdCodeSpan(headCoverage)}\`` : "∅";
      notes.push(`coverage: ${bCov} → ${hCov}`);
    }
    if (removedMetrics.length > 0) {
      notes.push(`removed metrics: ${formatCodeList(removedMetrics)}`);
    }
    if (addedMetrics.length > 0) {
      notes.push(`added metrics: ${formatCodeList(addedMetrics)}`);
    }

    counts[category] += 1;
    if (category !== "UNCHANGED") {
      rows.push({
        cellId,
        category,
        baseVerdict: b?.verdict ?? "∅",
        headVerdict: h?.verdict ?? "∅",
        basePeak: bp,
        headPeak: hp,
        delta: sortDelta,
        notes: notes.join("; "),
      });
    }
  }

  rows.sort((a, b) => {
    const c = CATEGORY_ORDER[a.category] - CATEGORY_ORDER[b.category];
    if (c !== 0) return c;
    return Math.abs(b.delta ?? 0) - Math.abs(a.delta ?? 0);
  });

  const lines = [
    "<!-- frontier-calibration-pr-preview -->",
    `### Frontier E2E Calibration Accuracy Preview (\`${safeSha}\`)`,
    "",
    `- **Claimed Cells:** ${headPass}/${headTotal} PASS`,
    `- **Summary:** REGRESSION=${counts.REGRESSION} · STATUS_CHANGE=${counts.STATUS_CHANGE} · DRIFT=${counts.DRIFT} · GAIN=${counts.GAIN} · ADDED=${counts.CELL_ADDED} · REMOVED=${counts.CELL_REMOVED}`,
    `- **Interactive Dashboard Diff:** [Open PR #${safePrNumber} Calibration Diff](${deepLink})`,
    "",
  ];

  if (rows.length === 0) {
    lines.push(
      `No calibration regressions, coverage changes, removed metrics, or accuracy deltas (≥0.5%) detected relative to \`${safeBaseRef}\`.`,
    );
  } else {
    lines.push("| Category | Cell ID | Verdict | Base Peak | Head Peak | Delta | Details |");
    lines.push("| :--- | :--- | :--- | ---: | ---: | ---: | :--- |");
    for (const r of rows) {
      const deltaStr =
        r.delta === null ? "—" : `${r.delta >= 0 ? "+" : ""}${(r.delta * 100).toFixed(2)}%`;
      lines.push(
        `| \`${escapeMdCodeSpan(r.category)}\` | \`${escapeMdCodeSpan(r.cellId)}\` | ${escapeMdCell(r.baseVerdict)} → ${escapeMdCell(r.headVerdict)} | ${fmtPct(r.basePeak)} | ${fmtPct(r.headPeak)} | ${deltaStr} | ${r.notes || "—"} |`,
      );
    }
  }

  return lines.join("\n") + "\n";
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
  let base = null;
  if (args.base && fs.existsSync(args.base)) {
    try {
      base = JSON.parse(fs.readFileSync(args.base, "utf8"));
    } catch {
      base = null;
    }
  }
  const head = JSON.parse(fs.readFileSync(args.head, "utf8"));
  const md = generatePrDiffMarkdown(base, head, {
    prNumber: args.pr ?? "0",
    sha: args.sha ?? "head",
    previewUrl: args["preview-url"] ?? "",
    baseRef: args["base-ref"] ?? "main",
  });
  if (args.output) {
    fs.writeFileSync(args.output, md);
  } else {
    process.stdout.write(md);
  }
}

import React, { useEffect, useMemo, useState } from "react";
import {
  EmptyState,
  StatusBadge,
  TabNav,
  TopBar,
  useThemeMode,
  useUrlQueryState,
} from "@frontier/ui-shared";
import { diffDatasets } from "./data/diff";
import { loadHistoryIndex, loadSnapshot, parseUploadedReadings } from "./data/loader";
import type {
  CalibrationDataset,
  RawScenarioMatrix,
  SnapshotManifest,
} from "./data/types";
import { OverviewView } from "./views/OverviewView";
import { MatrixView } from "./views/MatrixView";
import { CellInspector } from "./views/CellInspector";
import { ModePoolsView } from "./views/ModePoolsView";
import { DiffView } from "./views/DiffView";

type CalTab = "overview" | "matrix" | "modes" | "diff";

export const App: React.FC = () => {
  const { mode, resolvedTheme, setMode } = useThemeMode();
  const [query, updateQuery, resetQuery] = useUrlQueryState({
    tab: "matrix",
    branch: "latest",
    base: "latest",
    head: "latest",
    cell: "",
    arch: "ALL",
    gate: "ALL",
    coverage: "ALL",
    verdict: "ALL",
    search: "",
  });

  const [snapshots, setSnapshots] = useState<SnapshotManifest[]>([]);
  const [dataset, setDataset] = useState<CalibrationDataset | null>(null);
  const [rawMatrix, setRawMatrix] = useState<RawScenarioMatrix | undefined>(undefined);
  const [baseDataset, setBaseDataset] = useState<CalibrationDataset | null>(null);
  const [headDataset, setHeadDataset] = useState<CalibrationDataset | null>(null);
  const [uploadedName, setUploadedName] = useState<string>("");
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [baseLoadError, setBaseLoadError] = useState<string | null>(null);
  const [headLoadError, setHeadLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const index = await loadHistoryIndex();
        if (!active) return;
        setSnapshots(index.snapshots);
      } catch {
        // Fallback silently when running without history/index.json
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    loadSnapshot(query.branch || "latest")
      .then(({ dataset: ds, rawMatrix: mat }) => {
        if (!active) return;
        setDataset(ds);
        setRawMatrix(mat);
        if (!query.base || query.base === query.branch) {
          setBaseDataset((prev) => prev ?? ds);
        }
        if (query.head !== "uploaded" && (!query.head || query.head === query.branch)) {
          setHeadDataset((prev) => prev ?? ds);
        }
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [query.branch]);

  useEffect(() => {
    if (!query.base || query.base === query.branch) {
      if (dataset) setBaseDataset(dataset);
      setBaseLoadError(null);
      return;
    }
    let active = true;
    setBaseLoadError(null);
    loadSnapshot(query.base)
      .then(({ dataset: ds }) => {
        if (active) setBaseDataset(ds);
      })
      .catch((err) => {
        if (active) {
          setBaseDataset(null);
          setBaseLoadError(
            `Unable to load base snapshot '${query.base}': ${err instanceof Error ? err.message : String(err)}`,
          );
        }
      });
    return () => {
      active = false;
    };
  }, [query.base, query.branch, dataset]);

  useEffect(() => {
    if (query.head === "uploaded") {
      if (!uploadedName) {
        setHeadDataset(null);
        setHeadLoadError(
          "Uploaded snapshot is not persisted across page reloads. Please re-upload your local published_readings.json file.",
        );
      }
      return;
    }
    if (!query.head || query.head === query.branch) {
      if (dataset) setHeadDataset(dataset);
      setHeadLoadError(null);
      return;
    }
    let active = true;
    setHeadLoadError(null);
    loadSnapshot(query.head)
      .then(({ dataset: ds }) => {
        if (active) setHeadDataset(ds);
      })
      .catch((err) => {
        if (active) {
          setHeadDataset(null);
          setHeadLoadError(
            `Unable to load head snapshot '${query.head}': ${err instanceof Error ? err.message : String(err)}`,
          );
        }
      });
    return () => {
      active = false;
    };
  }, [query.head, query.branch, dataset, uploadedName]);

  const activeTab: CalTab =
    query.tab === "overview" ||
    query.tab === "matrix" ||
    query.tab === "modes" ||
    query.tab === "diff"
      ? query.tab
      : "matrix";

  const selectedCell = useMemo(
    () => dataset?.cells.find((c) => c.cellId === query.cell) ?? null,
    [dataset, query.cell],
  );

  const diffResult = useMemo(() => {
    if (!baseDataset || !headDataset) return null;
    return diffDatasets(baseDataset, headDataset);
  }, [baseDataset, headDataset]);

  const activeManifest = snapshots.find((s) => s.id === (query.branch || "latest"));

  const handleUploadFile = async (file: File) => {
    setUploadError(null);
    try {
      const text = await file.text();
      const parsed = parseUploadedReadings(text, rawMatrix);
      setHeadDataset(parsed);
      setUploadedName(file.name);
      setHeadLoadError(null);
      updateQuery({ head: "uploaded", tab: "diff" });
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleInspectFromOtherTab = (cellId: string) => {
    updateQuery({ tab: "matrix", cell: cellId });
  };

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      <TopBar
        brandTitle="Frontier"
        brandSubtitle="E2E Accuracy Calibration"
        themeMode={mode}
        onThemeChange={setMode}
        rightSlot={
          <div style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 12.5, color: "var(--fr-text-secondary)" }}>Snapshot:</span>
            <select
              aria-label="Snapshot selector"
              className="fr-select"
              value={query.branch || "latest"}
              onChange={(e) => updateQuery({ branch: e.target.value })}
            >
              {snapshots.length > 0 ? (
                snapshots.map((snap) => (
                  <option key={snap.id} value={snap.id}>
                    {snap.label}
                  </option>
                ))
              ) : (
                <option value="latest">latest</option>
              )}
            </select>
          </div>
        }
      />

      <TabNav<CalTab>
        activeTab={activeTab}
        onChange={(tab) => updateQuery({ tab })}
        tabs={[
          { id: "overview", label: "Overview" },
          {
            id: "matrix",
            label: "Scenario Matrix",
            badge: dataset ? String(dataset.summary.totalCells) : undefined,
          },
          {
            id: "modes",
            label: "DP×PP Mode Pools",
            badge: dataset
              ? String(dataset.cells.filter((c) => c.gate === "dp_pp_pairs").length)
              : undefined,
          },
          { id: "diff", label: "Branch / PR Diff" },
        ]}
        rightSlot={
          activeManifest && (
            <div style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 12 }}>
              <StatusBadge label={activeManifest.commitSha} tone="info" />
              <span className="fr-mono" style={{ color: "var(--fr-text-muted)" }}>
                {activeManifest.timestamp.slice(0, 19).replace("T", " ")} UTC
              </span>
            </div>
          )
        }
      />

      <main
        style={{
          maxWidth: "1440px",
          width: "100%",
          margin: "0 auto",
          padding: "18px 24px 36px",
          flex: 1,
        }}
      >
        {loading && !dataset ? (
          <EmptyState title="Loading calibration snapshot..." />
        ) : error ? (
          <EmptyState title="Unable to load calibration data" description={error} tone="error" />
        ) : !dataset ? (
          <EmptyState title="No calibration snapshot available" />
        ) : (
          <>
            {dataset.description && (
              <p
                style={{
                  margin: "0 0 14px",
                  padding: "9px 12px",
                  borderRadius: 8,
                  borderLeft: "3px solid var(--fr-accent)",
                  backgroundColor: "var(--fr-surface)",
                  fontSize: "12.5px",
                  color: "var(--fr-text-secondary)",
                }}
              >
                <strong>{dataset.platform}</strong> · {dataset.description}
              </p>
            )}

            {activeTab === "overview" && (
              <OverviewView
                dataset={dataset}
                history={snapshots}
                onInspectCell={handleInspectFromOtherTab}
                resolvedTheme={resolvedTheme}
              />
            )}

            {activeTab === "matrix" && (
              <div style={{ display: "flex", gap: "16px", alignItems: "flex-start" }}>
                <MatrixView
                  dataset={dataset}
                  selectedCellId={query.cell || null}
                  onSelectCell={(cellId) => updateQuery({ cell: cellId })}
                  filters={{
                    arch: query.arch,
                    gate: query.gate,
                    coverage: query.coverage,
                    verdict: query.verdict,
                    search: query.search,
                  }}
                  onFilterChange={(patch) => updateQuery(patch)}
                  onResetFilters={() =>
                    updateQuery({
                      arch: "ALL",
                      gate: "ALL",
                      coverage: "ALL",
                      verdict: "ALL",
                      search: "",
                    })
                  }
                />
                {selectedCell && (
                  <CellInspector
                    cell={selectedCell}
                    onClose={() => updateQuery({ cell: "" })}
                    resolvedTheme={resolvedTheme}
                  />
                )}
              </div>
            )}

            {activeTab === "modes" && (
              <ModePoolsView
                dataset={dataset}
                onInspectCell={handleInspectFromOtherTab}
                resolvedTheme={resolvedTheme}
              />
            )}

            {activeTab === "diff" && (
              <DiffView
                baseLabel={
                  snapshots.find((s) => s.id === query.base)?.label ?? query.base ?? "latest"
                }
                headLabel={
                  query.head === "uploaded"
                    ? uploadedName || "uploaded.json"
                    : snapshots.find((s) => s.id === query.head)?.label ?? query.head ?? "latest"
                }
                diff={diffResult}
                snapshots={snapshots}
                baseId={query.base || "latest"}
                headId={query.head || "latest"}
                onChangeBase={(base) => updateQuery({ base })}
                onChangeHead={(head) => updateQuery({ head })}
                onUploadFile={handleUploadFile}
                uploadError={uploadError}
                loadError={
                  [baseLoadError, headLoadError].filter(Boolean).join(" | ") || null
                }
              />
            )}

            {/* Reset unused warning */}
            <span style={{ display: "none" }} data-reset={typeof resetQuery} />
          </>
        )}
      </main>
    </div>
  );
};

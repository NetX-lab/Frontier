# Frontier WebUI (`ui/`)

Decoupled dual-track WebUI for **Frontier** (`pre-release-v0.4`), keeping Frontier's Conda environment (`environment.yml`) unmodified and adding only an opt-in runtime timeline hook in `frontier/` (inactive unless `FRONTIER_RUNTIME_TIMELINE=1`).

## Architecture

```text
ui/
├── shared/          # @frontier/ui-shared — AISim-style layout kit (React, TS, Tailwind, tree-shaken ECharts)
├── calibration/     # @frontier/calibration — Track A static GitHub Pages developer calibration dashboard
└── studio/
    ├── web/         # @frontier/studio — Track B Prometheus-style telemetry explorer, live runtime & config studio SPA
    └── server/      # FastAPI + Uvicorn backend (`frontier-ui` CLI, optional extra)
```

## Quick Start

### 1. Install Frontend Workspace Dependencies

```bash
cd ui
npm install
```

### 2. Track A — Developer Calibration Dashboard (`ui/calibration/`)

Reads checked-in `tests/comparison/e2e_gate/cases/{published_readings,scenario_matrix}.json` and builds a static SPA (`<350 KB` gzip) for GitHub Pages and per-PR previews.

```bash
# Development server (auto-syncs latest e2e_gate JSONs)
cd ui && npm run dev:calibration

# Production static build
cd ui && npm run build:calibration
```

Features:
- **Overview**: Claimed H200 cells, pass rate, `in_profile` coverage, peak gated error, per-case error/pass chart, snapshot history trend, and priority triage table.
- **Scenario Matrix**: Collapsible 6-case / 22-cell 10%-gate heatmap (`<5%` green, `5–10%` amber, `>10%` crimson), mandatory `OUT!` badges for `outside_profile` cells, `†` flags for ungated DP×PP reference modes, and excluded-cell toggle.
- **Cell Inspector & DP×PP Mode Pools**: Hardware/topology provenance, SHA-256 digests, `coverage.gaps`, and phase-mode window share vs. `≥20` gated pair pools.
- **Branch / PR Diff**: Snapshot-to-snapshot or local drag-and-drop `published_readings.json` comparator classifying `REGRESSION`, `STATUS_CHANGE`, `DRIFT`, `GAIN`, `CELL_ADDED`, `CELL_REMOVED`.

GitHub Actions workflows (requires Repository Settings → Pages → Source = **GitHub Actions**):
- `.github/workflows/calibration-pages.yml` (2-job pipeline: `build-and-push` archives daily/`main` snapshots to persistent `gh-pages:/e2e-accuracy`, followed by serialized `deploy` via `actions/upload-pages-artifact` + `actions/deploy-pages`)
- `.github/workflows/calibration-pr-preview.yml` (read-only PR test gate running Track A shared + calibration Vitest suites)
- `.github/workflows/calibration-pr-preview-publish.yml` (trusted 2-job `workflow_run` publisher: `build-and-push` corroborates the open same-repo PR via GitHub API, extracts verified regular JSON blobs directly from immutable `pr.head.sha`/`pr.base.sha` Git objects, validates via `validate-data.mjs`, builds `/pr-<num>/e2e-accuracy/` from `main`, and pushes to `gh-pages`; serialized `deploy` exports latest `gh-pages` HEAD to GitHub Pages Actions and posts the PR diff comment)

### 3. Track B — Local Telemetry Explorer, Live Runtime & Config Studio (`ui/studio/`)

Install the optional Python UI dependencies without modifying `environment.yml`:

```bash
pip install -e ".[ui]"
cd ui && npm run build:studio
```

Launch the single-port server over any existing `outputs/` directory (loopback by default; non-loopback binds require `--allow-remote` and `--auth-token` / `FRONTIER_STUDIO_AUTH_TOKEN`):

```bash
frontier-ui --outputs-dir outputs/ --host 127.0.0.1 --port 8080
```

For hot-reloading frontend development alongside the FastAPI backend:

```bash
frontier-ui --outputs-dir outputs/ --port 8080 --no-open
cd ui && npm run dev:studio
```

Workspaces:
1. **Telemetry & Result Explorer (Default)**: Prometheus-style dimensional label selector (`sys_arch`, `cluster_role`, `replica_id`, `stage_id`), LTTB-downsampled synchronized time series, decomposed TTFT/TPOT bottleneck attribution & CDF overlays, SLA-aware multi-run Pareto curves (`$/GPU-hr`), paginated `request_metrics.csv` table, and Perfetto `chrome_trace.json` download.
2. **Live Runtime**: Incremental simulated-time SSE and persisted timeline viewer for arrival demand, waiting/running queues, prefix cache hit rate, windowed TTFT/TPOT, and request/token throughput across roles and replicas.
3. **Preset & Config Studio**: Loads `examples/architecture/**/*.sh` presets, reflects all `frontier.config.flat_dataclass` fields at runtime, enforces `frontier/config/release_guards.py` invariants inline, checks `data/profiling/` tables and CC backend prerequisites, previews serving topology & GPU counts, and supports **Copy CLI Cmd**, **Dummy Check**, and **Run Sim**.
4. **Run Monitor & History**: Async job queue with live SSE terminal logs, cancellation, one-click inspection, and side-by-side `config.json` diffs.

## Running Tests

```bash
# Frontend Vitest suites (shared + calibration + studio)
cd ui && npm run test && npm run typecheck

# Backend pytest suite (LTTB benchmark, indexer, live runtime, flat_dataclass reflection, release_guards, API & security)
pytest tests/ui/ -v
```

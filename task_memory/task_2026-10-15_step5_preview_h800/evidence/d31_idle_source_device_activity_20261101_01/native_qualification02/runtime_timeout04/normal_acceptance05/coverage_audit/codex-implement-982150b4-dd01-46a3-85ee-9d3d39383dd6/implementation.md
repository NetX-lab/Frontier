**1. Assignment and outcome**

Implemented the terminal audit for one prepared observer case. Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Writes were confined to the assigned `tests/integration/step5_pd` directory, the assigned `coverage_audit` evidence directory, and explicitly writable execution-context scratch.

Read the analyzer decision first, the applicable root AGENTS.md instructions, the relevant requirements/plan sections, the prepared observer and initializer record formats, and the frozen runtime selection, routing, feature, registry, and pricing contracts. No applicable CLAUDE.md was found along the inspected instruction paths.

The audit consumes a supplied root and case, checks strict terminal execution and the exact 128-request identity/token population, reconstructs MoE demands for every reached group, joins them to globally deduplicated successful queries, reconciles model loads with this generation's initialization records, reports cache SHA changes, and gives all 29 historical keys one disposition. FAILED/UNVERIFIED runs retain prefix evidence without a coverage claim. Final acceptance remains with Claude.

No observer, Simulator, fit, prediction, profiling CSV read, GPU operation, network operation, Git operation, commit, or task-record update was performed.

**2. Changes**

All three source files are new:

- [position_coverage_audit.py](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/position_coverage_audit.py:154): terminal checks, request verification, retained-prefix handling, global semantic joins, concrete unmatched demands, historical dispositions, cache reporting, and JSON/Markdown CLI output. Exit 0 requires a full pass; otherwise exit 1.
- [position_coverage_support.py](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/position_coverage_support.py:82): read-only persisted-model inspection and inventory reconciliation. `semantic_demands` reuses Frontier's position counts, contiguous EP ownership, feature contracts, operator applicability, layer contracts, and native model selection. Registry initialization does not construct the training manager or create cache directories.
- [test_position_coverage_audit.py](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/test_position_coverage_audit.py:178): constructed H32/H64 complete runs, gating-name normalization, missing-demand detection, identity and strict-condition failures, warm embedded count pairs, serialization changes, unfinished streams, malformed retained streams, and the actual H64 rejected prefix.

The census module's balanced runner was not reused. Its frozen `CurveCoveragePredictor` and `source_counts` helpers were reused. Repeated semantic signatures share successful evidence while every EP participant, required layer, and reached group remains represented. Lane live rows come from `query_lens`; the observer's whole-source live total is retained separately.

A cold normal initialization can record separate count calls that a warm duration/count pair load bypasses. The audit accepts that explanation only through a matching embedded count identity. Cache byte changes are reported independently and are not inferred to be fits.

Validation artifacts were written under:
`task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/normal_acceptance05/coverage_audit`.

Every output directory below contains `coverage_audit.json` and `coverage_audit.md`: `retained_h64`, `retained_h64_final`, `fixture_complete_h32`, `fixture_complete_h64`, and `fixture_missing_h32`. The final machine-readable verification record is [verification_summary.json](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/normal_acceptance05/coverage_audit/verification_summary.json).

The reported pre-existing untracked `attention_census.py`, the existing assignment artifact, unrelated work, frozen source, and observer roots were preserved.

**3. Verification**

Final verification used Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, cwd `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, `ulimit -Sv 31457280`, `PYTHONDONTWRITEBYTECODE=1`, single-thread OPENBLAS/OMP/MKL/NUMEXPR, and the frozen tree on PYTHONPATH. Tests explicitly verify the imported Frontier config-module path.

Executed regression command:

```bash
PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify \
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
TMPDIR=/data/ycfeng/tmp/codex-implement/982150b4-dd01-46a3-85ee-9d3d39383dd6 \
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest \
/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/test_position_coverage_audit.py \
-q -p no:cacheprovider \
--basetemp /data/ycfeng/tmp/codex-implement/982150b4-dd01-46a3-85ee-9d3d39383dd6/pytest-position-coverage07
```

Expected: all checks pass. Observed: **PASS — 18 passed in 62.10 seconds, exit 0**.

Standalone CLI checks also passed their expected-result assertions. Their exact argument arrays are retained in `verification_summary.json`:

| Input | Expected and observed exit | Observed result |
| --- | --- | --- |
| Actual retained H64 rejected prefix | 1 | FAIL report, no coverage claim; 1 group, 8 successful position calls, 44 retained rows, 43 unique successes, 1 rejection; 29 dispositions: 1 reached-reject, 28 not-reached |
| Constructed complete H32 | 0 | PASS; 4 groups, zero unmatched demands; 5 reached-success, 24 not-reached |
| Constructed complete H64 | 0 | PASS; 4 groups, zero unmatched demands; 7 reached-success, 22 not-reached |
| Constructed complete H32 with one missing layer query | 1 | FAIL; 16 unmatched participant/group demands; all three dispositions present: 4 reached-success, 1 reached-reject, 24 not-reached |

All final reports contain exactly 29 dispositions. Their Markdown reports are approximately 207–221 words. All three source files parse successfully and remain below the module-size limit.

Development failures were corrected: the initial counts implementation attempted to slice Frontier's count mapping; it now indexes expert IDs as the existing census does. Frozen-tree provenance reporting initially assumed a package `__file__`; Frontier is a namespace package there, so the report now records package paths and the concrete config-module file. Two edit attempts using relative paths from the frozen cwd failed before writing; subsequent edits used absolute working-root paths. The final frozen-tree regression and CLI checks cover the corrected files.

The requested `/data/ycfeng/tmp/d31_accept05/` scratch location returned `Read-only file system`; its attempted pytest run produced setup errors. Validation then used the execution context's explicitly authorized writable scratch. No files were created at the unavailable location.

**4. Remaining work and decisions for Claude**

No implementation blocker remains. This executor did not audit a completed new-generation observer result. Current-generation actual coverage must be established by consuming its terminal artifacts with the delivered command.

The following command is provided for that consumption and was **NOT_RUN** against the current observer root:

```bash
(
  cd /data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
  ulimit -Sv 31457280
  env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify \
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1 \
    TMPDIR=/data/ycfeng/tmp/codex-implement/982150b4-dd01-46a3-85ee-9d3d39383dd6 \
    timeout 600s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
    /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/position_coverage_audit.py \
    --root /data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04 \
    --case h200_32 \
    --missing-keys /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_scheduler_geometry_20261101_01/missing_key_causes01/missing_key_causes01.json \
    --output-dir /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/normal_acceptance05/coverage_audit/h200_32_terminal
)
```

For H64, change the case and output-directory suffix to `h200_64`.

One disposition detail is explicit for review: a reached demand lacking successful support is labeled `reached-reject` with `disposition_basis=audit_missing_support`. This means the audit rejected its coverage evidence; it does not invent a predictor exception. Actual runtime rejections retain their original error and metadata.

If Claude requires validation specifically under `/data/ycfeng/tmp/d31_accept05/`, that path needs a writable mount or directory prerequisite. The completed checks already ran within the approved execution-context scratch.

**5. Review handoff**

Inspect the global successful-query join, per-layer and EP-participant preservation, lane-local live-row recovery, native/model identity comparisons, and embedded count-pair reconciliation. Rerun the 18-test command and then the terminal audit independently for each accepted case.

Synthetic model artifacts contain identity metadata only; their PASS results validate audit joins, not measured model quality. The actual retained H64 data proves rejected-prefix handling only. The old packet lacks this generation's normal cache and external05 receipts, which are reported as unavailable.

The conclusion remains limited to the audited case's exercised schedule. Not-reached keys are never counted as executed success. H64 heldout quality rejection, unsupported active 1/1 keys, allowed non-exact active predictions, and diagnostic request metrics retain their specified meanings. This work does not close clean G/E, authorize routing changes, publish prices, or assert Claude's acceptance.

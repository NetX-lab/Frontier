# D31.11b: single-kernel MoE observation admission

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record the scoped implementation, final CPU checks and receipt-regeneration dependency. |

## Scope and result

Implemented the confirmed D31.11b plan in five Python files. No commit, production-source edit, GPU/platform/cloud/SSH operation or raw-CSV restoration access was performed. Existing unrelated changes were preserved; shared requirements, plan and progress files were not edited by this subagent.

Admission remains subject to the existing finite-statistic, duration-statistic, sample-count and kernel-count checks. The quality branch accepts CV <= max_cv, or exactly one kernel with median < single_kernel_median_ms and std <= single_kernel_max_std_ms. Defaults/ceilings are 0.05, 0.010 ms and 0.001 ms. CV remains std/mean; the duration threshold uses median, not mean. The CV branch takes precedence when both branches pass.

Analysis records quality_policy in summary.json, admission in observations.csv, observation_admission in heldout_predictions.csv, and actual_mean_ms/actual_std_ms in both observation outputs. Qualified fitting loads the analysis policy and rejects different generation policies. The consumer requires the exported receipt policy, records single_kernel_std_observations per partition and overall, and keeps maximum_cv diagnostic-only.

## Environment and exact verification

- Working directory: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
- Python executable: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`; Python 3.10.6.
- Virtual-memory soft limit: 31,457,280 KiB; CPU-only tests; bytecode writes disabled with `-B`.
- Temporary files: `TMPDIR=/data/ycfeng/tmp/opencode-v2-tmp/opencode`.

The exact shell command was run for each iteration from the working directory above:

```bash
ulimit -Sv 31457280; TMPDIR=/data/ycfeng/tmp/opencode-v2-tmp/opencode timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_curve_analysis.py tests/unit/test_step5_moe_qualified_models.py
```

| Iteration | Expected result | Observed result | Verdict |
| --- | --- | --- | --- |
| Initial implementation | Both modules collect and all assertions pass | Exit 2; one collection error in 2.94 s: `moe_qualified_models.py:361: IndentationError: unexpected indent` | FAIL; corrected the introduced indentation, including the consumer statement |
| After indentation correction | Existing and newly requested tests pass | Exit 0; 58 passed in 15.18 s | PASS |
| Final bytes, including consumer regression checks | Both modules pass, including actual consumer branch reporting and missing-policy rejection | Exit 0; 60 passed in 16.17 s | PASS |

The final checks cover both CUDA_EVENT and KERNEL_ONLY; inclusive CV/std boundaries and the strict median boundary; two-kernel rejection; invalid-statistic/sample/kernel rejection; opposite mean/median threshold sides; CV precedence; new-branch rows entering the real shared fit while rejected and heldout rows remain excluded; paired-count conflict before fitting; finite/positive/ceiling CLI validation; default and stricter policy serialization; qualified-fit policy reuse and stricter-policy rejection; generation-policy mismatch; old-summary rejection; and consumer receipt-policy enforcement/branch counts.

The dedicated grep tool searched `tests/` with pattern `moe_curve_analysis|moe_qualified_models` and include `*.py`. The only matching unit-test files were the two tested above; no additional importing unit-test file required execution.

```bash
git diff --check -- tests/integration/step5_pd/moe_curve_analysis.py tests/integration/step5_pd/moe_qualified_models.py tests/unit/test_step5_moe_curve_analysis.py tests/unit/test_step5_moe_qualified_models.py task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py
```

Observed: exit 0, no output. PASS.

Exact owned-code output from `git diff --stat --` followed by the same five paths:

```text
 .../verify_consumer01.py                           |   8 +-
 tests/integration/step5_pd/moe_curve_analysis.py   |  36 +++--
 tests/integration/step5_pd/moe_qualified_models.py |   9 +-
 tests/unit/test_step5_moe_curve_analysis.py        | 149 ++++++++++++++++++++-
 tests/unit/test_step5_moe_qualified_models.py      | 118 +++++++++++++++-
 5 files changed, 301 insertions(+), 19 deletions(-)
```

## Limits and handoff

No functional deviation from the confirmed plan. Two cheap consumer regression cases were added to the requested qualified-model test file because that script was otherwise outside pytest's import coverage. The initial indentation error was corrected before acceptance.

Native data was not reanalyzed and no input, model or price was republished. Old analysis summaries must be regenerated. The existing `evidence/d31_qualified_moe_inputs_20261031/export_qualified_frames01.py:87-94` does not copy quality_policy into exported receipts; that exporter is outside the delegated edit scope. The parent must carry the regenerated analysis policy into new export receipts before running the consumer. CPU fixtures that mimic native wire fields do not constitute measured latency or numerical-accuracy evidence.

The final handoff read confirms that the parent independently synchronized the current plan's next-action paragraph with D31.11b; no shared-document edit was needed from this subagent. The scoped progress checkpoint is `evidence/d31_single_kernel_admission_20261101_01/check_progress01.md`. Both new evidence documents are ignored by `.gitignore:171:task_memory/*`; they exist locally but require explicit parent staging if committed.

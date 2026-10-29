# Test report: measured Step PREFILL graph-family correction

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record reviewed selector/initialization correction and actual DES closure; complete affected regression and 77-case results. |

## Scope and revision

D31 Item 4 step 4, design_dp_wave_tail.md section 8. Baseline is 26cc28ea.
The candidate is that revision plus the exact two-file core.patch in
`evidence/d31_item4_family_fix_20261029/`. The verification worktree is
`/data/ycfeng/Frontier/.worktrees/step5-d31-family-candidate`, with only the two
core edits during runtime verification. The source review found no remaining
blocker after adding independent PREFILL compute-family initialization.

The shared manager now trains measured PREFILL captured non-attention operators
from PREFILL's own configured inputs and physical contracts. The predictor selects
KERNEL_ONLY for bound FULL/PIECEWISE PREFILL forwards, including EP source batches.
Actual NONE retains the previous eager policy. Step attention still selects its
independent inclusive graph-root family. No host cadence, collective, routing,
configuration or profiling values change. No whole-step table is read (D31.10).

## Environment and exact commands

CPU only, working directory `/data/ycfeng/Frontier/.worktrees/step5-preview` unless
stated. Runtime Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`,
Python 3.10.6. Fidelity also uses Python 3.10.6 via `/data/ycfeng/envs/frontier-py310/bin/python`.
`ulimit -v 31457280`; TMPDIR and FRONTIER_TMP_ROOT `/data/ycfeng/tmp`;
PYTHONDONTWRITEBYTECODE=1; OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1.
Fidelity uses new output paths and new worktree caches; no existing cache is removed.

- Baseline affected checks, cwd `step5-d31-family-base-26cc28e`:
  `timeout 600s <runtime-python> -m pytest tests/unit/test_measurement_family_selector.py tests/unit/test_step5_measured_manager.py tests/unit/test_step5_mrv2_forward.py tests/unit/test_step5_mrv2_inputs.py tests/unit/test_step5_dp_dummy_pacing.py tests/unit/test_step5_measured_cost.py tests/unit/test_step5_measured_public_predictor.py --basetemp /data/ycfeng/tmp/d31_pytest/family_base -p no:cacheprovider -p no:logging -q --tb=short`.
- Candidate affected checks: the same command without `test_step5_measured_manager.py`,
  with basetemp `/data/ycfeng/tmp/d31_pytest/family_candidate`; manager and new selector
  regressions are run separately with recorded commands in the evidence receipts.
- Actual DES: `timeout 300s <runtime-python> -B /data/ycfeng/tmp/d31_item4_20261029/family_fix/dummy_forward_components.py actual_des02`.
  PYTHONPATH is the candidate worktree; W&B logging is disabled. This reuses the
  retained 16-request trace and existing wave options/cache copied into a new scratch output.
- Arithmetic: `timeout 60s <runtime-python> /data/ycfeng/tmp/d31_item4_20261029/family_fix/check_actual_des.py`.
- Fidelity, each side: `timeout 3600s <fidelity-python> tests/e2e/refactor_fidelity/run_matrix.py run --repo-root <worktree> --label <baseline|candidate> --output-root /data/ycfeng/tmp/d31_item4_family_fidelity --python-bin <fidelity-python> --jobs 4`.
  Baseline worktree `step5-d31-family-base-26cc28e`; candidate `step5-d31-family-candidate`.

## Actual DES results

Expectation: the first all-dummy DP4 FULL forward uses KERNEL_ONLY non-attention
prices, preserves all attention-root identities, and closes to its executed
attention/dense/88-MoE component sum. This is a diagnostic, not E2E acceptance.

| Component | Actual ms |
| --- | ---: |
| Attention scope including norm/TP | 3.982125526156 |
| Four dense FFNs | 0.116856635460 |
| MoE pre-dispatch | 3.541086610339 |
| Dispatch | 8.728451257944 |
| Routed compute | 10.368313941705 |
| Combine | 4.579379057884 |
| Post-combine | 0.915952016747 |
| Sum | 32.232165046235 |
| Observed stage | 32.232165046237 |

PASS: four lane stages complete; 92 attention layers and 88 MoE waves; closure
error 1.8829382497642655e-12 ms. All 92 attention-root price/type/model-identity
records are identical to the retained baseline. Native all-dummy diagnostic mean
32.091950 ms; signed error +0.140215046237 ms; relative error +0.436916567%.
The previous stage was 112.340444341964 ms. No observation is used as a price.

First checker attempt failed with sum 32.117027901351 ms: it read dense post-attention
from the attention-only query, which deliberately has include_ffn=False. The
second diagnostic observes the actual dense predictor calls at schedule_layer_wave.
It changes no simulator value; the stage duration is identical on both runs.
Original failure log is retained. No residual factor or extra wait was introduced.

## Regression and fidelity status

- Baseline affected suite: 200 passed, 7 failed in 211.13 s. All seven are the
  already deferred measurement-family selector failures. The set remains a baseline,
  not a passing suite.
- Selector regression: corrected test fixtures expose 9 target failures and 18
  passing controls on baseline. Initial missing cache-format fixture errors are
  retained separately and do not count as a successful reproduction.
- Selector after correction: 27 passed. Independent manager: 25 passed, including
  PREFILL-only TP8/DP4/EP32 norm/dense/FP8+BF16 MoE queries from independently
  labelled event/kernel fixtures for all three captured policies. NONE needs no
  kernel-only compute inputs; synthetic and PD-AF scope remain unchanged.
- Candidate affected suite first returned 179 passed, 10 failed. Three additional
  public-constructor fixtures supplied only eager compute files. The new manager
  correctly rejected missing kernel-only files. Separate labelled kernel fixtures
  were added to the existing test, preserving its operator/boundary/ledger checks;
  all three reran successfully (52.59 s). The other seven failures exactly match
  baseline. Across the final applicable invocations: 234 unique passing checks,
  seven unchanged deferred failures, no new unresolved failure. Full commands and
  raw initial failures are archived; this is not one combined final invocation.
- Both fidelity captures completed 77/77; official comparison records 77 identical,
  zero mismatches, missing cases or runtime failures. It returns 1 because
  `--clean-cache` was omitted, despite each checkout being newly created for this
  run. The harness records that CLI flag, so its cache gate remains UNVERIFIED.
  Independent comparison of both recorded and actual cache listings finds 519/519
  identical names; neither baseline Git tree contains a tracked cache. Candidate
  runtime changes exactly match archived core.patch. Original manifests and return
  code are preserved. This verifies numerical 77/77 and observed cache-name parity,
  without relabeling the official cache-clean gate or dirty-candidate provenance.
  `fidelity_cache_verification.json` records these limits.
- Fidelity compare command: `/data/ycfeng/envs/frontier-py310/bin/python tests/e2e/refactor_fidelity/run_matrix.py compare --output-root /data/ycfeng/tmp/d31_item4_family_fidelity`.
  A first direct cache-check script mistakenly treated `identical_cases` as an
  integer; reading its actual list schema and using its length corrected that
  assertion. No artifact or gate was altered.

Raw logs, XML, the source diff and the diagnostic CSV are committed as lossless
`.gz` artifacts; original uncompressed scratch files remain available. A first
staged whitespace check rejected their literal log whitespace/CRLF/diff context.
Compression preserves their bytes and the final staged check passes. Core and
maintained-document whitespace checks pass independently.

## Limitations and next action

Native routing/padding validity and the Item 5 device-body residual remain open.
A correct first dummy price does not establish a correct whole DP wave or clean
G/E accuracy. After required checks and a scoped commit, rerun G/E from a clean
worktree using unchanged host profiles. Accept cadence only if G TTFT improves
against w01_q2 and E keeps every row within the prior 5.4% band. E remains
exploratory because DP2 host-probe admission is deferred.

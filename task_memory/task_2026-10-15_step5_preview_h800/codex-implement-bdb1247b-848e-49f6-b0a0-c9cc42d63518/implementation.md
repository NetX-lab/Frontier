## 1. Assignment and outcome

The assigned CPU-only diagnostic is complete. No confirmed payload- or configuration-determined price error is established, and no candidate corrected price is proposed or admitted. The original price acquisition lacks kernel durations, so its estimator and replay-context components cannot be identified separately. The report preserves that limitation and supplies closing numerical bridges rather than assigning fabricated components.

Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Executor writes are confined to the new `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_transport_estimator/` directory, the new report, and authorized private scratch. Existing source, profiles, reports, task records and frozen worktrees were not edited by this executor. No Git operation, GPU operation, simulation, new measurement, dependency installation, price/routing change or modeling term was performed. YC’s option-4 statistic remains settled; Claude retains review, acceptance, commits and task-record ownership.

The complete report, including source locators, every benchmark statistic, all signed bridges and exact commands, is [test_report_2026-11-07_transport_estimator.md](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/test_report_2026-11-07_transport_estimator.md). It starts with a Modification History table.

The final verifier records **576 PASS / 1 FAIL**. The sole failure is the initial preservation hash of `progress.md`, which changed concurrently to describe the queued cleanup task. Actual analysis-input hashes and all numerical checks pass. The failed snapshot comparison remains visible; this handoff does not claim that the entire shared task directory remained unchanged.

## 2. Changes and measured comparison

All following files are new under `T/evidence/d31_13_transport_estimator/`, where `T=task_memory/task_2026-10-15_step5_preview_h800`:

- `compare_transport.py`: imports the existing native matcher, rail table, benchmark reducers and measured backend loader; computes native/P1 common-estimator statistics, original/control event statistics, current prices, source receipts and identifiable splits.
- `extend_e_window.py`: adds E t040 at its logged b24 width, retains current interpolation endpoints, and records the effective native capture grid.
- `control_kernels.py`: analyzes retained P1 control timelines, exposes provisional TP correspondence, computes the four-part diagnostic bridge and isolates already-contained native stall residuals.
- `verify_comparison.py`: independently reproduces original summary rows with the existing reducer; checks sample counts, interpolation, signed closure, source hashes and preservation receipts; inventories concurrent task additions separately.
- `render_report.py`: generates the complete report from retained JSON evidence.
- JSON outputs: `comparison.json`, `p1_control_kernels.json`, `verification.json`, `scope_before.json`, `verification_inventory_fail.json`.
- Logs: `comparison.log`, `control_kernels.log`, `extend_e_window.log`, `extract_e_t016.log`, `extract_e_t040.log`, `verification.log`, `verification_inventory_fail.log`, `render_report.log`.

The new report is the only task-directory document written by this executor. No existing follow-up script required an edit. Evidence totals **4,495,190 bytes**; the report is **62,605 bytes**, well below the assigned 50 MB limit. Large E compact exports remain in private scratch; raw traces were read in place.

The common kernel estimator is `mean(callwise minimum peer kernel duration)`, averaged equally over DP rails or TP engines and complete steps. The matched TP set excludes the embedding reduction and terminal logits gather, retaining 272 reductions. Kernel-table cells below are **mean [p10, p90]; n**, in µs/call. Current prices retain the hierarchical row-median event statistic; kernel means are diagnostics, not replacement prices.

### G, DP4 b16

Native t036 contains 27 complete groups and 108 engine-steps, with loads 9–10. Native t048 contains 23 groups and 92 engine-steps, with loads 12–13. Both use b16. P1 sequence samples come from five profiled replays, all in pass 2; P1 control samples come from one five-call profile per call site.

| Collective; calls/step | Native t036 | Native t048 | P1 sequence common kernel | P1 five-call control common kernel | Current C0 | Native − C0 t036/t048, ms/step |
| --- | --- | --- | --- | --- | --- | --- |
| FP8 dispatch; 85 | 176.656113 [166.881000,181.985000]; n=18360 | 178.775207 [166.336000,192.032000]; n=15640 | 167.408218 [161.664000,171.425000]; n=3400 | 185.890450 [173.281000,201.025000]; n=40 | 165.334398 | +0.962346 / +1.142469 |
| BF16 dispatch; 3 | 131.882035 [125.824000,140.096000]; n=648 | 132.281382 [124.513000,147.617000]; n=552 | 124.566025 [119.872000,128.831000]; n=120 | 150.900350 [139.265000,157.376000]; n=40 | 133.644795 | −0.005288 / −0.004090 |
| Combine; 88 | 135.700175 [122.208000,147.680000]; n=19008 | 134.915737 [119.457000,151.072000]; n=16192 | 140.805945 [130.368000,150.752000]; n=3520 | 195.250900 [179.422000,212.449000]; n=40 | 127.359998 | +0.733936 / +0.664905 |
| Matched TP8 all-reduce; 272 | 6.729657 [6.080000,7.488000]; n=29376 | 6.724700 [6.048000,7.456000]; n=25024 | 6.834994 [6.528000,7.136000]; n=5440 | 11.132700 [5.344000,13.216000]; n=20; provisional | 7.622400 | −0.242826 / −0.244174 |

Original and P1 event sources cover 3 passes × 30 repeats. Event cells below are **mean / median [p10,p90]; n**. They are five-call replay averages under a different timing basis from kernel durations.

| G collective | Original event minimum | P1 control event minimum |
| --- | --- | --- |
| FP8 | 165.774 / 165.258 [162.560,169.107]; n=720 | 171.649 / 170.035 [166.003,174.522]; n=720 |
| BF16 | 134.143 / 133.709 [130.906,137.344]; n=720 | 137.886 / 136.474 [133.242,142.221]; n=720 |
| Combine | 128.417 / 126.528 [119.334,139.117]; n=720 | 135.613 / 133.258 [125.043,143.258]; n=720 |
| TP | 7.620 / 7.622 [7.533,7.706]; n=1800 | 7.682 / 7.654 [7.552,7.757]; n=1800 |

Current C0 source-row spreads, shown as median [p10,p90], are FP8 **165.334398 [165.043199,165.366399], n=3**; BF16 **133.644795 [133.635205,133.910400], n=3**; combine **127.359998 [124.758399,128.038400], n=3**; TP **7.622400 [7.590400,7.638400], n=15**. Complete means and medians are retained in the report and JSON.

Dispatch totals reproduce the audit: **+0.957058 / +1.138379 ms/step**. Combine reproduces **+0.733936 / +0.664905**. The audit TP gaps, **−0.233363 / −0.235393**, use latest-entering TP-rank kernels. Applying the common minimum-peer estimator adds the explicit accounting adjustments **−0.009463 / −0.008781**, producing the table’s **−0.242826 / −0.244174**. These are category-(a) residual accounting, with no price change.

### E, DP2

The retained untraced E host-probe distribution contains 33,803 engine-steps: mean 14.423 requests, median 11, mode 8, p10/p90 3/28. Weighting each engine-step once, t016 is the closest available load window to the median/mean. It has 26 complete groups: 23 b16 and three b8. The report keeps b8 separate.

The additional t040 check has 27 complete groups at about 20–21 requests. The actual server log records DP2 and capture sizes including 24 (`comparison.json:native_capture_receipt`, server.log line 20). Therefore t040 is **b24**, not b32. Original prices have no exact b24 measurement; the existing loader interpolates between b16 and b32. P1 has exact b24 controls and sequence profiles. No DP4 values are transferred to E.

| E width / collective | Native common kernel | P1 sequence common kernel | P1 five-call control common kernel | Current C0 | Native − C0, ms/step |
| --- | --- | --- | --- | --- | --- |
| b16 FP8 | 97.618770 [90.784000,101.696000]; n=15640 | 88.083784 [85.120000,90.816000]; n=3400 | 90.353600 [84.001000,101.760000]; n=40 | 98.604798 | −0.083812 |
| b16 BF16 | 77.930578 [73.600000,82.623000]; n=552 | 69.910383 [67.296000,71.969000]; n=120 | 71.017800 [67.424000,75.552000]; n=40 | 81.990400 | −0.012179 |
| b16 combine | 51.954517 [46.112000,58.400000]; n=16192 | 48.835668 [44.800000,53.280000]; n=3520 | 48.237700 [43.712000,53.089000]; n=40 | 57.977599 | −0.530031 |
| b16 TP | 6.835542 [6.144000,7.679000]; n=12512 | 7.013501 [6.656000,7.583000]; n=2720 | 11.353100 [5.568000,13.152000]; n=10; provisional | 7.616000 | −0.212284 |
| b24 FP8 | 99.256152 [93.440000,103.008000]; n=18360 | 90.424125 [86.847000,93.824000]; n=3400 | 91.909825 [86.593000,99.969000]; n=40 | 101.291255; interpolated | −0.172984 |
| b24 BF16 | 96.381233 [91.905000,102.783000]; n=648 | 86.893692 [84.640000,89.312000]; n=120 | 88.322400 [85.409000,91.168000]; n=40 | 93.951301; interpolated | +0.007290 |
| b24 combine | 68.384928 [61.248000,74.303000]; n=19008 | 68.127785 [62.688000,73.761000]; n=3520 | 65.242300 [58.016000,68.321000]; n=40 | 62.186505; interpolated | +0.545461 |
| b24 TP | 8.245176 [7.648000,8.863000]; n=14688 | 8.379758 [8.001000,8.704000]; n=2720 | 8.668900 [7.168000,9.632000]; n=10; provisional | 9.308468; interpolated | −0.289215 |

| E b16 collective | Original event minimum | P1 control event minimum |
| --- | --- | --- |
| FP8 | 99.246 / 98.611 [96.058,102.752]; n=720 | 98.309 / 97.546 [95.584,100.832]; n=720 |
| BF16 | 82.872 / 82.083 [79.718,86.630]; n=720 | 81.889 / 81.526 [79.475,84.838]; n=720 |
| Combine | 59.459 / 58.109 [55.021,63.430]; n=720 | 57.544 / 57.187 [54.080,61.158]; n=720 |
| TP | 7.613 / 7.616 [7.533,7.706]; n=900 | 7.721 / 7.712 [7.616,7.834]; n=900 |

E b16 current source-row median spreads are FP8 **98.604798 [98.604798,98.640001], n=3**; BF16 **81.990400 [81.737599,82.492799], n=3**; combine **57.977599 [57.564801,58.604801], n=3**; TP **7.616000 [7.584000,7.638400], n=15**. The b24 endpoint rows/statistics are retained explicitly, with no fabricated exact-width samples. Exact b24 P1 event statistics and the separate b8 comparisons are in the complete report.

## 3. Split, classification and admission limits

Let N be the native common kernel mean, C0 the current price, K5⁰ the original acquisition’s common five-call kernel mean, and S the P1 sequence common kernel mean. The requested three-part identity is:

`N−C0 = (K5⁰−C0) + (S−K5⁰) + (N−S)`.

The original `kernels.jsonl` retains identities/counts without start/end durations. K5⁰ is unavailable. Therefore the original estimator and replay/context amounts cannot be identified individually. Their combined bridge and the remaining same-estimator difference are observable:

| Window/width | Collective | Combined bridge S−C0, ms/step | Remaining N−S, ms/step | Total N−C0, ms/step |
| --- | --- | --- | --- | --- |
| G t036 b16 | FP8 | +0.176275 | +0.786071 | +0.962346 |
| G t036 b16 | BF16 | −0.027236 | +0.021948 | −0.005288 |
| G t036 b16 | Combine | +1.183243 | −0.449308 | +0.733936 |
| G t036 b16 | TP | −0.214174 | −0.028651 | −0.242826 |
| G t048 b16 | FP8 | +0.176275 | +0.966194 | +1.142469 |
| G t048 b16 | BF16 | −0.027236 | +0.023146 | −0.004090 |
| G t048 b16 | Combine | +1.183243 | −0.518338 | +0.664905 |
| G t048 b16 | TP | −0.214174 | −0.030000 | −0.244174 |
| E t016 b16 | FP8 | −0.894286 | +0.810474 | −0.083812 |
| E t016 b16 | BF16 | −0.036240 | +0.024061 | −0.012179 |
| E t016 b16 | Combine | −0.804490 | +0.274459 | −0.530031 |
| E t016 b16 | TP | −0.163880 | −0.048405 | −0.212284 |
| E t040 b24 | FP8 | −0.923706 | +0.750722 | −0.172984 |
| E t040 b24 | BF16 | −0.021173 | +0.028463 | +0.007290 |
| E t040 b24 | Combine | +0.522833 | +0.022629 | +0.545461 |
| E t040 b24 | TP | −0.252609 | −0.036606 | −0.289215 |

All unrounded numerical bridges close within 0.01 ms/step; actual closure errors are below 1e−12 ms. Zero is not assigned to either unavailable component.

P1 control timelines additionally support the diagnostic identity:

`N−C0 = (C1−C0) + (K5¹−C1) + (S−K5¹) + (N−S)`.

The complete report and `p1_control_kernels.json:splits` show every acquisition, P1 estimator, P1 context and remaining component at all assessed widths. For example, G t036 FP8 closes as **+0.380800 +1.366464 −1.570990 +0.786071 = +0.962346 ms/step**; combine closes as **+0.470272 +5.504127 −4.791156 −0.449308 = +0.733936**. This is a numerical bridge, not a causal decomposition of the original acquisition.

| Part | Exclusive category | Evidence |
| --- | --- | --- |
| Original estimator K5⁰−C0, every collective/width | unresolved | Original kernel durations are absent. |
| Original replay/context S−K5⁰, every collective/width | unresolved | Missing K5⁰ and different acquisition/runtime context. |
| Remaining N−S, every collective/width | unresolved | Same kernel statistic exists; native real compute differs from P1 spin context. |
| P1 acquisition C1−C0, every collective/width | unresolved | Separate acquisitions; combine API/buffer policy differs; E b24 C0 is interpolated. |
| P1 estimator K5¹−C1, every collective/width | unresolved | Separate profiled/unprofiled executions; one control profile; provisional TP correspondence. |
| P1 context S−K5¹, every collective/width | unresolved | One versus five separate profiles, profiler/replay variation and spin context. |
| Identified native rare-stall subset | (a) residual | Already included in native transport; changing ranks/rails and rare events. |
| Audit TP rank-selection reconciliation | (a) residual | Explicit latest-entering-to-shortest-peer accounting bridge. |

The already-included stall excess is dispatch **0.204561 / 0.223141 ms/step** and combine **0.041925 / 0.032559**, for t036/t048. It must not be added to the split. No transport part is established as category (b), and none meets category (c).

Important limits:

- P1 control TP kernels overlap on every rank: 128 negative adjacent gaps at DP4 and 64 at DP2. Retained timelines lack graph-node/correlation identifiers. Chronological peer-call matching is provisional. TP control values in the tables are explicitly marked accordingly.
- Control profiles contain one replay per call site; sequence profiles contain five replays in pass 2 only. Thousands of correlated layer samples do not establish cross-pass reproducibility.
- P1’s combine control uses `reduce_scatterv_into_output`; the original acquisition uses `reduce_scatterv`. The adapter preserves that API distinction and only normalizes the payload key.
- P1 remains **NOT ADMITTED**. A1 directly limits timed event repeat stability; A2 includes timed-graph and profiler perturbation; A4 preflight failures limit event admission and do not directly alter the definition of a kernel start/end duration; A5 timed/profiled attribution still fails. Avoiding in-graph event bracketing removes that specific perturbation, not Kineto profiling effects.
- Prior P1 values **183.0 / 134.6 / 161.4 µs** use its critical-rank rule, including synchronization on the selected rank. They are not shortest-peer transport estimates.

Relevant source claims: `frontier/profiling/collectives/vllm_collective_benchmark.py:198–212,225–279,555–593` for the event statistic and capture/timing; `frontier/profiling/collectives/decode_sequence_runner.py:98–140,194–208` for buffer reuse, spin gaps and plain profiling; `T/evidence/d31_13_dispatch_sync/dispatch_rail_structure.py:76–119` for the existing common rail reducer; `T/evidence/d31_13_dp4_wait_decomposition/dp_wait_decomposition.py:197–200` for dtype positions; `T/test_report_2026-11-02_p1_decode_sequence_admission.md:65–103` for failed gates and earlier price quantities. Raw JSONL line locators are tabulated in the new report and preserved in the JSON source rows.

**No category-(c) candidate exists.** The conditional R4 sensitivity table is not applicable; no nonzero projection is made. Measured ge10 baselines remain separate: G TPOT mean **−16.38%**; E TPOT mean **−9.51%**, passing 0.1; E TPOT p50 **−10.48%** and E2E p50 **−10.27%**, both failing 0.1. The engine-step weighting used to choose E’s window is not a full-workload projection assumption.

## 4. Verification

The exact reproducible command sequence is also recorded in report section 8. From the working root:

```bash
T=task_memory/task_2026-10-15_step5_preview_h800
S=$T/evidence/d31_13_transport_estimator
O=/data/ycfeng/tmp/codex-implement/bdb1247b-848e-49f6-b0a0-c9cc42d63518/scratch
R=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
P=/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python
N=/data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage/evidence/nodes
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 900s "$R" -B /data/ycfeng/tmp/d31_diag/critpath/extract.py "$N" load_t016 "$O/e_t016.json.gz" > "$S/extract_e_t016.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 900s "$R" -B /data/ycfeng/tmp/d31_diag/critpath/extract.py "$N" load_t040 "$O/e_t040.json.gz" > "$S/extract_e_t040.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 1200s "$R" -B "$S/compare_transport.py" --native-e "$O/e_t016.json.gz" --output "$S/comparison.json" > "$S/comparison.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 600s "$R" -B "$S/extend_e_window.py" --comparison "$S/comparison.json" --native-e "$O/e_t040.json.gz" > "$S/extend_e_window.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 120s "$P" -B "$S/control_kernels.py" --comparison "$S/comparison.json" --output "$S/p1_control_kernels.json" > "$S/control_kernels.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 120s "$P" -B "$S/verify_comparison.py" --comparison "$S/comparison.json" --control "$S/p1_control_kernels.json" --output "$S/verification.json" > "$S/verification.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$S/render_report.py" --output "$T/test_report_2026-11-07_transport_estimator.md" > "$S/render_report.log" 2>&1
```

| Check | Expected | Observed | Status |
| --- | --- | --- | --- |
| E trace extraction | Exit 0; all 16 ranks/window | Both exit 0; 29 forward records/rank | PASS |
| G matching and audit reproduction | 27/23 groups; unchanged follow-up transport | Exact groups; differences below 1e−9 ms | PASS |
| E widths and load comparison | t016 b8/b16 separate; t040 logged width | 3/23 groups at b8/b16; 27 b24 groups | PASS |
| Original summary reproduction | Existing reducer matches every selected row | Matches under CPython 3.12 | PASS |
| Current loader and b24 interpolation | Same retained prices and endpoint interpolation | Matches; no exact b24 samples fabricated | PASS |
| Call counts and all bridges | 85/3/88/272; closure ≤0.01 ms/step | Correct counts; closure <1e−12 ms | PASS |
| Actual analysis-input hashes | Captured bytes unchanged | All match | PASS |
| Initial progress.md preservation hash | Original captured SHA retained | Concurrent cleanup-task update changes SHA | FAIL |
| Report rendering and final structure | Valid adjacent table rows, required findings, current syntax, <50 MB | Renderer exit 0; final structure/syntax/size check passes | PASS |
| Simulation, GPU, recollection, calibration | Outside assignment | Not performed | NOT_RUN |

The final verifier exits **1**, reporting **576 PASS / 1 FAIL**. The sole failed preservation receipt is:

- Expected progress SHA-256: `2ca04fa0c709965d968bdf62f326d8fb2ce813d5ee67237aedc32da63524fc44`.
- Observed SHA-256: `dcb7490ea6de999891e07ecdca8fd910879e3abd50c0c4226fe8c41d5b50b1c9`.
- Modification time: **November 7, 2026, 13:56:49 HKT**. Current progress lines 5081–5086 describe the queued cleanup task. This executor did not write or revert that record. Its writer was not independently identified; the content and timing support the inference of a concurrent lead update.

An earlier inventory rerun recorded **577 PASS / 1 FAIL** when `codex_implement_cleanup_inventory.md` appeared after the snapshot. That receipt/log is retained. The verifier now inventories concurrent additions as observations while retaining source-byte and pre-existing-file checks. Neither unrelated record was adopted as authority to broaden this assignment.

Prior admissions, ge10 baselines and cloud receipts were inspected retained evidence, not rerun checks. Full simulator/fidelity tests were not run because this assignment prohibits simulation and changes no runtime source.

## 5. Remaining decisions and review handoff

Scientific observations are complete; causal attribution remains unresolved where the existing data cannot support it. Missing original kernel durations cannot be reconstructed from five-call event averages. Native compute-separated context is not reproduced by P1 spin sleeps. No corrected price is established.

Claude should inspect the common reducer and TP exclusion, source-row selection, E capture-grid/interpolation receipts, P1 API normalization, provisional overlapping TP correspondence, admission-limit discussion and signed bridges. Review the concurrent progress/cleanup edits before accepting the preservation receipt. Restoring an existing task record is outside this executor’s write authorization.

The bounded verifier and renderer can be rerun directly. Recreate E compact exports with the recorded existing reader if private scratch is unavailable. Resolving causal transport attribution would require paired repeated control/sequence/native-context measurements with explicit call correspondence, payload/buffer/runtime receipts, profiling-perturbation checks and DP2/DP4 replication. **Any GPU run or recollection needs YC approval; profile/price changes or new modeling need YC’s separate decision.** Hardware or cluster instability residuals remain unmodeled under the settled principle.

No Claude acceptance, calibration PASS, commit or deployment is claimed.

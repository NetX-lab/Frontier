# Test report: D31 Item 5 native DP4 device timeline

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Native completed; actual DP4 phases close, 24 checks pass and retained DP2 output is unchanged. |
| 2026-10-29 | Preserve four representative DP4 operator baselines and record the original RJob running on all replicas. |
| 2026-10-29 | Close the truncated-forward review finding; 24 checks pass and retained DP2 steps are identical. |
| 2026-10-29 | Record the unique queued RJob and DP4 phase-analysis regression checks. |
| 2026-10-29 | Record offline preparation and Pi execution assignment; native results pending. |

## Scope and expectations

Attribute the 7–9 ms DP4 decode device-body gap at 9–16 requests per engine. Reuse existing `canonical_stage.py` and native timeline analysis. No whole-step time table enters prediction. This diagnostic is never a native calibration reference. Expected native result: one non-preemptible 64-H200 `step_main` job; three complete workload repeats; three profiler windows on all four decode nodes; traces permit phase attribution at the intended load. Auxiliary checks remain soft gates.

## Environment and inputs

- Clean source: `/data/ycfeng/Frontier/.worktrees/step5-d31-native-f111e1c`, detached `f111e1c38a6764b03241d3e5357fc8829af22bc8`.
- Build/verify: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (Python 3.10.6); dry run: `/data/ycfeng/tmp/stepmind-env/bin/python`.
- `TMPDIR=/data/ycfeng/tmp`, `PYTHONDONTWRITEBYTECODE=1`, `ulimit -v 31457280`, each offline command under `timeout 60s`.
- New workspace: `/data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01`; cloud output `/mnt/codesign-exp/ycfeng/frontier/step5_native_pd/d31_h200_64_devtl01_20261029`.
- Input and receipts retained in `evidence/d31_item5_devtl_20261029/`.

## Commands

From the clean source directory, with the environment above:

```bash
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python tests/integration/step5_pd/canonical_stage.py build \
  --run-definition /data/ycfeng/tmp/d31_item5_20261029/run_input.json \
  --stage-dir /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage \
  --workspace /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01 \
  --output-dir /mnt/codesign-exp/ycfeng/frontier/step5_native_pd/d31_h200_64_devtl01_20261029 \
  --model-dir /data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/reference_inputs \
  --image-source-hashes /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication/installed_source_sha256.txt \
  --probe-dir /data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage \
  --runtime-source-root /data/ycfeng/tmp/d29_published_sources01/source \
  --launcher-scope /data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage/launcher_scope.py \
  --case h200_64 --kind device_timeline --job-tag d31h20064devtl1029a
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python tests/integration/step5_pd/canonical_stage.py verify --stage-dir /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python tests/integration/step5_pd/submit_native_pd.py --config /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage/config.json --launcher-scope /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage/launcher_scope.py --dry-run
bash /data/ycfeng/codex-home/skills/ds4-exec/scripts/run_ds4.sh d31-h20064-devtl-submit-1029a /data/ycfeng/Frontier/.worktrees/step5-d31-native-f111e1c /data/ycfeng/tmp/ds4_runs/prompts/d31-h20064-devtl-submit-1029a.md
```

## Observations

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Existing host-probe load at 36/48/60 s | 9–16 requests/engine | 9–10 / 12–13 / 14–15 over the first 2 s of each window, all four engines | PASS |
| Offline stage verification | Exact staged inputs; correct native geometry | 37 files; TP8/DP4/EP32 per role | PASS |
| StepMind dry run | 64 H200, non-preemptible, step_main, local source | 8×8 H200, false, step_main, new workspace | PASS |
| Warm-up | Complete 780 s length sweep configured | duration_s=780, 2 long requests/lane, lane interval 0.1 s | PASS (configuration only) |
| Formal inputs | Diagnostic exemption | NOT_REQUIRED from formal_release.validate | PASS |
| Pi executor | Existing HOST service, expected route | session b84f1974-bfba-4033-97c9-4a054bdb9d21, custom/deepseek-v4.1-flash-sys, high | PASS |
| Native execution | All replicas succeed; complete requests | 8/8 Succeeded, 384/384 formal, 48/48 warmup, 96 traces | PASS |
| Actual decode-only coverage | 9–16 requests | 9–10 and 12–13 only; third window mixed | PARTIAL |

## Verification limits

No simulator source or measurement table changed, so this preparation does not rerun the 77-case fidelity matrix. The previous verified 77/77 remains the current evidence. The selected windows are supported by previous native observations; actual profiled request counts must still be checked. No new E2E prediction or accuracy acceptance is claimed.

## Submitted job and diagnostic analysis checks

Pi created exactly one job, `exp-1029-175619-544883`, at 2026-10-29 09:56:19 UTC (17:56:19 Hong Kong). Launcher PID `499188` remains under Pi monitoring. `status_first.json` at 09:56:45 UTC reports `Pending / RJob is queuing`, creator `i-fengyicheng`, 8×8 H200, `preemptible=no`, quota `step_main`, and RDMA limits `mellanox.com/mlnx_rdma=1`, `rdma/mlnx_shared=8`. The observed local NFS source is `100.96.128.195:/data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01`. This proves submission only.

The existing DP2 `critpath5.py` uses `peer=(1-dp,tp)`, so it cannot analyze DP4. `tests/integration/step5_pd/native_decode_critical_path.py` now computes the DP-group minimum across every peer at the same TP rank, selects the actual latest TP arrival, counts overlapping intervals only once, and records per-step closure and missing/mixed matches. It reads the existing compact kernel export from `/data/ycfeng/tmp/d31_diag/critpath/extract.py`; no simulator import path uses its result.

```bash
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp
ulimit -v 31457280
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_native_decode_critical_path.py tests/unit/test_native_decode_timeline.py --basetemp /data/ycfeng/tmp/d31_pytest/item5_critical01 -p no:cacheprovider -p no:logging -q
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m tests.integration.step5_pd.native_decode_critical_path /data/ycfeng/tmp/d31_diag/critpath/load_t016.json.gz --dp-size 2 --tp-size 8 --max-clock-offset-us 1000 --output /data/ycfeng/tmp/d31_item5_20261029/dp2_critical_path.json
```

Expected: synthetic DP4 selects the fourth engine when it has the shortest collective duration; missing ranks and duplicate/mixed steps cannot count as full coverage; overlap is excluded; each step's components close to its span. Actual: **21 passed**, including the existing timeline checks. Real DP2 export: **26 matched groups**, three mixed groups explicitly excluded, all 16 ranks matched, maximum absolute closure error **0.003112 µs**. All five request-count bucket body medians are unchanged from `crit5_load_t016.json` within floating-point roundoff. Detailed per-step result stays in scratch; the body comparison and pytest log are retained in evidence.

Limit: the minimum peer duration estimates transport cost for diagnosis; it is not admitted as a profiling table. The 1,000 µs matching tolerance is an explicit diagnostic input, supported by the prior DP2 endpoint offsets (~150 µs); new DP4 offsets and one-to-one coverage still require inspection. Native DP4 execution, phase attribution and E2E rerun remain pending.

## Review correction: require a complete forward

Reviewer Ohm (`01a1871a-6741-76d2-81e1-3519bbc2c505`) found that all ranks could share a truncated forward and still pass the old signature/closure checks. The analyzer now requires exactly one dispatch and combine per backbone MoE layer plus exactly one terminal TP logits AllGather on every matched rank. `--moe-layers` is required; the staged model configuration contains 88 entries in `text_config.moe_layer_list`. This is model input, not a literal in the analyzer.

Final commands from the main worktree, under the same environment and memory limit as above:

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_native_decode_critical_path.py tests/unit/test_native_decode_timeline.py --basetemp /data/ycfeng/tmp/d31_pytest/item5_critical02 -p no:cacheprovider -p no:logging -q
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m tests.integration.step5_pd.native_decode_critical_path /data/ycfeng/tmp/d31_diag/critpath/load_t016.json.gz --dp-size 2 --tp-size 8 --max-clock-offset-us 1000 --moe-layers 88 --output /data/ycfeng/tmp/d31_item5_20261029/dp2_critical_path_review01.json
```

Actual: **24 passed in 0.16 s**. The retained DP2 export still has **26 matched groups**, three mixed groups excluded, no unmatched steps, and identical complete `summary` and `steps` outputs before/after the correction. Maximum absolute closure residual is **0.003111328129307367 µs**. Reviewer independently ran the three new regressions (**3 passed, 5 deselected**) and closed P2 with no remaining concrete finding. This supersedes the initial 21-test result for current source; the earlier command above is historical and lacks the now-required `--moe-layers` argument.

Evidence: `evidence/d31_item5_devtl_20261029/pytest_critical02.log`, `review_regression.json`; review record: `review_2026-10-29_item5_critical_path.md`. No simulator code, predictor options or profiling table changed. Native DP4 attribution and G rerun remain pending.

## Frontier operator comparison input

The existing diagnostic run is `/data/ycfeng/tmp/d31_diag/dp4_tpot/curve/metrics/stepfun_ai_step_5_preview/online_serving/curve`. Its stage ledger is 6,272,349 bytes; its EP wave ledger is 3,332,742,070 bytes. A full reduction using `runpy.run_path` of the existing `evidence/d31_diag_scripts_20261029/analyze_window.py` reached the requested 60 s limit (exit 124). System/user transient memory scopes are unavailable on this host (interactive authentication required / no user bus); the commands retained `ulimit -v 31457280` and `timeout 60s`.

The next pass selected one FULL step at the median elapsed step duration for each of 9, 12, 15 and 16 requests, filtered matching time intervals before JSON parsing, then reused the same analyzer. Selection script: `/data/ycfeng/tmp/d31_item5_20261029/frontier_components_sample.py`; retained input steps: `evidence/d31_item5_devtl_20261029/frontier_selected_stage_rows.jsonl`. A presentation correction reads operator phase names from the analyzer's retained wave records because its flattened step operator map no longer contains those names. The final operator sums were asserted equal to that original flat map for all four steps. Final output: `evidence/d31_item5_devtl_20261029/frontier_components_sample.json`; the earlier scratch JSON is superseded.

| Requests | Batch | Waves | Elapsed step ms | Stage components ms | Dispatch ms | Combine ms | Grouped GEMM ms | EP kernel gaps ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | 910616 | 88 | 56.589 | 5.865 | 15.120 | 12.606 | 10.919 | 1.051 |
| 12 | 1159882 | 88 | 56.722 | 5.882 | 15.120 | 12.606 | 10.919 | 1.051 |
| 15 | 1382867 | 88 | 56.474 | 5.749 | 15.120 | 12.606 | 10.919 | 1.051 |
| 16 | 1479647 | 88 | 55.826 | 6.310 | 15.610 | 9.295 | 12.028 | 1.051 |

These are individual representative steps. They supply an operator-level comparison input without repeating a simulation or changing its pricing; they are not native measurements or replacement aggregate medians. The elapsed step includes the KV reset host contribution, so it must not be compared directly with the native device body. Native phase attribution remains pending.

## Native completion and actual window coverage

The sole job `exp-1029-175619-544883` reached Succeeded on all 8 replicas at **2026-10-29
10:50:32 UTC** (`evidence/d31_item5_devtl_20261029/status_terminal.json`). Starting was observed
at 10:12:24 UTC; all Running at 10:18:35 UTC. Pi completed normally and no launcher must be
preserved for this terminal job. Every node reported eight H200 devices and position-cyclic
routing. The local NFS mount and personal creator are preserved in the receipts.

Replay: `CLIENT_WORKLOAD_VERIFIED`; 384/384 formal requests and 48/48 warmups completed, no
formal failures, no observation errors, every idle boundary verified. The 780 s sweep recorded
31,208/31,208 requests and verified length coverage, but 14 short requests had connection errors.
The auxiliary harness marked these unverified and continued; this is not a fully clean sweep.
Instrumented repeat 1 TTFT was about 2,586 ms versus 1,181/1,177 ms in later repeats; this job
never replaces `d31_h200_64_sweep02_native_metrics.json` as the clean reference.

96 traces total 804,887,794 bytes under the stage `evidence/nodes/*/torch_trace/`. Compact
exports are under `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/`. `load_t036` and
`load_t048` each have 29 rank steps. The third window has only one mixed group: synchronous
`stop_profile` consumed the scheduled interval, and the actual open interval was about 0.0001 s.
It supplies no decode-only evidence. No new GPU run was launched to replace this window.

## Actual DP4 attribution and analyzer verification

The first complete CLI attempts hit the 60 s limit (exit 124). A measured decomposition of
`load_t036` showed JSON load 10.327 s, matching 31.824 s, and one cProfile-instrumented engine
phase 2.360 s, of which 2.252 s classified all kernels only to locate collectives. The source
change tests the existing TP all-reduce fragments directly. All other classification and
arithmetic is unchanged. This is the minimum analysis correction needed for Item 5.

The current commands, from the main worktree with `PYTHONPATH=$PWD`, `TMPDIR=/data/ycfeng/tmp`,
`PYTHONDONTWRITEBYTECODE=1` and `ulimit -v 31457280`, are recorded exactly in
`evidence/d31_item5_devtl_20261029/critical02_receipts.json`:

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m tests.integration.step5_pd.native_decode_critical_path /data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t036.json.gz --dp-size 4 --tp-size 8 --max-clock-offset-us 6000 --moe-layers 88 --output /data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t036_critical02.json
# The second window uses load_t048 in both paths.
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_native_decode_critical_path.py tests/unit/test_native_decode_timeline.py --basetemp /data/ycfeng/tmp/d31_pytest/item5_critical03 -p no:cacheprovider -p no:logging -q
```

| Check | Expectation | Observation | Result |
| --- | --- | --- | --- |
| Focused analyzer/timeline regression | All existing checks pass | 24 passed | PASS |
| Retained DP2 output | Entire JSON equals reviewed output | Exact equality, 26 groups | PASS |
| 36 s window | Complete ranks and closed components | 27 groups; 2 mixed excluded; no unmatched ranks; 34.936 s | PASS |
| 48 s window | Complete ranks and closed components | 23 groups; 6 mixed excluded; no unmatched ranks; 32.148 s | PASS |
| Per-engine phase closure | Residual below 0.01 us | Max absolute 0.006872 us | PASS |
| Clock matching | Stable offsets, separated from adjacent steps | Maximum 5,446.495 us; nearest wrong-step margin >42,578 us; tolerance 6,000 us | PASS |
| TP local endpoints | Small end spread supports segment selection | Bucket median spreads 0.784–0.912 us | PASS |
| Full intended load coverage | 9–16 requests | 9–10 and 12–13 only; 15–16 absent | PARTIAL |

Per-engine/request-bucket median device body is **56.749–58.077 ms** in the first window and
**57.539–59.018 ms** in the second. Body excludes the prefix containing host/reset delays.
Frontier's representative component sums are 50.667 ms (9 requests) and 50.684 ms (12 requests).

For a closed comparison, the table below uses arithmetic means of native per-step components
across all complete engine steps. The Frontier column uses the already retained individual
representative step; these are different sampling procedures, explicitly diagnostic. Positive
difference means Frontier is slower. Phase medians must not be summed.

| Component | Native 36 s ms | Frontier 9 requests ms | Difference ms | Native 48 s ms | Frontier 12 requests ms | Difference ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DP dispatch including wait | 19.126 | 15.120 | -4.006 | 20.277 | 15.120 | -5.157 |
| DP combine including wait | 15.516 | 12.606 | -2.910 | 16.645 | 12.606 | -4.040 |
| TP collectives | 1.869 | 3.321 | +1.452 | 1.874 | 3.321 | +1.448 |
| Routed experts and all FFN activations | 9.140 | 11.019 | +1.879 | 8.948 | 11.019 | +2.072 |
| Idle, tail and TP exit skew | 3.249 | 1.141 | -2.108 | 3.001 | 1.141 | -1.860 |
| Other device compute | 8.532 | 7.460 | -1.072 | 8.601 | 7.477 | -1.124 |

Absolute and relative errors are retained for every row in `phase_comparison.json`; no actual
component is zero. Total mean-body errors are −6.765 ms (−11.78%) and −8.661 ms (−14.59%).
The `routed_expert` native category includes quantization/alignment; Frontier's additional
`moe_shuffling` remains in its other-compute column, so this table does not yet remove the
known duplicate. TP logits are a native cost included in the TP column but not independently
priced in the retained Frontier sample.

Observed direction: the DP dispatch/combine path including peer waits is short by 6.916–9.197
ms, and internal idle/tail/skew by 1.860–2.108 ms. Routed compute and TP collectives offset
about 3.3–3.5 ms of these gaps. This identifies the budget, not an admissible correction value.
The raw group-minimum collective statistic lowers prices and cannot by itself fill the DP4
shortfall. Its sample variation also exceeds 5% in several DP rows; see
`raw_collective_statistics.json`. A device-timeline phase or whole-step row must not become a
prediction input. The next step is design/review of the source/measurement correction and any
needed operator-level supplement, followed by affected verification and G rerun.

No `frontier/` source or profiling price changed in this analyzer step. The 77-case simulator
matrix is therefore not repeated; its previous 77/77 result remains the latest simulator
regression evidence. G/E metrics and admission state are unchanged.

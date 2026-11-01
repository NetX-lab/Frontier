# D31 Item 2b: masked-source same-pass attribution — design review and run result

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record the reviewed one-H200 run, its exact evidence, and the event-interval explanation. |
| 2026-11-01 | C01 met by the corrected H20064 runtime rejection; concrete script and one H200 run released. |
| 2026-11-01 | Consume Franklin's conditional design review and verify exact retained JSON selection; no diagnostic implementation or run. |

Franklin returns CONDITIONAL DESIGN ONLY with no fundamental design rejection. C01–C04 are applied to design_2026-11-01_item2b_source_event_attribution.md: actual runtime need first, CE tracer after warmup clear and before the native paired pass, complete unique same-pass sample association, and observational interpretation of signed residuals and ABBA perturbation. The raw independent review is retained unchanged in evidence/d31_source_event_attribution_20261101_01/review_source_event_attribution01.md, with its exact retention receipt. This clears no script, submission, measurement or price.

Expected static selection is source lane 1 of existing h200_64_prefill_00000, groups 3-87/88-90, physical/live 1/0, gathered width 6131 and standalone_legacy context. Actual: PASS STATIC SELECTION ONLY. The 1,190-byte original training JSON matches SHA-256 1ae4e4ac44650bf41049b7daca9bbf38f1c22723af8875a67373ba4663cf2370; all four source frames remain [6128,1,1,1], with only lane 0 live. Exact source path and complete selected input are in evidence/d31_source_event_attribution_20261101_01/selection01.json. No raw CSV, estimator, model or Simulator was read or executed for this check.

The review inspects the original/current MoE wrapper, DeviceTimer, TimerStatsStore and RecordFunctionTracer as text, plus completed source-timing/follow-up evidence. It establishes feasible interception boundaries, not measured GPU behavior. The added tracer must close before native paired RECORD_FUNCTION starts, including optional export failures; original events, inference mode, L2, samples, callable and native exceptions remain. All twenty samples per operator require unique same-pass kernels with thread/device/stream identity; constant counts alone are insufficient. Event-minus-kernel duration is unexplained duration, not a demonstrated timer or idle-time cause. Non-reproduction or perturbation gives unknown, with no replacement price.

The two existing automatic observers continue unchanged. Their last consumed 04:16:34 HKT prefix has 112/268 complete H20032/H20064 cache-load records and no forward or first rejection. No actual masked-source need has been established; therefore implementation and GPU execution remain pending. A different actual blocker takes priority. The prior event-allocation intervention, sixteen-source trace diagnosis, H20032 single-kernel investigation and closed CV/L2 diagnostics are not repeated.

Verification uses bounded standard-library reads from the main worktree with /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B, Python3.10.6/GCC11.3.0, ulimit -Sv 31457280 and timeout 60s. The exact selection source is /data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/prefill_cuda_event/stage/profile_artifacts/moe_inputs_train.json; read bytes, compute its existing SHA, parse JSON and check input id, source frames, live query lists, gathered width and context. Exit 0 and all expectations pass. No production module changed and no repeated model/support/fidelity test was needed; existing 77/77 and 519/519 results stand.

D31.10, within-run CV ≤5%, whole-frame exclusions, full physical timing scope, PREFILL/source96/L2 and BF16live11 limits remain. No diagnostic output enters profiling bundles or caches; no GPU, OSS or Pi operation occurred. No new G/E result exists. Mainline remains actual runtime consumption -> compatible inputs and complete position coverage -> routing review -> clean G/E.

Release update: the corrected H20064 runtime established the actual need at 2026-11-01T00:07:16Z. Its first rejection is source lane 1 of runtime input `h200_64_prefill_actual_00000`, whose frames [6128,1,1,1] and width 6131 equal the retained `h200_64_prefill_00000` selection (source SHA-256 unchanged), group 3-87, physical/live 1/0. C01 is met. The concrete script, its review and one H200 submission are now released; no price admission is. Binding: `evidence/d31_scheduler_geometry_20261101_01/runtime_complete01/receipt01.json`, field `retained_selection_binding`.

## Run result: same-pass CUDA_EVENT source attribution — 2026-11-01

### Purpose and scope

This run is the diagnostic released by `design_2026-11-01_item2b_source_event_attribution.md` (conditions C01–C04). It asks why the 10 cause-A keys fail the CUDA_EVENT CV gate. Those keys are PREFILL idle-lane source keys, with physical/live rows 1/0.

The run measures one retained input, `h200_64_prefill_00000` (source SHA-256 `1ae4e4ac…`), source lane 1 (frames [6128,1,1,1], gathered width 6131), groups 3-87 (FP8) and 88-90 (BF16). The order is baseline, traced, traced, baseline, and each variant calls the original `MoEWrapper.profile()` once.

The run publishes no price, no admission and no routing change. Every interpretation below is labeled as an observation or an inference.

### Execution

| Item | Value |
| --- | --- |
| Scripts | `evidence/d31_source_event_attribution_20261101_01/run04/` (runtime `source_event_attribution01.py` SHA-256 prefix `c261cc4d`, association `attribute_trace01.py` `b143a85b`) |
| Review | Three static review rounds: FAIL, FAIL, then PASS WITH CONDITIONS; the condition was met before submission. See `review_script01.md` |
| CPU checks | `lifecycle_check01.py` (real cell loop, timer, store and tracer lifecycle; 16 fault and ordering cases) PASS. `fixture_check01.py` (real paired trace `fixtures/real_paired_trace.json`, SHA-256 `506a6e8e…`, 16 controls) PASS. Python 3.10.6 `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025`, `ulimit -Sv 31457280` |
| Package | `item2b_source_event_attribution_20261101_04`, manifest `20f418eec720fb02642aec2ead538fdda6abba9947ac5065effb586782f74297`, clean source `16d83e79`, 7733 files |
| Job | `exp-1101-133108-318346`: creator `i-fengyicheng`, 1 H200, step_main, non-preemptible, queue `step-main-default`, local `stage04` mount. Submitted 05:31:08Z; `succeeded` at 05:35:55Z; launcher exit 0 |
| Worker | NVIDIA H200, torch 2.13.0+cu130, CUDA 13.0, WARMUP_STEPS 2, ACTIVE_STEPS 20 |
| Cloud output | `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_source_event_attribution_20261101_04/` (16 files) |
| Collection | `collect_attribution04.py`: read-only `ssh shai-ycfeng` copies; remote and local SHA-256 match for all four files and the four traced traces |
| Retained hashes | observations `ab8c197d…`, attribution `57bdab2b…`, worker log `eae43241…`, summary `16f81b82…`, event model `2d319fd2…`. Full files in scratch `/data/ycfeng/tmp/d31_source_event_attribution_20261101_01/results04/` |

### Acceptance checks

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Variants complete | 8 records; traced variants close at the native stats boundary; 42 completed runs each | 8 records; all four traced close at `native_stats_boundary` with 42 runs; traces exported; profiler never left enabled | PASS |
| Recording isolation | 0 recording failures; no secondary save failure | 0 and none | PASS |
| Stream binding | One marker with ≥ 1 kernel, a single bound pair, and every timer enter/exit on the marker stream | Torch stream [0,0] bound to trace (0,7) with 4 marker kernels in all four traced variants | PASS |
| Association | Each of the 20 samples per operator is bound to one annotation and its same-pass device work; counts equal the native paired counts | 200/200 rows ASSOCIATED with no reason; counts linear 1, topk 12 (+2 DtoD memcpy), quantize 1 | PASS |
| No price output | No bundle or price write | None | PASS |

### Observations

Event values come from the production timer and are in microseconds. "Device" is the summed time of each sample's owned device activity in the traced variants; the figures in brackets are its CV.

| Group / operator | Baseline 0: median / CV | Baseline 3: median / CV | Traced 1 / 2: median | Device kernel time: median (CV) | Device activity |
| --- | --- | --- | --- | --- | --- |
| 3-87 gating_linear | 7.01 / 156.6% | 7.07 / 148.3% | 10.96 / 13.70 | 3.04 (1.1%, 10.1%) | 3.04 |
| 3-87 routing_topk | 154.88 / 29.9% | 233.41 / 12.9% | 356.74 / 355.04 | 14.66, 14.64 (1.3%, 2.1%) | 16.22, 16.24 |
| 3-87 input_quantize | 63.23 / 6.6% | 71.90 / 5.1% | 81.84 / 81.39 | 2.08 (2.6%, 2.1%) | 2.08 |
| 88-90 gating_linear | 7.10 / 141.8% | 7.01 / 154.6% | 17.42 / 9.90 | 3.07, 3.01 (6.6%, 9.6%) | 3.07, 3.01 |
| 88-90 routing_topk | 202.43 / 18.9% | 192.02 / 18.9% | 347.81 / 348.93 | 14.72, 14.61 (1.3%, 2.0%) | 16.29, 16.14 |

1. The device work is small and stable. gating_linear is one kernel of about 3.0 µs; routing_topk is 12 kernels of about 14.6 µs plus two device-to-device copies, about 16.2 µs in total; input_quantize is one kernel of about 2.1 µs. Every device CV is at most 10.1%.
2. A simple formula explains every traced event interval: max(host time of the end-event record, end of the last owned device activity) − max(host time of the start-event record, end of the previous activity on the stream). It matches all 200 traced samples within 0.67 µs; the median absolute error per operator and variant is 0.07–0.22 µs (`explain_events01.py`, `event_model01.json`). This includes a 3342.8 µs routing_topk outlier, predicted at 3343.1 µs.
3. **gating_linear:** in 70 of 80 samples the stream was still running the untimed L2-eviction read when the host recorded the start event. That read is `buffer.sum()` over twice the L2 size, `frontier/profiling/common/l2_cache.py`, and takes about 233–243 µs on the device. The start event then waits for the read to finish, and the interval is about the kernel time plus whatever host dispatch time the read did not cover; these samples range from 6.9 to 115.2 µs. In the other 10 samples (ordinal 0 in all four variants, plus ordinals 4, 5, 13 and 14) the read had already finished, so the interval contains all the host dispatch time and measures 90.7–115.7 µs. Host time from the start record to the kernel launch is a median of 49–51 µs under the profiler. The race between this host dispatch and the untimed eviction read is what produces the 111–157% CV.
4. **routing_topk and input_quantize:** the stream was idle at every start record (0 of 80 samples backlogged). The interval is the host time between the two event records. Host time from the start record to the first launch is a median of 57–61 µs for topk and 50 µs for quantize.
5. **Baseline (no observer):** event medians stay far above device time. topk is 155–233 µs against 16.2 µs; quantize 63–72 µs against 2.1 µs; gating_linear has a median of 7.0 µs with outliers up to about 100 µs, CV 142–157%. These CVs reproduce the production failures, which were gating_linear 97–184% and topk 20–32%. quantize, at 5.1–6.6%, sits around the 5% gate.
6. **Observer effect:** traced medians are higher than baseline medians by 75–94% for gating_linear, 77–83% for topk and 21% for quantize. Between the first and last baseline, the topk median in group 3-87 drifts +51%; all other drifts are within ±14%.

### Inferences

- For these idle-lane cells, the CUDA_EVENT value measures host dispatch time and how much of it the preceding untimed GPU work happens to hide; it does not measure device work. The same mechanism explains the baseline values, because the baseline medians exceed device time by 2.3× (gating_linear), 9.5–14× (topk) and 30–35× (quantize). Nothing in the baseline was traced, so this is an inference.
- The bimodality of gating_linear comes from the measurement harness: the untimed eviction read placed on the same stream just before each run. It is not a property of the operator. In a real forward pass, the preceding GPU work is different.
- Raising or lowering the CV threshold would not turn these values into device-time measurements. Whether host dispatch belongs in the price of an idle EP lane is a modeling decision for the user.

### Limits

- One H200, one input (lane 1 of `h200_64_prefill_00000`) and two groups. The 10 cause-A keys belong to the same 1/0 idle-lane class, but they were not each measured.
- The decomposition comes from traced variants, which inflate host time. Baseline values have no trace attribution.
- CPU and GPU timestamps are Kineto's aligned timeline. The prediction error bound (≤ 0.67 µs) includes any alignment error.
- No price, admission, routing or G/E result follows from this run.

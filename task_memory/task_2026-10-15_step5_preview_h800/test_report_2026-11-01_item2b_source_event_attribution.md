# D31 Item 2b: conditional masked-source same-pass attribution design review

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Consume Franklin's conditional design review and verify exact retained JSON selection; no diagnostic implementation or run. |

Franklin returns CONDITIONAL DESIGN ONLY with no fundamental design rejection. C01–C04 are applied to design_2026-11-01_item2b_source_event_attribution.md: actual runtime need first, CE tracer after warmup clear and before the native paired pass, complete unique same-pass sample association, and observational interpretation of signed residuals and ABBA perturbation. The raw independent review is retained unchanged in evidence/d31_source_event_attribution_20261101_01/review_source_event_attribution01.md, with its exact retention receipt. This clears no script, submission, measurement or price.

Expected static selection is source lane 1 of existing h200_64_prefill_00000, groups 3-87/88-90, physical/live 1/0, gathered width 6131 and standalone_legacy context. Actual: PASS STATIC SELECTION ONLY. The 1,190-byte original training JSON matches SHA-256 1ae4e4ac44650bf41049b7daca9bbf38f1c22723af8875a67373ba4663cf2370; all four source frames remain [6128,1,1,1], with only lane 0 live. Exact source path and complete selected input are in evidence/d31_source_event_attribution_20261101_01/selection01.json. No raw CSV, estimator, model or Simulator was read or executed for this check.

The review inspects the original/current MoE wrapper, DeviceTimer, TimerStatsStore and RecordFunctionTracer as text, plus completed source-timing/follow-up evidence. It establishes feasible interception boundaries, not measured GPU behavior. The added tracer must close before native paired RECORD_FUNCTION starts, including optional export failures; original events, inference mode, L2, samples, callable and native exceptions remain. All twenty samples per operator require unique same-pass kernels with thread/device/stream identity; constant counts alone are insufficient. Event-minus-kernel duration is unexplained duration, not a demonstrated timer or idle-time cause. Non-reproduction or perturbation gives unknown, with no replacement price.

The two existing automatic observers continue unchanged. Their last consumed 04:16:34 HKT prefix has 112/268 complete H20032/H20064 cache-load records and no forward or first rejection. No actual masked-source need has been established; therefore implementation and GPU execution remain pending. A different actual blocker takes priority. The prior event-allocation intervention, sixteen-source trace diagnosis, H20032 single-kernel investigation and closed CV/L2 diagnostics are not repeated.

Verification uses bounded standard-library reads from the main worktree with /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B, Python3.10.6/GCC11.3.0, ulimit -Sv 31457280 and timeout 60s. The exact selection source is /data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/prefill_cuda_event/stage/profile_artifacts/moe_inputs_train.json; read bytes, compute its existing SHA, parse JSON and check input id, source frames, live query lists, gathered width and context. Exit 0 and all expectations pass. No production module changed and no repeated model/support/fidelity test was needed; existing 77/77 and 519/519 results stand.

D31.10, within-run CV ≤5%, whole-frame exclusions, full physical timing scope, PREFILL/source96/L2 and BF16live11 limits remain. No diagnostic output enters profiling bundles or caches; no GPU, OSS or Pi operation occurred. No new G/E result exists. Mainline remains actual runtime consumption -> compatible inputs and complete position coverage -> routing review -> clean G/E.

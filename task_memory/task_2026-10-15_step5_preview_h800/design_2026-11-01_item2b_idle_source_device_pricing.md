# D31.11a idle source device pricing

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Complete both native packages;324 receipts and6480 paired samples pass checks. Numerical qualification and runtime coverage remain open. |
| 2026-11-01 | Record the analyzer-confirmed producer/target design and review corrections for complete association and physical_point role isolation; native measurements remain pending. |

## Decision and evidence

YC selected cause-A option 1 and cause-B R2 in `requirements.md`, D31.11. Analyzer `ses_e6a3a0095ffeoFHL1LU6uTFk74` confirms option A: produce fresh same-width CUDA_EVENT PREFILL profiles with paired device-activity statistics. The implementation belongs to ticket 10 (producer) and tickets 16/22 (shared measured-price consumption). It changes one operator-pricing domain, not scheduling or gate definitions.

The observation-only run `exp-1101-133108-318346` explains idle-lane CUDA_EVENT intervals as host dispatch and the untimed L2 eviction race. It supplies a causal explanation, not training prices. Existing KERNEL_ONLY PREFILL data is at width 2/4; runtime idle queries are at 6129/6131. Reusing it would require a new cross-width identity rule and would omit topk's device copies. That option is rejected.

## Producer and measurement contract

`MoEWrapper._profile_cell_callable` already measures CUDA_EVENT durations and runs the same callable in a paired RECORD_FUNCTION pass for kernel counts. Reuse that pass and `parse_device_activity`; do not add another profiling campaign or overwrite event statistics.

- Each of the 20 paired iterations has a unique root around its measured callable.
- L2 eviction, tracer priming and untimed prefill_hot preparation stay outside the measured root.
- Operator activity sums its kernels and device copies in milliseconds. Copies do not increase kernel count. This is device-active work, not an elapsed event interval or a host-launch estimate.
- Additional columns are `time_stats.<op>.device_activity_{min,max,mean,median,std,count}`. Preserve the original six event statistics and `kernel_count`.
- Per-cell receipt identifies the frozen cell, trace file, iteration roots, operator annotations, per-sample duration/count and excluded activity. Retain referenced traces with the CSV.
- Missing or ambiguous measured associations must not become a price. Ordinary count checks and native exceptions remain visible.

Review P1 exposed a missing-copy-launch counterexample: kernel count remains valid while a GPU copy loses its CPU link and is omitted. The pricing caller therefore rejects `skipped_uncorrelated_activity_count > 0`; it still excludes preparation whose root-external launch is proven. The shared parser's existing behavior is not changed for unrelated consumers.

## Single pricing rule and model identity

`step5_moe_duration_statistic` selects device activity only for PREFILL, CUDA_EVENT, source-owned (`ep_agnostic`) operators and local live rows zero. It uses event duration otherwise. DECODE and KERNEL_ONLY semantics remain unchanged.

A partition can include active and idle source rows. Materialize one declared fit target, `time_stats.<op>.source_pricing_median`, from the row's selected basis. Raw CSV fields are not rewritten. Include `live_routing_token_count` when required so equal physical widths cannot average active event and idle device targets. Record the target, idle/live basis mapping and feature columns in the existing measurement/cache identity. Duration and paired count models share that identity and exact feature keys.

The existing same-width gathered/source binding selector remains authoritative. No second donor selector, cross-family lookup, identity relaxation, new configuration flag or fallback is introduced. A missing selected statistic or an old idle event-price model fails explicitly.

### Role isolation for supported physical_point inputs

Review P2 and analyzer `ses_e69f6d709ffeKcnlt8Me5ExZ7x` reproduce a regression when a shared manager trains PREFILL and DECODE against one native-position CUDA_EVENT physical_point input (DP2/EP16, graph `none`). Role-blind dedup trains only the first role; role-blind registry metadata can also overwrite distinct prices. Both P→D and D→P fail, so dedup alone is insufficient. The path is supported and must not be disabled to hide the regression.

Reuse the existing `prediction_cluster_type` role-binding field for native-position CUDA_EVENT physical_point models, as already done for operator_curves. Carry it consistently through FFN training signatures, duration/count selected native metadata, requested model binding and both physical-point candidate selectors. Do not change generic registry/hash algorithms or legacy non-position/KERNEL_ONLY identities. Pricing policy uses configured cluster role because source frames have no role; source live rows still come from actual metadata. Gate feature projection uses the selected model's declared schema.

Required regression: one real shared manager/dedup/registry, both P/D initialization orders, absent and explicit physical_point coverage, cold/warm caches and strict wrong-role/source/width rejection. P idle uses device activity, P active and D use event duration; equal physical widths must retain distinct live/idle gate keys.

## Qualification and runtime evidence

Analysis, whole-cell admission, consumer verification, fitting and held-out comparisons use the same row-specific basis. Keep raw event quality and its failure reasons separately from selected-price quality. R2 is applied to exact selected statistics: CV ≤ 5%, or one kernel, median < 0.010 ms and std ≤ 0.001 ms. Device count must be 20; kernel counts come from the paired pass. Held-out rows never enter training.

Kernel gap, host launch/drain and the lane maximum do not change. Observed active pre-dispatch is 557.6–602.8 µs versus idle activity about 19–21 µs, so these measured active classes dominate the barrier. This is not an invariance claim for future small inputs or full E2E behavior.

## Native measurement and acceptance

After ordinary source review, affected tests and committed-source fidelity, build two fresh full PREFILL CUDA_EVENT packages using `moe_curve_stage.py` and the original frozen inputs:

| Case | GPU / group | Train / heldout cells | Historical launcher wall |
| --- | --- | --- | --- |
| H20032 topology | 1 H200 / step_main, non-preemptible | 36 / 72 | 430.63 s |
| H20064 topology | 1 H200 / step_main, non-preemptible | 72 / 144 | 270.30 s |

They may run in parallel within D31.2/D31.11 authorization. Historical combined cost is about 0.195 GPU-hours, not a guaranteed new runtime. Use fresh generations and personal cloud destinations; preserve image/source pins and the local launcher lifecycle. CPU dry run is preparation, not native admission.

Release order: complete 324-cell native inventory and trace/sample verification → selected-statistic qualification and 10 cause-A keys → combine with cause-B's 19-key rebuild → actual H20032/64 position coverage → analyzer/routing review → clean G/E. Default fidelity must remain 77/77 identical and cache names 519/519 equal. Synthetic tests, old diagnostic observations and successful job exit do not close native quality or E2E acceptance.

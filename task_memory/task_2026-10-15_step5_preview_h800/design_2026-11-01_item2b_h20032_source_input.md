# D31 H20032 PREFILL KERNEL_ONLY source supplement design

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Apply ordinary-review F001/F002, accept the input replacement plan and defer the unsupported capture route. |
| 2026-11-01 | Record the reached H20032 source-input cohort and a conditional one-cell hypothesis; production supplement remains withheld. |

Date: November 1, 2026, Asia/Hong_Kong. Disposition: **compatible-input target identified; production supplement remains withheld because no cause-supported measurement method is established.** This is a design/review candidate for one reached constructor partition, not an implementation or execution clearance.

The completed diagnosis is reused without reopening payloads or CV analysis: [diagnosis](/data/ycfeng/tmp/d31_scheduler_geometry_20261101_01/diagnose_h20032_paired_source01.md) and [binding metadata](/data/ycfeng/tmp/d31_scheduler_geometry_20261101_01/h20032_paired_source_metadata01.json). The terminal established a missing paired `moe_gating_linear` during construction; the precise partition below was inferred from retained metadata and constructor order, not captured failure locals. It establishes an input need, with no source-forward or position coverage evidence.

**Relationship to the conditional design.** The prior [source-event design](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-01_item2b_source_event_attribution.md:12) and [C01–C04 review](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_source_event_attribution_20261101_01/review_source_event_attribution01.md:23) select H20064 CUDA_EVENT, masked source physical/live `(1,0)`, gathered width6131. This H20032 KERNEL_ONLY width2 constructor failure **does not satisfy that exact C01 predicate or release its CE observation**. Its principles remain useful: tie observation to an actual need, preserve native lifecycle, associate every sample uniquely, and keep interpretation observational. The H20032 native KERNEL_ONLY pass already uses `RecordFunctionTracer`; adding the proposed H20064 CE tracer would not answer this failure and must not create nested profilers.

**Exact compatible-input target.**

| Field | Required value |
| --- | --- |
| Role / family / coverage | `PREFILL / KERNEL_ONLY / operator_curves` |
| Routed group / gathered physical rows | `88-90 / 2` |
| Source input | `h200_32_prefill_00001`; lanes0 and1 each physical1/live0, all-dummy, empty query/context lengths, `standalone_legacy` |
| Source operators | FP32 `moe_gating_linear`, with the applicable `moe_gating_routing_topk` from the same qualified source frame |
| Gathered operator | BF16 `moe_grouped_gemm`; existing incomplete model `3803527e` |
| Native context | `TRITON / TritonExperts`, `native_experts_inclusive`, `position_cyclic`, `defer_input_quant=false`, `quant_dtype=null` |
| Activation layouts | Source and gathered columns4096, `bfloat16`, element_size2; no scale layouts |
| Selected metadata | `prediction_cluster_type=prefill`, `moe_layer_ids=88-90`, `gathered_physical_rows=2`, `moe_prediction_coverage=operator_curves` |
| Original native source | `item2b_h20032_prefill_kernel_only_20261030_01`; receipt SHA-256 `b99bc33b7e17f1256e970a93be5698544a2b52c11ab0683029b2c75e18f87a09` |

The constructor iterates **every** matching gathered binding, then requires its applicable paired source models: [step5_moe_curves.py:22](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/execution_time_predictor/step5_moe_curves.py:22), [same file:60](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/execution_time_predictor/step5_moe_curves.py:60), [same file:74](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/execution_time_predictor/step5_moe_curves.py:74). Appending a new complete pair while retaining the old incomplete binding would still fail. Future input assembly must replace that selected PREFILL/KO/88-90/width2 cohort with a complete newly qualified source/gathered cohort sharing the full new `native_context`, `native_source` and `selected_native_metadata`. Preserve the historical originals/exclusions. Do not relabel a new source to attach it to `3803527e`. Reuse existing complete FP8, CUDA_EVENT and DECODE cohorts; another generation's FP8 output need not enter the assembly.

**Producer inputs and reuse.** Recorded input hashes below are inherited, not recomputed.

- Training: `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_kernel_only/stage/profile_artifacts/moe_inputs_train.json`; SHA-256 `82c5232b11c3129eac8e4746d52db7f71fe6b141eecce7c1ac13ef89171e921a`.
- Held-out: `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_kernel_only/stage/profile_artifacts/moe_inputs_heldout.json`; SHA-256 `34da1eda762f09fe1e3e8361bd4a541fb6e42152153551c975a56c6c3669e86b`; id `h200_32_prefill_00001_heldout_original`, evaluation only.
- Existing withheld package: `/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20032_prefill_kernel_only_source_followup_20261031_01/stage`.
- Recorded producer checkout: `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`, pin `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`; image `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`.

The retained preparation/command receipts are `evidence/d31_item2b_prefill_source_followup_20261031/ready_packages02.json` and `exact_prepared_producer_commands.json` in the task directory. Reuse this preparation through the existing stage driver after a measurement method is decided; do not alter the frozen package to invent an intervention. Its recorded train command, shown for future reuse and **not to execute now**, is:

```sh
bash tests/integration/step5_profiling/run_on_worker.sh \
  -m frontier.profiling.moe.main --disable_ray --num_gpus 1 \
  --models stepfun-ai/Step-5-Preview --num_tensor_parallel_workers 1 \
  --expert_parallel_sizes 16 --num_tokens_list 2 --max_tokens 2 \
  --precision BF16 --profile_method record_function --device h200 \
  --load_distributions balanced --num_samples_per_distribution 1 \
  --routing_runtime_path position_cyclic --yes \
  --source_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e \
  --model_config_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e \
  --routing_input_file profile_artifacts/moe_inputs_train.json \
  --output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_prefill_kernel_only_source_followup_20261031_01/train/moe
```

The held-out command changes only `--routing_input_file` to `profile_artifacts/moe_inputs_heldout.json` and `--output_dir` to `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_prefill_kernel_only_source_followup_20261031_01/heldout/moe`. The existing launcher command also remains withheld:

```sh
bash /data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20032_prefill_kernel_only_source_followup_20261031_01/stage/submit_with_env.sh
```

The existing CLI has no routed-group filter. Its fixed width2 manifest produces36 physical cells per split, including18 for the target BF16 group; train plus held-out is72 cells. This bounds reuse, rather than proposing new shapes or a profiling campaign. Existing package resources are1 non-preemptible H200,8 CPUs,32GiB on `step_main`; its14400s timeout is a4 GPU-hour ceiling, not a measured cost. Recorded CPU build/verify costs were approximately5.58s/4.04s. Native duration remains unmeasured.

**One proposed discriminating observation.** The completed router diagnostic places its late H20032 all-dummy outliers inside a single GEMM, with no within-scope device gap; it rejects a first-call-only explanation. Its exported summary does not retain preceding eviction/launch timestamps or concurrent-activity attribution. The separately cited linear-operator variance report studies final_residual, post_attention_layernorm and input_layernorm. Its L2/launch/local-activity comparisons are an analogy for a possible discriminator, not observations of this router GEMM. See [completed variance report](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/test_report_2026-10-31_item2b_l2_source_variance.md) and [source-timing review:60](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/review_2026-10-31_item2b_source_timing.md:60). No established causal hypothesis supports an unchanged production retry or timer/L2/warmup repair.

The missing observation is whether foreign CUDA-context work overlaps the actual long GEMM in the same invocation. Candidate hypothesis, explicitly unconfirmed: overlapping work from another context contributes to the duration increase. The smallest discriminating observation would select **one training source cell, group88-90/lane0**, retain both original source frames and native gathered preparation, and capture one original20-sample KERNEL_ONLY pass with a complete, microsecond-resolution device timeline covering all CUDA contexts on that device. Keep the original callable, inference mode, warmups, L2 eviction, native tracer, synchronization and all sample ordinals. Associate each native GEMM interval with same-clock kernel/memory activity and context identity across all20 calls; ordinary calls provide the within-pass comparison. No additional shape, family, lane, held-out run or repeated variants is proposed.

A long GEMM with verified complete capture and no overlapping foreign-context activity falsifies this overlap explanation for that invocation. Overlap with long samples is an association, not proof of causation or permission to change execution. Similar overlap for ordinary samples weakens specificity. No reproduced long sample, incomplete context capture, ambiguous association or a changed timing regime yields UNKNOWN and stops this bounded observation; it does not trigger retries. Observer perturbation remains a limitation.

Proposed observation budget:1 non-preemptible H200, one cell/pass, maximum600s including setup/capture, at most0.167 GPU-hours. This is a proposed stopping budget, not a verified runtime estimate. Diagnostic output never becomes profiling input. **Execution prerequisite remains open:** inspected `RecordFunctionTracer` supplies native process CPU/CUDA activity but does not establish complete foreign-context capture ([record_function_tracer.py:28](/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7/frontier/profiling/utils/record_function_tracer.py:28)). An existing capture facility must first be shown to provide that coverage and coexist with the native Torch/CUPTI profiler. No such execution-ready mechanism or observation command was established; no new collector, profiler stacking or production fix is assumed here.

**Finite next step and limits.** Ordinary Codex review accepts the exact cohort/input replacement plan after the two documentation corrections below. The parent capability check establishes no executable all-context observation, so this diagnostic is deferred and no further capture-tool development or substitute run follows. Retain the source gap as unresolved. If a result establishes a specific cause-supported measurement method, decide that method before preparing one fresh production cohort through the existing stage path; then apply the unchanged5% within-run CV, physical/live identity, applicable paired-source, curve-support and whole-frame exclusion rules. Preserve both frames in production preparation and every sample. At least one complete qualified source frame may supply this same physical/live key; requiring both lanes to pass would be a new gate and is not proposed. Held-out data stays evaluation-only. There is no qualified-source reuse for this native binding in the completed diagnosis.

This file closes the requested design deliverable, not the constructor gap. Unresolved: failure locals, causal mechanism, complete all-context observation facility, observer perturbation/cost, new production qualification, later bindings and actual position demands. Source geometry fields are CPU observations, not canonical runtime coverage or profiling admission. D31.5/7/10 were retained in the scope self-check; no additional review/cache/CV campaign, fitting, initialization, prediction, source edit, GPU/platform/OSS action or process control was performed. The only written artifact is this file; the parent's runtime and accepted regressions remain outside this sidecar.

**Ordinary review disposition.** Epicurus accepts the input-cohort replacement plan. F001 corrects the exact top-k identifier to `moe_gating_routing_topk`. F002 restricts the router evidence to its actual single-kernel/late-outlier findings and labels the linear-operator evidence as an analogy. Both documentation fixes are applied and checked by the parent, without another review chain or dataset audit. Selection must contain exactly one complete gathered binding at this width; a second complete binding is also ambiguous. Source/gathered typed identities retain their existing EP-agnostic versus EP16 distinction. Review: `evidence/d31_scheduler_geometry_20261101_01/review_h20032_source_supplement_design01.md`.

**Measurement disposition: DEFER / KEEP WITHHELD.** Local `nsys` was absent; the locked worker's actual capture tools and versions remain unverified. Official documentation does not establish a complete foreign-context kernel/memory trace or coexistence with the native profiler in this environment. Context-switch records are a different observable and are not substituted. Readiness record: `evidence/d31_scheduler_geometry_20261101_01/h20032_design_readiness01.json`. This concludes the bounded design/feasibility slice; it neither repairs the constructor nor qualifies inputs. Continue the existing corrected H20064 runtime and consume its actual result.

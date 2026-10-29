# D31 Item 2b design and source review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Close against the updated design: recognize the 680-row inventory, caller and staging corrections; choose internal-repeat L2 eviction; retain A3/D as a bounded unresolved-seam finding. |
| 2026-10-29 | Record one ordinary Codex review of E, A3/D, L2, and B/C against source c6526b39 and the new Item 2b design; include the lead's internal-repeat and operator-staging clarifications. |

## Verdict and review boundary

**Preparation review complete. E is ready under the explicit selection/count conditions below; L2 is ready with the internal-repeat placement chosen below. A3/D is not implementation-ready.** Source-count construction exists, but the operator-curve/strict-receipt seam with the measured backend remains unresolved. B's no-new-price disposition is accepted. C is limited to two stage-boundary gap charges. This is one bounded review, not a design of the full A3/D implementation.

This verdict does not block E/L2 on completion of A3/D. The existing Item 4 G/E verdict remains the prerequisite for implementation and new profiling. The user reports both original G/E processes still active, with no verdict; this review neither inspected nor relaunched them.

Reviewer: Codex, one ordinary review, using Standards and Spec checks without additional agents. Source baseline: `c6526b391c0d9911858570efebf12af2cdb12a37`. Documentation HEAD: `a5d59bd8d37d677990e56177a988cdb75baba1d9`. The committed `frontier/` and `tests/` diff between these revisions is empty.

The only authored file is this report. No implementation, tests, simulation, GPU work, submission, staging package, input table, commit, or running clean checkout was changed. Other-session files are outside this review. The lead owns E2E provenance, monitoring, detailed retained-profile metadata checks, and preparation-command verification.

Paths below are relative to the worktree root. `T` denotes `task_memory/task_2026-10-15_step5_preview_h800`; `P` denotes `/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04`. Source line references describe the reviewed baseline.

Required records inspected: `T/requirements.md` D31 and the 2026-10-29 continuation; `T/plan.md` Item 2b, Item 4, and relevant Item 5 disposition; all of `T/design_2026-10-29_item2b.md` and `T/review_2026-10-29_item5_kernel_counts.md`; the retained collective-scope review and collective/queue reports; Item 4 family-fix evidence and current progress. Older slope conclusions superseded by the kernel-count review are not acceptance evidence. The closing read includes the lead's updated design: 680 retained rows, the shuffle-before-grouped caveat, the internal linear repeat, and the correct operator-staging path. These corrections are acknowledged as incorporated, not reported as still missing.

## Standards assessment

The design correctly keeps D31.10 operator-derived prediction, one source-count implementation, existing phase/count ownership, and the completed Item 5 no-price decision. No whole-step table, residual fit, count multiplier, or extra host constant is needed.

Implementation must preserve those boundaries:

- Put E's inclusive-scope classification in one CPU-safe metadata owner. Adding another measured implementation should require one classification entry, not changes at every caller. Core inference must not import GPU-heavy profiler modules to discover that classification.
- Keep A3/D's count policy separate from its measurement coverage. Missing exact evidence is an error on the existing exact path, not permission to fabricate a context, strip `routing_source`, or catch an exception and use a different estimator.
- Keep L2 eviction in producer invocation loops, outside operator timers. Do not change general timer/tracer semantics or broaden this into an attention-profiler rewrite.
- Use the existing operator-profile staging path described below. A serving diagnostic staging script is not interchangeable with it.

These are design corrections within the requested behavior, not a recommendation for a broad refactor or new user flags.

## 1. E: selected native-expert identity and paired shuffle omission

### Finding E1 — implementation must select the actual grouped model before deciding scope

**Priority: P1; condition for the immediate E implementation.** The producer emits the necessary identity, but the generic Step training path drops it. `frontier/profiling/moe/moe_vllm_kernel.py:52` maps the native backend/class columns; its native branch at `:918–969` measures `NativeRoutedExperts.apply`. `frontier/profiling/moe/fp8_block_experts.py:182–208` calls the finalized modular implementation. The separate `MoETokenShuffler` timer at `moe_impl.py:462–471` measures alignment already covered by these complete native-expert observations.

In contrast, `frontier/execution_time_predictor/step5.py:647–668` retains precision/source identity but not `moe_native_backend` and `moe_native_experts_class`. `_step5_ffn_model` in `sklearn_moe_execution_time_predictor.py:108–133` is the existing selector for the active physical layer, measurement family, precision, and typed contract. An unqualified `_predictions["moe_grouped_gemm"]["_model"]` or the last grouped prediction is not that selection.

Minimum implementation:

1. In `step5_operator_training_rows`, retain both native columns in the selected grouped-GEMM training group's measurement identity before the model/cache identity is computed. Validate the group after its existing family/precision/contract selection. Reject conflicting pairs, one-sided identity, and partially missing identity. A genuinely identity-free legacy group keeps separate-shuffle semantics. Do not require every row of a mixed FP8/BF16 input file to have one global pair.
2. Classify the measured inclusive pairs in one owner: `DEEPGEMM / TritonOrDeepGemmExperts` and `TRITON / TritonExperts`, supported by the inspected producer and retained rows. An unknown declared native implementation requires classification; it must not silently become inclusive or legacy. Preserve the same identity on duration and count models.
3. In `_get_moe_shuffling_time` (`moe_operator_times.py:575`), select `_step5_ffn_model("moe_grouped_gemm")` when an active measured Step layer is bound, and inspect that model's measurement identity. For a classified inclusive scope, omit the shuffle before accessing its prediction cache or recording its count. Preserve public argument validation. The omission must not require a usable shuffle model when the selected expert implementation already owns that work.
4. Use the existing identity reader/cache (`prediction_model_registry.py:731–741`) and model selection. Do not scan CSVs per layer, add a runtime flag, or subtract a guessed gap later.

### Finding E2 — caller order and unbound legacy callers must be explicit

All four actual call sites of `_get_moe_shuffling_time` were inspected:

| Caller | Source | Order/context | Required disposition |
| --- | --- | --- | --- |
| `_get_layer_execution_time` | `sklearn_moe_execution_time_predictor.py:866` | Shuffle precedes grouped GEMM; wrapper at `:693–706` binds the measured layer. | Select grouped identity proactively; a previous grouped cost cannot be used. |
| `_predict_moe_layer_time` | Same file, `:1321` | Grouped GEMM precedes shuffle; wrapper at `:1158–1172` binds the measured layer. | Use the same common omission, not a second local condition. |
| `predict_monolithic_decode_shared_domain_lane_moe_times_ms` | `moe_operator_times.py:248` | Shuffle precedes grouped; this method does not establish measured-layer context. | Preserve its unbound legacy behavior. If measured Step use is added, bind the actual layer/family at this boundary first. |
| `_simulate_routing_per_layer` | `moe_routing_workload.py:835` | Grouped precedes shuffle; no measured-layer context established here. | Same legacy disposition; do not infer a Step layer from a stale prediction cache. |

No production call sites of the last two methods were found in `frontier/`; their observed callers are tests (`test_moe_predictor_layer_id_semantics.py:811` and `test_typed_ep_predictor_contract.py:656,693`). They do not justify expanding this change into a runtime refactor. Their disposition is part of the review, rather than an assumption that all callers have Step context.

The existing exact-position path uses `_predict_step5_position_execution` and `get_moe_profiling_operators(context)` and already excludes separate shuffle. Leave that path's accounting intact.

### Count ownership and acceptance

`kernel_gap.py:134–180` collects counts for the active layer scope, and `execution_time.py:535–574` consumes them by operator/phase. Returning zero after a shuffle lookup can leave its recorded count charge. Skipping that lookup removes both owners naturally.

The retained nine-request DP4 sample contains 88 waves and charges shuffle duration `0.7431934630951222 ms` plus 352 gap counts. At its existing measured proxy, those counts contribute `0.15131517070685158 ms`; the duplicate totals `0.8945086338019739 ms`. These values describe that sample only. They are not a correction constant or a prediction of the eventual E2E change. Removing an actual positive error may worsen G's negative TPOT error.

After the Item 4 verdict, focused acceptance should use the public prediction result with deliberately different FP8/BF16 and PREFILL/DECODE family values, including the shuffle-before-grouped caller and an eager control. Verify no shuffle query/count in the inclusive case, preservation of both in legacy cases, rejection of mixed identity, correct cold/warm cache selection, and unchanged exact-position behavior. An actual short DES component sum must confirm duration and gap ownership before a new full G/E comparison. These checks were not run in this review.

## 2. A3/D: concrete seam proposal and remaining blocker

### Finding AD1 — widening the scope validator cannot create operator-curve inference

**Priority: P1 for A3/D; follow-up blocker, not an E/L2 blocker.** The new design correctly notices the exact-source path, but several earlier and later owners also require it:

| Existing owner | Actual constraint |
| --- | --- |
| `moe_routing_policy.py:99–146,159–207`; `moe_routing_workload.py:552–609` | Immutable request-owner intervals, physical/live widths, position residues, and workload cache identity already exist. The current geometry guard is PP1/TP8/DP2/MoE-TP1/EP16, P/D, without MTP. Reuse the source/count machinery. |
| `sklearn_moe_execution_time_predictor.py:599–602` | A source policy binds collective profile inputs before parent initialization. The base binding/plan interface raises by default; `MeasuredCCBackend` does not implement this exact-plan path. |
| `prediction_family_trainers.py:141–147,212–215`; `moe_dataset_training.py:52–97,376–437,594–596` | Selecting `position_cyclic` forces native operator-facts training and metadata registration, not generic load-curve training. Missing bindings are deliberately rejected. |
| `moe_routing_workload.py:136–242` | `_step5_position_queries` matches exact source frames, including positions, to retained physical rows and then exact native compute context to collective plans. |
| Same file, `:763–774` | A lane with `routing_source` requires actual native point context to construct grouped features. |
| `sklearn_moe_execution_time_predictor.py:150–167` | The global position runtime path requires exact paired feature keys even when `context=None`. This also reaches local norms/shared/merge queries, not just routed experts. |
| `moe_operator_times.py:78–155` | Position pricing requires positive exact operator proofs and actual collective plans, and returns physical-frame/finite-cost evidence. |
| Same file, `:781–790` | The generic grouped path returns zero for empty local assignments; that is not valid evidence about a measured physical native launch. |

Thus neither a validator edit nor passing merged04 through a context-free query is a complete A3 solution. No supported measured-backend curve path can be enabled at the current baseline merely by changing the runner's routing option.

### Minimum seam recommendation; exact decision remains open

The supported reuse point is the operator/communication selection at the start of `_predict_step5_position_execution` (`sklearn_moe_execution_time_predictor.py:228–255`). Its existing local norms/shared/merge, attention, and stage assembly can be shared. Preserve the exact branch through `_step5_position_queries` and `_predict_step5_position_operator_times`; a curve branch must be selected explicitly from the registered measurement contract, before any exact lookup or backend binding fails.

The unresolved decision is **how selected model metadata distinguishes operator-curve coverage from exact physical coverage consistently across registration, constructor binding, feature construction, and `_predict_step5_ffn_operator`**. No existing discriminator connects those owners. Selecting by backend alone, removing `routing_source`, passing `context=None`, or catching a missing-receipt error does not resolve it. The global position check still enforces exact keys, including local norms/shared/merge. Retain this as an A3/D blocker; this review does not prescribe a new schema or full implementation.

Two concrete constraints guide that follow-up:

- Reuse `moe_native_binding_context` (`frontier/moe_load_imbalance.py:63–76`) for invariant implementation/source identity and the existing actual local-count feature builder. The source-local schema already has `num_tokens` and `live_routing_token_count` (`moe_dataset_training.py:88`). The generic `MOE_LOAD_IMBALANCE_FEATURES` lacks gathered physical `num_tokens`; equal local assignments can therefore hide different physical widths, especially empty ranks. The follow-up must define a measured feature schema that retains that distinction. `STEP5_NATIVE_EXPERT_SCHEMAS` (`step5_cost.py:51–73`) instead needs actual Triton padding or DeepGEMM capacity/alignment receipts; those cannot be synthesized from a neighboring point or a universal padding formula.
- Reuse `_predict_dp_dispatch_combine_times` (`moe_operator_times.py:361–399`), which already uses `dp_forward_shape`, `step5_dispatch_row`, row bytes, graph mode, and `predict_dp_rows(..., "ATTN_DP")`, plus existing routed/shared TP prediction and scheduler waits. Check its row vector against source physical widths and preserve the backend's coverage checks. Use ordinary communication times for inferred scalar costs. A fabricated `CollectivePlanCost` would additionally suppress ordinary collective gaps through `execution_time.py:550–555`; it would change accounting as well as misrepresent evidence.

### Finding AD2 — measurement scope and coverage are still unresolved

The updated design records 680 rows across the two merged04 MoE tables, 340 per file, with complete native backend/class identity. This supports E. These rows carry load features but lack the position native-context/physical receipts required by the existing position trainer; their router is `standard_fused_topk`. They must not be relabeled as source-position measurements. The lead's inventory is `T/evidence/d31_item2b_design_20261029/profile_scope_inventory.json`; detailed metadata and profile admissibility remain with the lead.

Reuse `_profile_position_cell` (`frontier/profiling/moe/moe_wrapper.py:932–1018`): it constructs real positions/masks, runs source-local preparation, gathers actual operands, and measures the requested physical scope. `moe_impl.py:337–351` invokes native `select_experts` under the padding and routing-position contexts. This is the relevant D producer, including native padding masks.

Two scope details must be settled before A3/D implementation/profile acceptance:

- `NativeRoutedExperts.apply_prepared` (`fp8_block_experts.py:170–180`) excludes source preparation/communication and includes expert finalization; merged04's full `.apply()` scope includes preparation. Use separately measured source preparation and gathered expert scopes from one compatible measurement contract. Do not combine prepared-scope rows with full-apply rows or count preparation twice.
- `_profile_cell_callable` (`moe_wrapper.py:320–351`) runs `ACTIVE_STEPS` event observations but only one traced `run()`. In RECORD_FUNCTION mode that is one duration observation. Repeat the traced physical callable with the existing active-step count and untimed per-observation eviction before claiming D31.5 within-run CV. A single observation summarized as `std=0` does not establish stable timing. Keep duration/count scope pairing.

Before switching the runner, selected source-position rows must cover the actual P/D layer groups, FP8/BF16 implementations, DP2/DP4 physical widths, live loads, and reachable empty/all-dummy frames. The curve branch must query measured empty launches rather than inherit the generic zero shortcut. Verify duration/count behavior for different position intervals sharing valid features, and reject uncovered feature combinations before formal E2E. Independent min/max bounds on every feature alone do not prove coverage of an arbitrary joint load/shape combination.

**Remaining A3/D blocker:** no declared curve coverage contract is currently registered through all the listed owners, the physical-width/load schema is unsettled, and no accepted source-position measurement set establishes its empty-launch behavior for the required geometries. The plan's existing load model alone cannot supply those facts. Keep A3/D open for a focused follow-up decision and real operator-input validation. Then widen only supported Step P/D geometries and update the incorrect equal-count comment/`balanced` selection in `tests/integration/step5_pd/frontier_workload.py:83–85`. Do not change that selection now.

## 3. L2: actual repetition and cache order

### Finding L1 — wrapper-only eviction leaves 19 of 20 linear block observations warm

**Priority: P1; immediate design correction.** `LinearOpWrapper` passes `ACTIVE_STEPS` as `GPTModel.num_repeat_steps` in RECORD_FUNCTION mode (`frontier/profiling/linear_op/linear_op_wrapper.py:79–90`). It calls that model once under the tracer (`:220–226`). `GPTModel.forward` repeats the same block internally (`linear_op_impl.py:1173–1192`). Consequently, eviction before each wrapper model call would precede only the first of 20 block observations. The updated design now records this issue and proposes moving repetition to the wrapper, subject to this review.

**Concrete choice: retain the existing GPTModel repeat loop and put untimed eviction at the start of every repeat, before its repeated embedding/block work.** Provide the worker-owned reusable eviction operation to this profiling-only model. This one repeat owner covers RECORD_FUNCTION's 20 repetitions and CUDA_EVENT's single internal repeat per outer call. Do not add a second linear wrapper eviction for the same observation, and do not change the generic timer.

This is smaller and preserves observation cardinality better than moving the loop into the wrapper. `forward` performs one embedding/residual setup before its loop (`:1161–1172`), repeats embedding/cast/block/final-residual work inside it, and executes optional MTP fusion/lm-head once after the loop (`:1194–1212`). Twenty wrapper calls would repeat the outer embedding/residual initialization and turn those once-per-forward MTP scopes into twenty observations. The selected internal placement preserves those behaviors. D31 keeps MTP off; this change should not alter MTP invocation counts as a side effect.

Warmup and measured sample counts stay explicit; clear warmup stats as today. Eviction must remain outside every `vidur_*` scope and event interval. A warmup call reaching the same repeat hook is not a measured sample and must not change the accepted sample count.

### Finding L2 — all used collectors and their ordering must be covered

Use one reusable byte buffer sized to twice the actual device `L2_cache_size`, allocated once per worker and read on the measurement stream. Invocation belongs at each actual observation boundary, including these independently executed paths:

| Producer path | Required eviction location |
| --- | --- |
| Linear RECORD_FUNCTION and CUDA_EVENT | At each existing `GPTModel.forward` repeat, as chosen above. |
| `MoEWrapper.profile_gating` (`moe_wrapper.py:502`) | Each measured combined hot-prefix/router invocation, after tracer entry when traced. |
| `profile_shuffling` (`:557`) and `_profile_with_loop` (`:802`), when selected | Each actual shuffle/grouped observation in their RECORD_FUNCTION and event branches; a top-level `profile` hook is insufficient. |
| `_profile_cell_callable` (`:320`) | Every event observation and every observation in its separate tracer pass; the latter also needs repeated samples for D as described above. |
| `_collect_record_function_stats` (`moe_vllm_kernel.py:670–694`) | Inside the active-step loop, immediately before opening the operator record-function scope. |
| `_collect_cuda_event_stats` (`:644–667`) | Inside the active-step loop, before the start event is recorded. Both full-native and older low-level grouped branches use these collectors. |

`MoEWrapper.__init__` returns early for position cells (`moe_wrapper.py:229–233`), so any shared wrapper-owned buffer must be initialized before that return. Pass/reuse it for the collectors; do not allocate it for each observation.

Required order for traced observations is **warmup -> tracer entry/prime -> eviction -> optional hot prefix -> timed operator scopes**. `RecordFunctionTracer.__enter__` primes CUDA capture and synchronizes (`frontier/profiling/utils/record_function_tracer.py:28–47`); flushing only before tracer entry leaves another intervening cache user. For event timing, enqueue eviction before the start event on the same stream. Neither eviction nor prime kernels belong in operator time or kernel count.

`_run_gating_with_runtime_context` (`moe_wrapper.py:291–318`) deliberately executes the PREFILL hot prefix before gating. Evict before this combined invocation, never between the prefix and router.

The existing attention example is narrower than the design's general attention comparison implies: `attention_wrapper.py` has a RECORD_FUNCTION flush before tracer entry, while native Step attention profiling uses its separate `profiling/step5/vllm_wrapper.py`. It is a reference for buffer size, not proof that every current attention family follows the proposed ordering. Keep attention changes outside this slice.

The generic MoE event collector drops the sample `count` from its returned summary and supplies no measured `kernel_count` (`moe_vllm_kernel.py:659–667`). Do not fill those with fabricated values after adding eviction. If the consumed contract needs paired counts, retain an actual same-scope count observation; sample-count evidence must also reflect actual repetitions.

### Staging and acceptance correction

The updated design's staging correction is accepted and supported by source: operator packages use `frontier/profiling/step5/job.py:describe_p0_profiles` (`:160`), `stage_p0_profiles` (`:270`), and `frontier/profiling/common/step5_job.py` through the imports at `job.py:11–13`. `describe_p0_profiles` already selects producer commands and plan/native binding. `canonical_stage.py` is not the operator-table path. Use the existing commands/package for the focused linear/MoE work; no completed attention campaign needs repeating. Position profiles still need explicit routing image/source and position inputs, as the lead records. This review only inspected the source; it did not call preparation functions.

After Item 4's verdict, use focused invocation-order/sample-count checks, then fresh H200 observations of consumed shapes through that operator-profile path. Verify loop coverage, tracer/eviction/prefix order, exclusion of eviction kernels from scopes, positive measured values, actual repeated samples, duration/count pairing where required, and within-run CV <=5%. Preserve existing rows and use a new output generation. A successful invocation or a fake-timer unit check alone does not establish the new cache-state measurements. No such checks or profiles were run here.

## 4. B/C disposition

**B: accept no new price and no reopened campaign.** The completed collective/queue reviews do not admit the candidate statistic: scope, DP endpoint evidence, and within-run CV remain relevant even if a candidate number is favorable. The native/Frontier DP difference contains peer waits and is not a transferable communication price. Keep the currently accepted curves/statistic. E, L2, and A3/D need no new B experiment to proceed within their respective prerequisites.

**C: reject the general missing-count premise; retain the small stage-owner fix.** `T/review_2026-10-29_item5_kernel_counts.md` and the retained `evidence/d31_item5_devtl_20261029/frontier_components_sample.json` reconcile 88 waves and 2,654 explicit counts. Local arithmetic reproduces `2653.999939602697` before stage-serialization rounding. FULL attention's internal event-scope gaps are separately included. Neither the old approximately 1,400 figure nor subtraction from a native kernel total establishes a missing price.

`sklearn_moe_execution_time_predictor.py:1538–1559` already predicts input-cast/final-residual into a separate stage owner, including count collection. `StageExecutionTime._model_stage_time_ms` and `model_time_ms` (`stage_execution_time.py:350–374`) consume their durations but omit that owner's boundary gap. This is a consumption issue, not a reason to train arbitrary extra counts.

Minimum C correction: carry only those boundary-owned gap contributions into existing stage aggregation, once, under the selected measurement family. Do not add the entire copied owner's gap: it originates from `layers[0].as_single_layer()` and can retain unrelated layer/communication content. Verify stage slices, the no-attention case, and KERNEL_ONLY versus event-inclusive ownership. Keep the 92 attention root scopes unchanged. At the retained proxy the two counts are `0.0008597452881071112 ms`, about 0.86 microseconds; they cannot explain a 7–9 ms body residual. E and D own their changed counts. SWA preparation stays diagnostic unless an attention residual calls for it.

## Verification limits and route checkpoint

This was source/design review plus bounded reads of retained evidence, using local Python 3.10.6 standard-library CSV/JSON inspection and targeted `rg`/numbered source reads. No test suite, DES, G/E comparison, GPU observation, or producer command was executed. Revision checks were `git rev-parse c6526b39` and `git diff --name-only c6526b39...a5d59bd8 -- frontier tests`; the latter returned no paths. Numerical values above are retained-sample accounting, not new runtime validation or calibration acceptance.

Future runtime changes still require the applicable existing regression checks and the task's 77/77 default numerical fidelity, with the explicit clean-cache option. This review does not upgrade Item 4's previously recorded cache-clean verification limit, the seven deferred failures, or the pending cadence verdict.

The closing check-progress self-check is restricted to this review: requested E/caller, A3/D unresolved-seam, L2 loop/order, and B/C dispositions are complete; implementation and profiling remain undone. D1–D7 are CLEAR for this bounded review. The lead has corrected the earlier S5 caller/staging omissions and recorded the linear-repeat issue; this report resolves the latter choice in favor of the existing internal repeat. The scope check found no additional task/spec change needed. A3/D's unresolved capability is already owned by Item 2b and is not a prerequisite for E/L2. No broader task audit was performed.

Next route for the lead: obtain the original Item 4 G/E verdict; apply E's conditions and L2's chosen repeat placement, implementing/verifying them in separate steps; keep A3/D open for its focused coverage-contract/measurement decision without weakening the exact path; keep B unchanged and handle C's two counts separately. Interpret new E2E residuals only after truthful operator/component accounting. Requirements D31 and the continuation were reread before closing. No task record other than this report was edited.

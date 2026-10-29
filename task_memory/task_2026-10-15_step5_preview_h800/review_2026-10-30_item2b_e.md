# D31 Item 2b E: duplicate-shuffle core review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Follow up the existing review: inspect the added training hash scope, retained DES failure, and corrected tests; resolve F1/F2 by source review, with execution results pending from the lead. |
| 2026-10-30 | Record one ordinary Codex Standards/Spec review of the E correction against aabc536b, with one core cache finding and one finding in the evolving test snapshot. |

## Current follow-up disposition

**F1 and F2 are resolved by source review; no outstanding Standards or Spec findings in the inspected correction.** The supplied log confirms the original F1 failure. The added hash condition and updated tests address the findings. This disposition does not claim a passing test suite or successful post-fix DES run; the lead owns that execution evidence.

The original findings and review snapshot below are preserved as history. The appended follow-up records the explicitly added core scope and supersedes the original “Changes required” status.

## Result and source boundary

**Changes required: one core finding (P1), plus one test-snapshot finding (P2).** The selected-model omission and paired duration/count handling follow the agreed E behavior. Persistent caches created before this correction can prevent the corrected predictor from starting.

Reviewer: Codex, one ordinary review under D31.7. Standards and Spec were checked in this review without additional reviewers. This is the requested implementation review; the existing design decisions, A3/D, L2, and other Item 2b changes were not reopened.

Worktree: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
Source baseline and HEAD at the closing read: `aabc536b5cb42dc4af240f608e1560982374fafb`. There are no commits in `aabc536b..HEAD`; the reviewed change is the working-tree diff, plus the explicitly requested untracked test:

```bash
git diff aabc536b -- frontier/execution_time_predictor/step5.py frontier/execution_time_predictor/moe_operator_times.py tests/unit/test_step5_measured_public_predictor.py
```

- `frontier/execution_time_predictor/step5.py`: native-scope classification and per-precision training identity.
- `frontier/execution_time_predictor/moe_operator_times.py`: omission before shuffle lookup/count recording.
- `tests/unit/test_step5_measured_public_predictor.py`: shared public-constructor fixture and role/graph/native inputs.
- Untracked `tests/unit/test_step5_native_expert_scope.py`: identity rejection and public prediction checks.

The core diff was unchanged at the closing read. Tests changed during review, as the lead had warned. The final test read includes `build_ep_lane_batch`, the `_lane` fixture, and the added `predict_all_to_all` stub. Test findings refer to that snapshot, not to subsequent lead edits.

Requirements inspected: `requirements.md` D31, especially D31.7 and D31.10; `plan.md` Item 2b and the October 30 release of E work while original G continues; the E section of `design_2026-10-29_item2b.md`; E1/E2 and count acceptance in `review_2026-10-29_item2b.md`; relevant compute/cache acceptance in tickets 16 and 22. Standards sources were the supplied working instructions and repository `AGENTS.md`, particularly architectural boundaries, reuse, classification, and fidelity.

## Standards

**No findings.** The change stays in the existing training and operator-cost owners. The two supported native backend/class pairs have one CPU-safe classification table; another supported pair needs a classification entry rather than caller changes. It reuses the selected-model identity reader and existing count lifecycle. No runtime flag, timing constant, correction factor, GPU import, or caller refactor was added. Both edited core modules remain below the repository's 2,000-line soft limit. No actionable smell beyond the Spec findings was identified.

## Spec

### F1 — P1: the added identity does not invalidate pre-correction model caches

Changed location: `frontier/execution_time_predictor/step5.py:679–689`.

The new fields are added only to `context["measurement_identity"]`; the returned training dataframe is unchanged. Before this correction, the same dataframe already contained the native columns. This is an actual input category: the retained `evidence/d31_item2b_design_20261029/profile_scope_inventory.json` records both columns in both merged04 MoE tables.

For the generic Step path, `_fit_single_model` includes measurement identity in its hash input **only when `operator_facts` is present** (`prediction_family_trainers.py:1744–1754`). The ordinary balanced path sets `step5_generic_compute`, without those facts. Its cache key therefore remains the same: `_get_model_hash` hashes configuration, model name, dataframe, precision, measurement type, and typed layer contract (`prediction_model_registry.py:128–166`), all unchanged by this correction.

Trigger: initialize the corrected public manager with the same configuration, native CSVs, and cache directory previously used at `aabc536b`. It loads the old grouped-GEMM estimator at that unchanged key. `_validate_cached_measurement_identity` then compares its old marker with the new marker containing both native fields (`prediction_family_trainers.py:1755–1761`; `prediction_model_registry.py:756–766`) and raises `Cached model 'moe_grouped_gemm' measurement identity mismatch`. Initialization stops before the omission can run. The paired count model has the same identity-transition problem. This is a source-derived failure, not an executed reproduction.

The E1 requirement says to retain the fields “before the model/cache identity is computed”; E acceptance also requires correct cold/warm cache selection. Carry the new native measurement identity into the existing cache-key construction for the affected duration/count models, retaining identity validation and unchanged keys for genuinely identity-free legacy inputs. The regression scenario needs a manager reload using a pre-correction cache, as well as a fresh-cache control. Repeating predictions on one newly constructed predictor, as the current test does, does not cover this transition.

### F2 — P2, evolving tests: the eager control expects inclusive behavior from legacy rows

Location: `tests/unit/test_step5_native_expert_scope.py:97–110`, also its final unconditional shuffle-absence assertions.

The test includes `graph_mode="none"`, but `_public_predictor(..., native_kernel=True)` adds native identity only to `kernel_moe` (`test_step5_measured_public_predictor.py:91–108`). The eager/event MoE table remains identity-free. The fixture also sets `skip_cpu_overhead_modeling=True`, which disables two-stream eager pricing (`measurement_input_paths.py:173–174`); the eager control thus does not acquire the inclusive kernel-only expert model through that mechanism.

Nevertheless, the test unconditionally requires no shuffle, a native identity, and a positive explicit gap of `0.001 * 56` ms. When the eager prediction reaches these checks, the correct behavior for its selected legacy model is to retain shuffle; event-timed execution adds no separate kernel gap (`kernel_gap.py:189–205`). These expectations conflict with the E requirement that the actual selected family govern omission and that the noninclusive case preserve its work.

Give the eager control expectations matching its selected model, and retain inclusive assertions for the captured cases. This finding concerns the current test assertions; it is not evidence that core should omit eager legacy shuffle. Tests are still being refined by the lead and were not run here.

## Source evidence for the remaining E requirements

| Requirement | Inspected implementation and assessment |
| --- | --- |
| Actual active layer, family, and precision select scope, including shuffle-first | `moe_operator_times.py:599–604` calls `_step5_ffn_model("moe_grouped_gemm")` proactively. That selector uses active measurement family, physical-layer precision, and typed contract (`sklearn_moe_execution_time_predictor.py:108–133`; `step5_cost.py:76–111`; `prediction_model_registry.py:370–429`). It does not consult the last grouped prediction. |
| No usable shuffle prediction required for inclusive experts; argument validation retained | The cluster-support and explicit `EPLaneWorkload` type checks precede omission. The missing-shuffle-cache check and all shuffle feature/prediction work follow it (`moe_operator_times.py:589–644`). |
| Omit both duration and count before query | The inclusive branch returns before either shuffle query path. Counts originate in prediction lookup through `_record_kernel_count`, and `ExecutionTime.add_kernel_gap` consumes those operator counts (`kernel_gap.py:134–180`; `entities/execution_time.py:535–574`). No compensating subtraction is introduced. |
| Validate identity per selected precision; reject unknown/mixed/partial declarations | Validation follows the existing operator selection and precision grouping (`step5.py:635–689`). Missing columns, null rows, mixed values, conflicting context, and unclassified pairs reject. Duration/count fits share the returned context (`prediction_family_trainers.py:1645–1675`). F1 concerns persistent key invalidation, not pairing within a new fit. |
| Preserve legacy and exact-position behavior | Identity-free groups return false. Unbound callers retain the original path. The two production wrappers bind the measured layer; their shuffle-first and grouped-first orders both use the same omission. The position path keeps its separate selected physical-operator flow. Relevant callers: `sklearn_moe_execution_time_predictor.py:228`, `:698`, `:866`, `:1161`, `:1321`; unbound helpers: `moe_operator_times.py:197`, `moe_routing_workload.py:790`. |
| Preserve D31.10 and native scope ownership | The producer still times `NativeRoutedExperts.apply` and records backend/class (`moe_vllm_kernel.py:918–969`; `fp8_block_experts.py:182–208`). The separate shuffler times alignment (`moe_impl.py:451–468`). The correction changes ownership of existing operator costs; it adds no whole-step lookup or residual fit. |

## Verification limits and completion

This was static source review only. No tests, imports of project code, simulator runs, GPU operations, job/process inspection or control, cache writes, staging, or commits were performed. No new accuracy, timing, default-fidelity, or DES component-sum result is claimed. The missing-shuffle assessment concerns the runtime omission; it does not establish constructor support for an input CSV with shuffle coverage removed.

The lead still owns the final test revision, persistent-cache regression, runtime legacy/inclusive controls, required regressions, and the short actual DES duration/count reconciliation before fresh full G/E comparisons. Later test edits and the eventual original G result are outside this report's evidence.

The scoped check-progress self-check found no route change needed: the requested source review is complete; implementation acceptance and execution evidence remain pending with the lead. D31 requirements were reread before closure. The sole authored file is this report; original G and unrelated dirty files were left untouched.

Findings by axis: Standards 0; Spec 2 (one P1 core cache issue and one P2 test-snapshot issue). Highest priority within Spec: F1.


## Existing review follow-up: F1/F2 disposition

This is the requested follow-up to the same D31.7 review. The added core scope is `frontier/execution_time_predictor/prediction_family_trainers.py:_fit_single_model`, inspected with `git diff aabc536b -- frontier/execution_time_predictor/prediction_family_trainers.py`. HEAD remains `aabc536b5cb42dc4af240f608e1560982374fafb`; the correction is in the working tree. The original `step5.py` and `moe_operator_times.py` diffs remain unchanged. The updated untracked native-scope test and its existing public-constructor fixture were also read.

### F1: resolved in source; original failure confirmed in retained log

The supplied `/data/ycfeng/tmp/d31_item2b_e_20261030/actual_des01.log:34–59` records `dummy_forward_components.py` entering `frontier.main`, reaching shared-manager training and `_validate_cached_measurement_identity`, then raising `ValueError: Cached model 'moe_grouped_gemm' measurement identity mismatch`. The lead identifies this as the short DES attempt using the old merged04 cache. The log confirms the originally predicted failure path; it contains no successful post-fix result.

At `prediction_family_trainers.py:1744–1758`, the existing identity-bearing hash argument now applies when `operator_facts` is truthy **or** `measurement_identity` declares `moe_native_experts_class`. The existing sorted serialization includes the model name and full measurement identity before `_get_model_hash` and cache lookup. Consequently, validated generic native-expert models receive keys distinct from the pre-correction keys. Duration and count fitting share that selected context (`:1653–1675`), so both keys change. Existing `operator_facts` serialization is unchanged; contexts without either condition still pass the original model name. Identity validation remains mandatory on cache hits (`:1760–1766`). No cache migration, validation bypass, new cache store, or manual deletion is introduced.

`test_native_scope_invalidates_old_cache_and_reloads_the_new_pair` (`tests/unit/test_step5_native_expert_scope.py:127–172`) now exercises the identified transition through the existing training/cache code. Its temporary selector strips only the two newly retained identity fields, leaving the source rows and cache location unchanged, matching the prior generic training behavior for these valid rows. After restoring the selector, it constructs new manager objects for both the corrected cold fit and warm reload. It checks FP8 and BF16, changed duration/count hashes relative to the old models, matching paired identities, stable duration hashes/lookups on reload, and unchanged bytes of the old cache artifacts. These are inspected assertions, not reported passing results. The fixture uses the existing `_ffn` training entry with `_manager` objects; post-fix full initialization and DES evidence remain with the lead.

### F2: resolved in the inspected test source

The assertions at `test_step5_native_expert_scope.py:99–124` now distinguish captured/native and eager/legacy cases. Captured cases require omitted shuffle and its count; the eager case requires both to remain. Native identity presence is conditional on the selected fixture family, and the eager expected explicit kernel gap is zero. The checks cover both public caller orders. The inclusive branch retains invalid-argument and missing-shuffle-prediction checks. These changes correct F2 without changing core omission behavior to satisfy an incorrect eager expectation.

### Follow-up Standards, Spec, and limits

**Standards: No new findings. Spec: F1/F2 resolved by source inspection; no new findings.** The five-line hash extension stays in the existing fitting/cache owner, uses the already validated measurement identity, and leaves the legacy false branch unchanged. The additional core module is 1,900 lines, within the documented soft limit. D31.10 operator-derived pricing is unaffected.

The lead reports that the test suite is running. No test or post-fix simulation was executed or claimed here, and no job/process operations, cache changes, staging, or commits were performed. Only this report was updated. The original findings/history, original G, and unrelated files were preserved. The scoped check-progress follow-up is complete: source dispositions are recorded; execution acceptance remains pending with the lead. D31 requirements were reread before closure.

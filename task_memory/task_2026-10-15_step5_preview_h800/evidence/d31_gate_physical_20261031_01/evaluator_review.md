# Independent review: physical-gate evaluator and cache reuse

Disposition: **no actionable findings in the three reviewed file diffs**. The evaluator implements the accepted original-identity/candidate-schema separation. The explicit seed-cache path supports reuse through the existing manager without replacing original source caches. Actual candidate cache hits and numerical results remain execution evidence, not conclusions of this read-only review.

Reviewer: Codex, independent evaluator review. Date: 2026-10-31. Worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031`. Fixed base and observed HEAD: `fa2164a737d31243fef81c410cc2e203269a4f39`. Scope: uncommitted parent changes only, using `git diff fa2164a7 --` with the three paths below. The five core diffs are reserved for the later ordinary review; existing manager and shared-feature definitions were read only to trace these callers.

The parent updated the files during the initial reads. This disposition applies to the following final, stable snapshots, including the corrected generation fixture and the duration/count seed-reuse receipt:

| File relative to the candidate worktree | Bytes | SHA256 |
| --- | ---: | --- |
| `tests/integration/step5_pd/moe_qualified_models.py` | 24611 | `45a8e1913ec78890acbb39ec3575569d3041280b1742d5738f9c2e42ba08efb0` |
| `tests/integration/step5_pd/moe_curve_coverage.py` | 15898 | `5936e9bc2732f80e0c32e3b2caf1d5239119b890aa773d1a36efb5d83e4bc627` |
| `tests/unit/test_step5_moe_qualified_models.py` | 14761 | `e625291866ab5e9fd1f62037231272ec37afb6c8576b9a9c7d7972949b001726` |

## Standards

**0 findings.** The originating requirements, current D31 plan/progress, accepted `design_2026-10-31_item2b_gating_physical_rows.md`, workspace instructions and repository module/naming guidance were the review criteria. Both review axes were performed in this session; no additional reviewer-agent tool was available.

The change uses the shared operator feature mapping and existing manager instead of introducing a second selection or cache contract. `candidate_identity` centralizes the single permitted identity addition, and `validate_candidate_model` is shared by post-fit and heldout checks. The direct pre-fit comparison uses the same expected identity. Converting the query-feature assertion into a retained `PairingError` matches the evaluator's row-preservation contract. The optional `--seed-cache` is explicitly requested and remains confined to this task runner. No generic hash/registry change or expanded public schema appears in these diffs. No actionable smell was identified under the skill's heuristic baseline.

## Spec

**0 findings.** The requested boundaries are implemented as follows; line references use the snapshots above.

- **Complete old identity, one new field:** runner `217-225` copies the complete original measurement identity, adds only the gate's shared `feature_columns`, and rejects a conflicting original binding. Full-dictionary equality rejects missing/changed unknown fields and unexpected candidate additions. Non-gate identity is unchanged. Original manifest comparison `175-178` and original-model comparison `194-213` remain strict.
- **Three candidate boundaries and paired schemas:** pre-fit `362-365`, post-fit `371-373`, and heldout `249` all use the same expected identity. `228-238` independently validates both source duration/count feature-name tuples against `MOE_SOURCE_LOCAL_FEATURES` and both measurement identities against the complete expected identity. A missing count model fails this check. Selected-layer and gating-context checks remain in place.
- **Every original row and generation:** `load_case:149-184` retains the selected partition-to-origin mapping, hashes the original references, uses that origin's observations, and excludes old width64 observations when another origin owns that partition. `heldout_binding:87`, `original_model:202`, and grouped counts at `265` use the selected origin. The evaluator still traverses every selected original row at `287-306`, retains actual/CV/admission fields and unknown observation fields, and records missing, unpaired or rejected outcomes. Training retains its unchanged 20-sample/CV<=5% check and train/heldout isolation.
- **Physical query and exact support:** heldout `258-260` and coverage `148-158` use the shared feature constructor. Coverage retains physical/live source geometry, full native selection, gathered width and the existing support validator. This does not turn local-empty geometry into global-dummy evidence.
- **Seeded non-gate reuse:** runner `321-337` copies original generations first, then skips every existing destination basename before copying a seed. Source paths are never written; copies use independent inodes and record source SHA256. Manager calls remain unchanged. `375-381` distinguishes equality with the original model hash from availability of both duration/count cache files in the initial seed set.

## Cache path and verification limits

The existing manager computes duration and count keys independently. `prediction_family_trainers.py:1774-1790` includes the complete measurement identity in the hashed name; `1791-1821` loads an exact cache file and validates measurement and selected-layer identities before returning. `prediction_model_registry.py:128-166` also binds frame content, relevant configuration, precision, family and selected-layer identity. Training-job thread count is deliberately excluded by `_get_hash_relevant_config`; changing this process setting alone does not invalidate a qualified non-gate model. The candidate runner continues using the selected original configuration and the same qualified input.

`--seed-cache` must point at the appropriate completed qualified baseline's actual cache directory. Its CLI check establishes that the directory exists; it does not certify completion or that every desired pair is present. If either exact file is absent, the unchanged manager can fit that missing model. The new `reused_exact_cache` records presence of both final hash filenames in the initial copied set; it is not a separate cache-hit event counter. For the parent's requirement to avoid retraining completed non-gates, inspect the existing manager load logs and per-partition receipt during the authorized candidate execution. No new cache policy, fallback or additional measurement is needed. This review did not inspect large baseline caches or claim a measured hit count.

The unit diff preserves separate old-model fixtures and candidate models. It covers full-identity rejection, conflicting original schema, duration/count schema and count identity faults, unchanged actual/CV outcomes, missing training partitions, and selected-generation observation retention. These checks use synthetic models and a mocked prediction function. They do not establish actual manager cache hits or candidate timing accuracy, and the new seed-copy loop is not exercised by this test file. The existing production verification plan remains responsible for those checks.

Verification performed here: source/diff tracing, snapshot SHA256, and Python AST parsing of all three files, **3/3 successful**. Commands used `ulimit -Sv 31457280`, `timeout 60s`, and `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B`; no production imports, fit, support, native work, raw scan, deletion or source edit was performed. The parent's existing `/data/ycfeng/tmp/d31_gate_physical_20261031_01/evaluator_tests01.log` reports **19 passed in 1.66s**. That is an observed parent result; this reviewer did not rerun pytest, and the log itself does not record its exact command or source hashes.

The frozen heldout 10% numerical check, zero kernel-count mismatches, preservation of all original CV failures, and later core/cache/runtime verification remain unchanged. This review grants no routing, G/E or E2E admission and does not alter either ongoing original fit.

Standards: 0 findings; Spec: 0 findings. No unresolved implementation defect was identified within the requested three-file scope.

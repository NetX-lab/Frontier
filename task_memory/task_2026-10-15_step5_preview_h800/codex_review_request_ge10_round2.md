# Review request, round 2: lead's response to review 5e55d340 and the proposed agreed step

Report language: English. Review only; do not edit source, data, or task files. The directory `/data/ycfeng/tmp/codex_review_ge10/` was read-only for you in round 1; use your private `/tmp` or in-memory checks for scratch.

## Context

- Round-1 request: `task_memory/task_2026-10-15_step5_preview_h800/codex_review_request_ge10_recommendation.md`.
- Round-1 report: `task_memory/task_2026-10-15_step5_preview_h800/codex-review-5e55d340-ea84-46b7-b835-7cfcd3b1abfd/review.md` (verdict `changes_required`; results pass, analysis fail, recommendation fail as written).
- YC's instruction for this review (`requirements.md`, last paragraph): adopt the recommendation if it passes; otherwise the lead and the reviewer discuss until they agree, and the agreed step is then executed through `codex-implement`. The authority limits stay: new modeling, measurement re-collection and GPU runs need YC's approval.

## Lead's response to the round-1 findings

1. **Results: pass.** Accepted. The 60 affected-test setup errors were caused by the read-only scratch directory. The lead reran the same four files with `--basetemp=/data/ycfeng/tmp/d31_13_review2/pytest`: 186 passed (`/data/ycfeng/tmp/d31_13_review2/unit_affected.log`).
2. **F001: accepted.** The lead checked the arithmetic against `test_report_2026-11-03_nonmoe_device_time.md` section 2:
   - Section C's residual sum includes the layer-0 pause and TP exit skew. These are also inside the non-MoE classes, so they were counted twice.
   - The non-MoE net gap after option 4 is +2.843 / +2.737 ms (1.595 + 1.248, 1.489 + 1.248).
   - Expert phase plus combine becomes +2.664 / +3.552 ms. It was omitted.
   - The lead will rewrite section 6 "Reading" of `test_report_2026-11-03_option4_collective_prices.md`. The rewrite uses the budget that the agreed step produces, not the old additive sum. It will keep the failed 0.1 gates visible and state that the two-window device-body budget does not equal the workload-wide TPOT gap.
   - The `plan.md:1421` parenthetical is also inaccurate. `git diff --stat 604385e0 e7544abe -- frontier` shows the CC backends, the base CC backend, and predictor files (option 4), plus `frontier/profiling/collectives/` (P1 tooling and payload rows). The lead will correct it.
3. **F002: accepted.** Recommendation (1) is withdrawn.
4. **F003: accepted.** The lead will change `skills/frontier-calibration/references/contract.md` (Uniform collective cost paragraph) and `references/pitfalls.md` (collective pricing bullet) in `/data/ycfeng/Frontier` to state these rules:
   - Pool only groups that carry the same per-rank payload.
   - Keep each internally uniform TP group's measurement as a sample at its own payload.
   - Never mix payloads in one pool.
   - Keep uneven EP rows out of the ordinary EP curve.

   This is a documentation correction. No helper test exists for the skill text.

## Proposed agreed step: refinements to your section 5

The lead agrees with your replacement: a CPU-only post-option-4 accounting and operator-ownership audit with no timing-model change. The lead proposes these refinements.

**R1. Observed Frontier footprint, not only a fixed-footprint counterfactual.**

- Rerun the follow-up-2 decode curve on the frozen ge10 source `/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload` (`e7544abe`, clean, read-only). Reuse `evidence/d31_13_nonmoe_device_time/run_curve_ge08.sh` with only the source path and commit changed. The ge08 curve took 3997 s on CPU, and its outputs went to `/data/ycfeng/tmp`.
- Then rerun `frontier_step_attribution.py` and `nonmoe_reconciliation.py` on the new curve at 9 and 13 requests.
- This gives an observed post-option-4 component ledger. Your repricing (TP −1.248, dispatch −0.665, combine −1.398 ms; total −3.312 ms) becomes a check: the observed ledger change from ge08 to ge10 must match it term by term, or the difference must be explained.
- The lead classifies this as a CPU diagnostic run of the existing simulator on frozen source. It is not new modeling, not measurement re-collection and not a GPU run.

**R2. Add the transport-price candidates to the ownership audit.** Your category (c) lists the largest candidates:

| Collective | Native mean transport minus current price, ms |
| --- | --- |
| Dispatch | +0.96 / +1.13 |
| Combine | +0.73 / +0.66 |
| TP all-reduce | −0.20 (Frontier is above native) |

Your step 3 covers only FP8 preparation, `prepare_varlen` work and kernel gaps. The lead proposes to also audit, for each collective, whether native serving and the benchmark use the same:

- payload bytes per rank, dtype, group size and graph mode;
- routing distribution: the native traces use `position_cyclic`, so check what token distribution the collective benchmark used for dispatch and combine;
- estimator: native typical transport after the last entry, compared with the benchmark's last-entry median.

Each collective is then classified as payload/configuration-determined, benchmark-specific, residual, or unresolved.

**R3. Drop the re-verification items that are already settled.** Your round-1 checks already reproduced the 14-metric comparisons, the one-token eager coverage and the payload-only curve delta, and they all passed. The agreed step cites that evidence instead of repeating it. Keep the step proportional.

**R4. Add a decision table for YC.** For each candidate, the table lists:

- the per-step size at t036 / t048;
- its category;
- its evidence;
- whether pricing it would need YC's approval (new modeling, a profile-value change, or re-collection).

It also gives, labeled as inference, the E and G TPOT mean relative error if every confirmed payload/configuration candidate were priced. The purpose is to show whether E can return within 0.1 and how far G stays outside it, without approving any price.

**R5. Writes and outputs.**

- Any new or changed diagnostic scripts go under `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_post_option4_budget/`, reusing the follow-up-2 and follow-up-3 scripts.
- One test report: `test_report_2026-11-03_post_option4_budget.md` in the task directory.
- Scratch and run outputs go under `/data/ycfeng/tmp/d31_13_post_option4_budget/`.
- No change under `frontier/`, `data/`, or profile CSVs. No routing switch. No rank-specific term.

**Acceptance (your list, adjusted):**

- Each complete device-body partition closes within 0.01 ms, with rounding and unmatched terms explicit.
- Each collective price change is applied once. Expert phase plus combine is included. Expert peer wait is not added on top of the routed maximum.
- The observed ge10 ledger change matches the fixed-footprint repricing per term within 0.01 ms, or each difference is explained.
- Each inspected operator has a native caller (file:line in the retained image source), a profile inclusion or exclusion, and a Frontier owner. An absent mapping stays unresolved when another scope may already price it.
- Traced or event-time differences and residual uncertainty stay visible. The two-window budget is not forced to equal workload-wide TPOT.
- No source timing change, no profile-value edit, no new measurement and no GPU run.

## Questions

1. Do you agree with R1–R5 and the adjusted acceptance criteria as the agreed step? If not, state which item and the change you require.
2. Is the R1 curve run on frozen source correctly classified as within current authority?
3. Does the R4 projection risk being read as an approved price change? If so, how should it be worded or bounded?
4. Do the proposed F001 and F003 corrections, as described, fully resolve those findings?

Return `agree` or `disagree` for each question, with file:line evidence for any disagreement.

# Round-2 review: lead response and proposed post-option-4 audit

## 1. Review context

**Request:** Review the lead’s response to round-1 report `5e55d340` and answer the four questions about R1–R5, authority, projection wording, and the proposed F001/F003 corrections. Review only; no source, data, configuration, or task-file edits were authorized.

**Working root:** `/data/ycfeng/Frontier/.worktrees/step5-preview`.

**Reviewer model/effort:** The execution context identifies `gpt-6.1-sol-sys-paygo`, reasoning effort `ultra`.

Throughout this report, `T/` means `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/`. Other paths are absolute or relative to the working root. References to calibration-skill files resolve under `/data/ycfeng/Frontier/`.

### Resolved scope and exclusions

This is a **design and response review**, not a blanket review of the working-tree diff. The primary artifact is `T/codex_review_request_ge10_round2.md:1–90`, checked against the round-1 report, task decisions, existing diagnostic scripts, recorded commands, backend contracts, and retained accounting outputs.

| Artifact or revision | Resolved scope |
| --- | --- |
| Current result-record HEAD | `afbe6d139f8fc4dad804e5ec3cbd2c26665086eb` |
| ge08 baseline | `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, frozen checkout `step5-d31-11a-verify`; clean |
| ge10 simulator source | `e7544abe1d099574620a6ad5ed74f76bb524f435`, frozen checkout `step5-d31-13-payload`; clean |
| Main repository skill HEAD | `d05c45b454759e42c478fce1b94eb0d8ec3c02a7`; the two requested skill corrections are present as unstaged working-file changes |
| Current task documents | Working-file `requirements.md`, relevant D31.13 plan/progress sections, both review requests, round-1 report, and the non-MoE, dispatch, option-4, and principle reports |
| Retained execution artifacts | ge08 curve command and outputs, committed reconciliation outputs, ge10 gate JSONs, and `/data/ycfeng/tmp/d31_13_review2/unit_affected.log` |

There are no staged changes. Pre-existing position-routing task changes, `.cortexkit/`, `.pi/`, and untracked `tests/integration/step5_pd/attention_census.py` are excluded. The current task’s requirements amendment is relevant authority, not a source change under review. During this review, the promised plan correction appeared in the working file at `T/plan.md:1422`; it was inspected and not changed by the reviewer.

The serving-source/data/harness comparison from `e7544abe` to `afbe6d13` is empty for `frontier/`, `data/`, and `tests/integration/step5_pd/`. The earlier `604385e0`–`e7544abe` diff includes the approved CC-backend and predictor changes as well as profiling tooling; it is not confined to `frontier/profiling/collectives/`.

### Requirements and rules

Read the applicable root `AGENTS.md`; no additional applicable `CLAUDE.md` or nested instruction file was found in the inspected path hierarchy. Relevant ticket contracts were checked, especially ticket 12’s payload/scope accounting and ticket 21’s distinction between diagnostic replay and independent prediction. Historical retired campaign tickets do not reopen execution authority.

The controlling current decisions are:

- `T/requirements.md:1584–1588`: equal-payload collectives have uniform costs; unexplained timing imbalance remains residual evidence; the model must generalize.
- `T/requirements.md:1596–1601`: option 4 is approved; other new modeling still requires approval.
- `T/requirements.md:1603–1607`: the lead and reviewer may agree on the replacement step, which is then executed through `codex-implement`; new modeling, measurement re-collection, and GPU runs still require YC’s approval.
- `T/requirements.md:1546,1574`: the balanced routing decision remains in force; the native routing-kernel difference remains a benchmark-specific difference without a code change.
- `T/codex_review_request_ge10_round2.md:76–81`: complete accounting, single application of each price delta, explicit ownership and uncertainty, and no timing/profile/measurement change.

Only private scratch under `/tmp/frontier-ge10-round2-review.qcGNd0/` was written. No simulator run, GPU operation, software installation, publication, messaging, or remote write was performed.

## 2. Assessment

**Verdict: changes_required.** One concrete amendment is needed in R1’s command construction. The proposed diagnostic objective, ownership audit, authority classification, and correction strategy are otherwise sound. This review does not identify a new simulator timing defect.

### Answers to the four questions

| Question | Answer | Assessment |
| --- | --- | --- |
| **Q1: Agree with R1–R5 and adjusted acceptance?** | **disagree as written** | Amend R1 to bind the generated command to the frozen ge10 collective summary. Changing only the runner’s checkout and commit leaves the retained ge08 command’s absolute summary path unchanged. See F004 and `T/codex_review_request_ge10_round2.md:35`, `/data/ycfeng/tmp/d31_13_nonmoe/curve_ge08/command.json:54–55`. R2–R5 and the adjusted accounting acceptance are acceptable as a diagnostic design, with the R4 interpretation below. |
| **Q2: Is R1 within current authority?** | **agree** | A CPU execution of the existing frozen simulator, consuming existing profiles and producing diagnostic ledgers, is neither new modeling nor measurement re-collection. Once the command-binding amendment is agreed, `T/requirements.md:1606–1607` provides the adoption route without another YC approval for this diagnostic. |
| **Q3: Does R4 risk being read as an approved price change?** | **agree — the risk exists** | Keep it explicitly hypothetical and separate from measured gate results. Category assignment does not approve a price, and a mean-only sensitivity estimate cannot establish restored 14-metric acceptance. Suggested wording and bounds follow below. |
| **Q4: Do the described F001/F003 corrections resolve those findings?** | **agree, as correction specifications** | F001’s proposed rewrite addresses the duplicate intervals, stale TP contribution, omitted expert-plus-combine block, and body-versus-TPOT distinction. The plan correction is now present. F003’s corrected wording is already present in both working files and matches the payload-specific implementation. F001’s report rewrite is still pending, so the delivered artifact is not yet closed. |

### Material requirement disposition

| Requirement | Status and evidence |
| --- | --- |
| Replace the withdrawn repeated investigation with a bounded post-option-4 audit | **Satisfied in the proposal**, subject to F004’s command amendment; `round2.md:20,31–81` |
| Observe the ge10 component footprint using ge10 prices | **Violated by the literal reuse prescription**; the carried-over command selects the old schema. Actual ge10 ledger remains **unverified** |
| Audit collective geometry, dtype, group, graph mode, routing, and estimator | **Satisfied as planned scope**; audit conclusions remain **unverified** |
| Reuse settled round-1 comparisons and coverage checks | **Satisfied**; no need to repeat those full checks merely to approve this diagnostic |
| Preserve complete partitions, combined expert ownership, tails, and uncertainty | **Satisfied as acceptance criteria**; the fixed-footprint arithmetic was reproduced, while observed ge10 closure remains **unverified** |
| Make no new timing term, profile-value edit, routing switch, rank-specific adjustment, measurement, or GPU run | **Satisfied by the proposed scope and this review** |
| Correct F001 | **Correction specification accepted; report rewrite pending**. The old narrative remains at `T/test_report_2026-11-03_option4_collective_prices.md:239` |
| Correct F003 | **Satisfied in the inspected working text**, at `skills/frontier-calibration/references/contract.md:91–98` and `references/pitfalls.md:67–76`; still uncommitted |
| Restore the actual 0.1 calibration gate | **Not achieved or claimed by this diagnostic**. Retained ge10 results remain E 12/14 and G 2/14 |

### Accounting check supporting Q4

Using the current frozen ge10 backend and the retained ge08 padded-16-token footprint reproduced these collective decreases:

| Collective footprint | Decrease, ms |
| --- | ---: |
| 272 TP all-reduces | 1.248154 |
| 85 FP8 plus 3 BF16 dispatches | 0.665318 |
| 88 combines | 1.398144 |
| **Total** | **3.311616** |

The resulting complete fixed-footprint partition is:

| Native minus repriced Frontier, ms | t036 / 9 requests | t048 / 13 requests |
| --- | ---: | ---: |
| Non-MoE classes | 2.842891 | 2.737585 |
| Dispatch block | 5.362151 | 6.369530 |
| Expert phase plus combine | 2.664083 | 3.551979 |
| Native tail minus unmatched Frontier terms | 0.101435 | 0.098955 |
| **Device-body gap** | **10.970560** | **12.758048** |

Closure errors were zero and approximately `8.9e-15` ms. This supports the lead’s accounting correction; the rounded `2.737` statement is within the proposed tolerance. These remain **fixed-footprint counterfactuals**, not observed ge10 ledgers or workload-wide TPOT decompositions.

### Required interpretation of R4

Use wording such as:

> **Hypothetical sensitivity analysis for YC’s decision. No candidate price is approved, implemented, or admitted by this table. The projected TPOT mean assumes the stated candidate costs, workload weighting, and unchanged scheduling. It is not a simulated result or a calibration PASS. Unsupported case transfer or workload weighting remains unverified.**

Apply these bounds:

- Show the measured ge10 baseline separately from the hypothetical result. Retain signed changes, including any decrease from correcting TP overpricing.
- Include only candidates whose ownership and timing basis the audit establishes. A native-versus-benchmark transport difference alone is not confirmation of a general price error. R2 must distinguish payload/configuration work from estimator differences and residual variation.
- State the workload weighting and scheduling assumptions. Do not simply add the two DP4 window gaps to both E and G means. E has DP2 geometry; any transfer from DP4 needs supporting evidence or an explicit sensitivity assumption.
- Mark every prospective new timing/model term or profile-value change as requiring YC approval. A hypothetical calculation is permitted; adopting its prices is a separate action.
- Avoid saying that E’s **mean** can “return” within 0.1: it already passes at relative error `−0.095077`. E’s failures are TPOT p50 and E2E p50 (`option4_collective_prices.md:205–210`). G’s TPOT mean is `−0.163792` (`:226`). A mean-only projection cannot show that E returns to 14/14 acceptance.
- If the necessary ownership, DP2 applicability, or workload weighting is unavailable, report the numerical projection as **unverified** or give an explicitly assumed sensitivity range. Do not manufacture a causal estimate to complete the table.

These bounds implement R4’s stated diagnostic purpose and the acceptance rule at `round2.md:80`; they do not authorize new modeling or additional collection.

## 3. Findings

### F004 — P2 medium — R1’s source-only runner change retains the incompatible ge08 collective table

**Confidence:** High. F004 continues the round-1 ID sequence; F001–F003 retain their original meanings.

**Locations:**

- Proposal: `T/codex_review_request_ge10_round2.md:35–37`.
- Runner: `T/evidence/d31_13_nonmoe_device_time/run_curve_ge08.sh:5–9,19–20`.
- Command builder: `T/evidence/d31_13_nonmoe_device_time/build_curve_ge08.py:22–39`.
- Retained command: `/data/ycfeng/tmp/d31_13_nonmoe/curve_ge08/command.json:54–55`.
- Consumer contract: `frontier/cc_backend/backends/measured_cc_backend.py:155–163` at frozen ge10 source `e7544abe`.

**Violated requirement:** R1 must produce an observed post-option-4 ledger using the frozen ge10 implementation and inputs, so that its collective terms can be compared with the 3.311616 ms repricing check.

**Reachable trigger:** Reuse the follow-up-2 curve command with new output/cache locations, and change only `source_repo` and `source_commit` in the runner as R1 specifies.

**Expected:** The command selects the existing option-4 summary in the frozen ge10 checkout and successfully initializes the measured backend.

**Actual:** The runner executes the external `command.json` unchanged. The builder replaces trace/output/cache/run-ID flags, but preserves the collective-summary flag. The retained command explicitly selects:

```text
--measured_cc_backend_config_summary_csv_path
/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv
```

Changing cwd to the ge10 checkout does not redirect that absolute path. The old table lacks `last_entry_median_us`, which the ge10 backend requires.

**Reproduction:** Calling the frozen ge10 backend’s `_load_curves()` with the summary path extracted from the retained command produces:

```text
ValueError: /data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv: missing columns ['last_entry_median_us']
```

The same loader succeeds with the frozen ge10 summary, producing 11 curves. Its SHA256 is `89eaf12eb443ac26ccf4f822e1d9886d2bd869bd677163864d071f0a76f7bf62`.

**Practical impact:** The prescribed adaptation stops during initialization and cannot produce R1’s observed ledger. This is a command-binding defect in the proposed diagnostic, not evidence that the full new curve was run or that ge10 serving behavior is defective.

**Focused correction:** Amend R1 to explicitly rebuild or adapt the command as well as the runner. Bind `--measured_cc_backend_config_summary_csv_path` to:

```text
/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload/data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv
```

Keep the intended existing compute/profile inputs and curve workload fixed. Put trace, command, metrics, temporary output, and a private copy of the existing predictor cache under the new R5 output root; preserve the historical ge08 artifacts. Record source commit and consumed input hashes. This is configuration preparation for the agreed diagnostic, not a profile-value change.

**Verification after correction:** Before launching the long curve, inspect the final command and load the selected summary with the frozen ge10 backend. Assert the ge10 summary path/hash and new writable output/cache paths. Then execute the curve through the agreed implementation workflow and verify the recorded command, exit result, observed component deltas, and accounting closure.

## 4. Verification

All executed checks were local and CPU-only. The frozen source and task files were preserved.

| Check | Exact command or artifact | Expected versus observed | Status |
| --- | --- | --- | --- |
| Current scope | `git status --porcelain=v1 --untracked-files=normal`; `git rev-parse HEAD`; `git diff --cached --name-only` | Current result-record HEAD; no staged changes; unrelated existing changes excluded | **PASS** |
| Frozen revisions | `git -C /data/ycfeng/Frontier/.worktrees/step5-d31-13-payload rev-parse HEAD` and `status --porcelain=v1`; corresponding commands for `step5-d31-11a-verify` | Exact ge10/ge08 commits and empty status | **PASS** |
| Serving-source scope | `git diff --stat 604385e0 e7544abe -- frontier`; `git diff --name-only e7544abe afbe6d13 -- frontier data tests/integration/step5_pd` | First diff includes CC/predictor/profiling paths; second has no output | **PASS** |
| R1 binding and fixed-footprint arithmetic | From frozen ge10 cwd: `PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /tmp/frontier-ge10-round2-review.qcGNd0/check_inputs_and_budget.py` | Expected old-table schema rejection reproduced; ge10 table loads; decreases and complete budgets match round-1 values within rounding | **PASS — confirms F004** |
| Focused payload contract tests | Exact command below | Payload-specific summarization, smaller TP samples, and uneven EP exclusions all pass | **PASS: 3 passed in 1.31 s** |
| Lead’s affected-suite rerun | `nl -ba /data/ycfeng/tmp/d31_13_review2/unit_affected.log` | Log reports `186 passed in 91.25s`; no setup errors in this log | **INSPECTED; not rerun here** |
| Skill corrections | `git -C /data/ycfeng/Frontier diff -- skills/frontier-calibration/references/contract.md skills/frontier-calibration/references/pitfalls.md` | Both working passages retain uniform TP groups at their own payload, prohibit cross-payload pooling, and exclude unequal-work groups from ordinary treatment | **PASS by inspection** |
| Current E/G mean and failure identities | Read `T/evidence/d31_13_option4/ge10/h200_{32,64}_compare_gate_0.1.json` | E mean passes, E p50 failures remain; G mean fails | **PASS by artifact inspection** |
| Fresh ge10 curve, new ownership audit, and R4 projection | Not invoked | These are the proposed implementation deliverables, not review results | **NOT_RUN** |
| Full unit suite, repeated 14-metric recomputation, native collection, GPU work | Not invoked | Settled evidence reused or outside this review scope | **NOT_RUN** |

Focused test command, from the working root:

```bash
PYTHONPATH=$PWD \
TMPDIR=/tmp/frontier-ge10-round2-review.qcGNd0 \
PYTHONDONTWRITEBYTECODE=1 \
/data/ycfeng/envs/frontier-py310/bin/python -B -m pytest -q \
  -p no:cacheprovider \
  --basetemp=/tmp/frontier-ge10-round2-review.qcGNd0/pytest \
  tests/unit/test_collective_benchmark_helpers.py::test_summary_prices_each_group_payload_from_its_own_groups \
  tests/unit/test_measured_cc_backend.py::test_uneven_tp_rows_are_samples_at_their_group_payload \
  tests/unit/test_measured_cc_backend.py::test_uneven_ep_and_cpu_holdouts_and_logits_do_not_fit_the_curves
```

The first ad hoc loader probe used an incorrect import of `MeasuredCCBackendConfig` from `frontier.config` and stopped with `ImportError`. The corrected probe used the backend’s existing `_load_curves()` seam and completed successfully. That reviewer-harness error is unrelated to F004. The ge10 loader emitted existing non-monotone-curve warnings; these did not prevent loading and were not treated as new defects.

Coverage limits: the skill prose has no helper test, so text correctness was inspected and compared with existing behavior tests. The full 186-test rerun is supported by the lead’s retained log, not a fresh reviewer execution. No observed ge10 component ledger or new workload-wide causal projection was produced.

## 5. Open questions and next actions

### Unverified questions

| Question | Evidence needed |
| --- | --- |
| Does the observed ge10 ledger differ from fixed-footprint repricing? | Successful R1 run with the corrected command; per-term ledger comparisons at the requested sizes; explanation of any scheduling or footprint differences |
| Are FP8 preparation, `prepare_varlen`, or kernel gaps already owned elsewhere? | Native caller references, exact profile boundaries/modes, and current Frontier owner; an absent local mapping alone is insufficient |
| Are transport differences general price candidates? | R2’s matching geometry/backend/mode/estimator audit plus evidence of the deterministic cause; unexplained same-payload variation remains residual |
| Can an R4 numerical sensitivity be supported for E as well as G? | DP2 applicability and explicit workload weighting; unsupported DP4-to-DP2 transfer stays unverified |
| Is F001 fully closed in the delivered report? | The new audited budget and rewritten section 6; the old narrative is still present |

These are planned audit questions, not additional confirmed defects.

### Corrections and execution order

1. **F004:** Amend R1’s command construction to select the frozen ge10 summary, isolate the new run outputs/cache, and record consumed identities. Document the lead/reviewer agreement on that amendment.
2. Execute the agreed CPU diagnostic through `codex-implement`: preflight the command, run the frozen simulator, compare observed versus fixed-footprint component changes, and perform R2’s ownership/configuration audit.
3. Complete **round-1 F001** using the resulting partition: replace section 6’s mixed additive narrative, retain expert-plus-combine and tails, and preserve the failed 0.1 gates. The plan’s diff statement is already corrected in the working file.
4. Preserve and deliver **round-1 F003**’s inspected two-file documentation correction. No new prose-specific helper test is necessary for this correction; the relevant existing implementation tests passed.
5. Publish the diagnostic decision table with R4’s hypothetical sensitivity bounds and explicit approval status. Seek YC approval separately before adopting any new price/model term, profile-value edit, re-collection, or GPU run.

The command-binding amendment is narrow. It does not require expanding the audit into new measurement or timing-model work, and it does not justify changing the established balanced-routing decision.

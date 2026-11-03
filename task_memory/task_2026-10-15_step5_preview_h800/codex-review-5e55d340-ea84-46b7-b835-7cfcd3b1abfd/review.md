# D31.13 option-4 results, analysis and next decision review

## 1. Review context

**Request:** Independently review the ge10 results against ge08, the payload-row fix, the remaining-gap attribution, the recommended next decision, the principle review and the calibration-skill change. Review only; no source, data or task corrections were authorized.

**Working root:** `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`.

**Reviewer:** Codex. The caller identifies the execution model as `gpt-6.1-sol-sys-paygo`, reasoning effort `ultra`; those identifiers are reported from the execution context.

All repository-relative references below resolve against the working root. `T` denotes `task_memory/task_2026-10-15_step5_preview_h800/`. Skill references resolve against `/data/ycfeng/Frontier/` at commit `d05c45b454759e42c478fce1b94eb0d8ec3c02a7`.

### Resolved scope

| Scope | Resolved revision or artifact |
| --- | --- |
| ge08 baseline | `604385e0447c5d8bbe177ca941439f8b5b8b9a93` |
| Initial option 4 | `f01277cf272c92690cf8341b3289c4358726b59f` |
| Payload fix and executed ge10 source | `e7544abe1d099574620a6ad5ed74f76bb524f435` |
| Reviewed result-record head | `afbe6d139f8fc4dad804e5ec3cbd2c26665086eb`, including `8e780e41` |
| Skill change | `d05c45b4` on the main repository's `main` branch |
| Result evidence | `/data/ycfeng/tmp/d31_ge08/`, `/data/ycfeng/tmp/d31_ge09/`, `/data/ycfeng/tmp/d31_ge10/`, and retained ge10 copies under `T/evidence/d31_13_option4/ge10/` |
| Pricing evidence | `/data/ycfeng/tmp/d31_13_option4/resummarize_payload/`, committed summaries and the earlier native/Frontier attribution outputs |

The frozen baseline and ge10 worktrees still resolve to their stated commits and have empty porcelain status. The net serving-source changes between baseline and ge10 are option 4. Additional changes in that revision range are profiling, admission and audit tools; they do not change the reviewed serving invocation. `tests/integration/step5_pd/frontier_workload.py` is unchanged. Between `e7544abe` and `afbe6d13`, no `frontier/`, profiling-data or serving-harness changes were found.

Unrelated pre-existing modifications under the position-routing task, `.cortexkit/`, `.pi/` and untracked `tests/integration/step5_pd/attention_census.py` were excluded. During review, `T/requirements.md` acquired the caller's review-and-follow-up decision at lines 1603–1607; it was read as current task context, not treated as a reviewer edit. No staged changes were present. Historical ticket packages were not reassessed as a whole; the current D31.13 decisions and acceptance clauses define this assignment.

### Requirements and rules in force

Read the applicable root `AGENTS.md`, the named task requirements, plan, progress sections, review request and reports. No additional applicable `CLAUDE.md` or nested instruction file was found in the inspected paths.

The material contracts are:

- `T/requirements.md:1584–1588`: equal-payload collectives have uniform costs; rank, rail and engine instability gaps remain residuals; modeling must generalize.
- `T/requirements.md:1594–1601`: option 4 is approved; other new modeling still needs approval.
- `T/requirements.md:1571–1576`: the non-MoE reconciliation was already delivered; the approximately 1.1 ms routing difference remains a benchmark difference without a code change.
- `T/requirements.md:1603–1607`: review the results and recommendation before adoption or implementation; modeling, re-collection and GPU runs require YC approval.
- Root `AGENTS.md`, Development Gates: preserve behavior outside approved fidelity changes and verify affected contracts.
- The requested accuracy gate remains **all 14 metrics within 0.1**, not 0.3.

No GPU, external service, software installation, publication or messaging operation was performed. No review file was created: the requested `/data/ycfeng/tmp/codex_review_ge10/` scratch location was read-only when writes were attempted. Subsequent checks ran in memory.

## 2. Assessment

**Overall verdict: changes_required.** The actionable defects concern the delivered interpretation, proposed follow-up and skill guidance. The inspected implementation and numerical results do not establish an additional serving-code defect.

| Requested assessment | Verdict | Reason |
| --- | --- | --- |
| Results and ge08 comparison | **pass** | Request-level recomputation reproduces every summary and gate value, including the report's formatted tables. |
| Payload-row fix | **pass**, with measurement limits | TP groups are uniform internally despite uneven DP workloads; payload-specific samples are appropriate. Uneven EP rows remain appropriate holdouts for the existing lookup contract. |
| Section-6 analysis | **fail** | Mixed block boundaries duplicate residual contributions and omit the expert-plus-combine block. The old net non-MoE gap is not its post-option-4 value. |
| Recommendation (1) | **fail as written** | It repeats a completed investigation using the superseded net gap and has no new bounded acceptance criteria. |
| Principle review and skill | **pass with corrections** | Most principle classifications and the finish-check explanation are supported; the skill's pooling instructions contradict the payload fix. |

| Material requirement | Status |
| --- | --- |
| Report all 14 native comparisons accurately | Satisfied |
| Complete ge10 without missing measured coverage | Satisfied in the retained runs |
| Isolate the approved option-4 comparison | Satisfied for net serving-source and recorded command scope |
| Meet the 14/14 accuracy gate at 0.1 | **Violated by the current result:** E 12/14; G 2/14 |
| Keep instability gaps out of new modeling | Satisfied by the inspected change; must remain enforced in follow-up |
| Provide a sound remaining-gap budget | Violated by section 6; a full workload-wide causal split remains unverified |
| Keep skill guidance consistent with the final implementation | Violated, F003 |

The consequential risk is approving an investigation or correction against an incorrectly assembled error budget. The gate failures should remain visible. They do not justify restoring skew-contaminated prices or adding rank variability.

### Verified results

| Case | ge08 TPOT mean, ms | ge10 TPOT mean, ms | Change, ms | Native minus ge10, ms | ge08 within 0.1 | ge10 within 0.1 | ge10 within 0.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E, `h200_32` | 50.964 | 48.235 | −2.729114 | 5.067847 | 14/14 | 12/14 | 14/14 |
| G, `h200_64` | 54.211 | 51.225 | −2.986333 | 10.033577 | 2/14 | 2/14 | 14/14 |

E's two failures are TPOT p50, relative error −0.1048, and E2E p50, −0.1027. G passes only the two throughput metrics. Both simulations completed with exit 0. These values agree with `T/test_report_2026-11-03_option4_collective_prices.md:188–237` and the raw summaries and comparisons.

The recorded commands are identical after substituting source-worktree and output-root paths. Shared profile paths, routing, trace, seed, Python executable and other options match. This supports a controlled comparison; it does not independently reconstruct historical contents of every shared input at launch time.

### Payload-row assessment

The fix follows the relevant group contract:

- `frontier/profiling/collectives/vllm_forward_collectives.py:295–303` forms each TP group inside one DP owner. The retained vLLM source forms TP groups by the innermost TP dimension: `T/step5_comm_20261020/image_source/vllm/distributed/parallel_state.py:2135–2157`.
- `vllm_collective_benchmark.py:214–282` separates groups by their own payload and restricts each summary's timings and ranks accordingly. Every inspected uneven TP record has equal `shard_rows` within each TP group.
- `measured_cc_backend.py:178–206` admits those TP samples at their own byte size while excluding uneven EP rows. An EP group spans the broader rank domain; its unequal internal geometry is not represented by the ordinary EP curve's largest-input-byte key. Admitting those rows without a suitable geometry contract would conflate different operations.
- The native eager rule is present in the retained source: `T/step5_comm_20261020/image_source/vllm/v1/worker/gpu/dp_utils.py:155–171`. Any eager participant makes the synchronized mode eager. The ge09 one-token eager lookup failure is consistent with that rule.

The one-token eager TP8 point is 4.889600 µs in both H200 summaries. DP4 has 285 summary rows representing 510 TP groups; DP2 has 75 rows/groups. Thus the report's “510 samples” refers to groups, not 510 independent summary-row prices.

No demonstrated concurrent-traffic bias was found. The retained host map places each H200 TP8 group on its own node. The timed issue function runs the selected TP operation (`vllm_collective_benchmark.py:443–471`), rather than a concurrent serving sequence containing DP dispatch and KV traffic. The larger DP owners execute their corresponding TP groups on other nodes. Existing overlapping curve points move by at most 0.3487% for DP4 and 0.1170% for DP2 after the fix.

This does not prove a disturbance-free measurement. There is no isolated one-token eager control; CPU scheduling and synchronization effects remain possible. Also, the adopted shortest-rank statistic is computed over a timed batch of calls (`vllm_collective_benchmark.py:571–597`). It is the approved estimator, not proof that every constituent call contains zero entry or exit effects.

## 3. Findings

### F001 — P1 high — Section 6 combines incompatible budgets and omits the changed expert-plus-combine block

**Confidence:** High.

**Location:** `T/test_report_2026-11-03_option4_collective_prices.md:239`; supporting definitions in `T/review_2026-11-03_uniform_collective_principle.md:60` and `T/test_report_2026-11-03_nonmoe_device_time.md:105–137`.

**Violated contract:** The requested analysis must account for the remaining gap without counting intervals twice and must distinguish recorded residuals from correctable prices.

**Reachable trigger:** A reader uses the section-6 sum to explain G's 10.0 ms TPOT deficit and select the next correction.

**Expected:** One consistent partition, rebased onto current prices, with each interval counted once and explicit limits when translating traced device-body results into workload-wide TPOT.

**Actual and evidence:**

1. Section C's 4.3–5.3 ms residual sum includes the layer-0 pause and TP exit skew. Its components total approximately 4.27 / 5.26 ms. The non-MoE gap added beside it already includes those same approximately 0.55 / 0.58 ms contributions (`nonmoe_device_time.md:119–122`). This is a concrete duplicate.
2. The 1.60 / 1.49 ms non-MoE figure is the **ge08 net gap**, including approximately −1.45 ms of TP overpricing. Applying current TP prices makes that net gap approximately **2.843 / 2.738 ms** at the original padded-16-token footprint.
3. The expert-plus-combine block is absent from the sum. Under the per-block partition it was already +1.266 / +2.154 ms; lowering combine prices by 1.398 ms makes it **+2.664 / +3.552 ms** at that footprint.
4. The actual ge10 mean-TPOT decrease is not identical to a fixed-footprint collective decrement. Calling its entire 2.7–3.0 ms decrease a separately established native residual does not establish causality.

**Important distinction:** Adding a complete old gap to the complete price decrease once is valid arithmetic. The defect is using an incomplete, mixed-scope old budget and treating the result as a causal residual decomposition; an old-gap-plus-delta calculation is not inherently TP double counting.

#### Corrected, non-overlapping device-body budget

I loaded the current DP4 backend and repriced the earlier ge08 attribution's original uniform padded-16-token collective footprint. Compute and other old terms were held fixed. This is a CPU counterfactual using existing evidence, **not an observed ge10 component ledger**.

| Priced term | ge08, ms | Current price, ms | Decrease, ms |
| --- | ---: | ---: | ---: |
| 272 TP all-reduces | 3.321446 | 2.073293 | 1.248154 |
| Dispatch: 85 FP8 + 3 BF16 calls | 15.119677 | 14.454358 | 0.665318 |
| 88 combines | 12.605824 | 11.207680 | 1.398144 |
| Total | | | **3.311616** |

Using the per-block partition from `nonmoe_device_time.md:105–128` gives:

| Native minus repriced Frontier, ms per device body | t036 / 9-request comparison | t048 / 13-request comparison |
| --- | ---: | ---: |
| Non-MoE classes | 2.842891 | 2.737585 |
| Dispatch block, including its preceding idle intervals | 5.362151 | 6.369530 |
| Expert phase plus combine block | 2.664083 | 3.551979 |
| Native tail minus unmatched Frontier terms | 0.101435 | 0.098955 |
| **Total device-body gap** | **10.970560** | **12.758048** |

The arithmetic closes within floating-point rounding. The earlier complete body gaps, 7.658944 / 9.446432 ms, plus 3.311616 ms produce the same totals.

These totals should **not** be forced to equal the formal G TPOT gap of 10.033577 ms. They use two traced load windows, means of native body attribution, old Frontier component medians and a fixed collective footprint. Formal TPOT spans the whole workload and includes scheduling and outside-body timing. ge10 disabled the stage-batch ledger, so the retained outputs do not provide a matching complete ge10 component partition.

#### Classification under YC's principle

The following describes portions of the budget above; these are not additional amounts to add to it.

| Category | Existing evidence and appropriate disposition |
| --- | --- |
| **(a) Recorded residuals** | Dispatch rare events, ordinary slowest-rail/peer waits and layer-0 arrival contribute approximately 3.72 / 4.69 ms before adding transport-price differences or dispatch pre-launch intervals. Non-MoE layer-0 pause plus TP exit skew contribute approximately 0.55 / 0.58 ms. Combine also has critical-rail excess, approximately 1.23 / 1.69 ms. Keep these out of modeling; traced frequency and end-alignment limits remain attached. |
| **(b) Native benchmark differences** | Approximately 0.72 ms of routing-kernel price difference comes from `position_cyclic` versus `standard_fused_topk`. The additional 11 kernels per layer imply approximately 0.42 ms under the existing 0.430 µs gap price, conditionally on that counting rule. The roughly 1.1 ms benchmark difference remains recorded under `requirements.md:1571–1576`. It is already inside the non-MoE budget. |
| **(c) Payload/configuration candidates** | Native mean transport minus current dispatch price is approximately +0.96 / +1.13 ms; mean combine transport minus current price is approximately +0.73 / +0.66 ms. Current TP pricing remains approximately 0.20 ms above the native last-entry sum. FP8 preparation, missing `prepare_varlen` work, small operator differences and kernel-count ownership are bounded candidates for inspection. These differences are not yet approved price corrections. |
| **Unresolved allocation** | The remaining expert-plus-combine difference must retain its combined ownership until routed work, local gaps and collective boundaries are reconciled. Attention's traced-kernel/event-time discrepancy and remaining gap-count differences cannot yet be classified entirely as correctable work. Existing artifacts do not support an exhaustive causal a/b/c split of formal ge10 TPOT. |

Do not add the native 2.49 / 3.23 ms expert-phase peer wait separately: Frontier's routed maximum already represents the payload-driven part of that wait (`dp4_dp_wait_decomposition.md:185–193`).

**Practical impact:** The current narrative can hide correctable ownership or price differences inside a residual total, while directing effort toward a stale net gap.

**Focused correction:** Replace section 6's additive explanation with the consistent rebased budget, distinguish device-body counterfactuals from formal TPOT, and retain unallocated terms explicitly. Correct the plan's inaccurate parenthetical that the diff “touches only `frontier/profiling/collectives/`” (`T/plan.md:1421`); the serving changes include the approved CC backend and predictor interfaces.

**Verification:** A diagnostic must close each complete block budget, update all affected collective terms exactly once and reproduce the recorded metrics without fitting an offset to the 10.033577 ms formal gap.

### F002 — P2 medium — Recommendation (1) repeats the completed investigation using its superseded net gap

**Confidence:** High.

**Location:** `T/codex_review_request_ge10_recommendation.md:33`; recorded recommendation in `T/requirements.md:1603`. Prior completion: `T/requirements.md:1571–1576`, `T/progress.md:4881–4895` and `T/test_report_2026-11-03_nonmoe_device_time.md:13–40`.

**Violated contract:** The requested next decision should advance an unresolved, bounded question under the current principle and authority limits.

**Reachable trigger:** YC adopts “investigate the non-MoE decode device-time gap, about 1.5 ms” and Codex implements another broad reconciliation of the same inputs.

**Expected:** A new question identifying what remains unverified after the completed class reconciliation and option-4 repricing.

**Actual:** Follow-up 2 already classified the old net gap, its approximately 3.0 ms positive contributions and 1.45 ms negative TP contribution. Option 4 changes that net arithmetic. Recommendation (1) neither rebases it nor identifies a new acceptance condition.

**Practical impact:** Duplicate work can reproduce the old explanation without deciding whether any remaining term is eligible for correction. It also risks treating benchmark or instability costs as a general model deficit.

**Focused correction:** Replace recommendation (1) with the CPU-only post-option-4 accounting and operator-ownership audit described in section 5. Keep accepting residuals as an explicit alternative, with the failed 0.1 gate recorded. D4 is a separate configuration cleanup requiring approval, not an accuracy remedy.

**Verification:** The adopted task must specify current revisions, immutable input identities, complete budget closure and an ownership decision for each candidate. A repeated explanation of the old 1.5 ms figure is not acceptance.

### F003 — P2 medium — The skill still directs users to discard smaller payload groups

**Confidence:** High.

**Location:** `/data/ycfeng/Frontier/skills/frontier-calibration/references/contract.md:91–95` and `references/pitfalls.md:67–72`, at `d05c45b4`.

**Violated contract:** The skill must reflect the approved final payload-row rule and uniform costs for a given payload.

**Reachable trigger:** A subsequent calibration follows “Pool only groups that carry the call's full per-rank payload” and “groups that carry fewer rows … leave them out.”

**Expected:** Keep each uniform TP group's measurement at its own payload; exclude smaller groups only from a different payload's pool. Retain appropriate exclusions for unequal internal EP geometry.

**Actual:** The skill preserves the pre-`e7544abe` largest-payload-only rule. In contrast, `vllm_collective_benchmark.py:214–282` summarizes every payload and `measured_cc_backend.py:179–206` admits uneven-scenario TP rows. Following the skill would discard the existing eager one-token point and recreate the ge09 coverage problem.

**Evidence:** ge09 requested `('all_reduce', 'tp', 8, False)` at 8192 bytes outside `(131072, 67117056)`; its logs retain that error. The payload fix supplies 4.889600 µs at 8192 bytes.

**Practical impact:** Future profiling or regeneration can undo an approved coverage fix while appearing to comply with the calibration contract.

**Focused correction:** Update both skill passages to require payload-specific pooling. State that different payloads must not be mixed, and that unequal EP rows remain excluded from the existing ordinary EP curve.

**Verification:** Documentation and helper tests should retain separate one-row and larger TP samples, prohibit cross-payload pooling and preserve the one-token eager lookup. No GPU re-collection is needed.

## 4. Verification

All checks were CPU-only and read-only apart from unsuccessful attempts to create requested scratch output. Inline Python checks ran on stdin; no review script was created.

| Check | Commands / environment | Expected versus observed | Status |
| --- | --- | --- | --- |
| Revision and scope | `git status --short`; `git rev-parse HEAD`; `git diff --name-only 604385e0 e7544abe -- frontier data tests/integration/step5_pd tests/unit`; `git diff --name-only e7544abe afbe6d13 -- frontier data tests/integration/step5_pd`; `git -C <frozen-worktree> rev-parse HEAD` and `status --porcelain --untracked-files=normal` | Correct commits; clean frozen trees; only option-4 net serving changes; no later serving delta | PASS |
| Request summaries and gates | `PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -` | Inline checks called `frontier_workload.summarize` on each generation's request CSV and trace, then `compare` against the named native JSON at 0.1 and 0.3. Every dictionary matched exactly; 128 requests each. Retained ge10 copies matched raw output bytes; formatted report rows matched. | PASS |
| Controlled command comparison | Same in-memory check; read both generations' `command.json` | Commands identical after replacing source-root and output-root paths | PASS |
| Raw-to-summary regeneration | `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python -B -` | Inline reduction called `summarize` for every raw record and serialized with the producer's CSV field-order rule. All four outputs matched scratch summaries and committed summaries byte-for-byte. DP4/DP2 row counts: H200 2097/1707; H800 1932/1632. Hashes match report section 5. | PASS |
| TP group and eager coverage | In-memory reads of all uneven TP records and current backend curves, Python 3.10 | Every TP group internally uniform. H200 eager 1/2/8/16-token lookups reproduce the reported values. | PASS |
| Payload-only curve delta | Current `_load_curves()` compared against `h200_dp{4,2}_option4_dump.json` | One added point; nine existing points changed; no removals. Only eager TP8 all-reduce affected. Maximum displacement 0.3487%/0.1170%. | PASS |
| Rebased body arithmetic | Current backend lookups plus `/data/ycfeng/tmp/d31_13_nonmoe/nonmoe_reconciliation.json` | TP/dispatch/combine decrease totals 3.311616 ms. Complete body budgets close within approximately `1e-14` ms. | PASS |
| ge09/ge10 logs | `rg -n 'MeasuredCCOutOfRangeError|Traceback' /data/ycfeng/tmp/d31_ge10/{h200_32,h200_64}/run.log /data/ycfeng/tmp/d31_ge09/{h200_32,h200_64}/run.log` | ge09 retains the expected eager-one-token error; no corresponding ge10 error or traceback | PASS |
| Affected unit tests | Exact command below | Expected 186 passes. Observed 126 passed and 60 setup errors, all unable to create the requested pytest scratch directory | BLOCKED / incomplete |
| Historical full units and fidelity | Inspected retained reports/logs and `T/evidence/d31_13_option4/fidelity/comparison.json` | Fidelity artifact reports 77/77 identical; historical affected runs report 186 and consumer runs 435 passes. These were inspected, not rerun successfully by this reviewer. | INSPECTED |
| Fresh simulation, GPU measurements and full unit suite | Not invoked | Outside this proportionate review or unnecessary for the confirmed document defects | NOT_RUN |

Affected test command actually executed:

```bash
PYTHONPATH=$PWD TMPDIR=/data/ycfeng/tmp/codex_review_ge10 \
PYTHONDONTWRITEBYTECODE=1 \
/data/ycfeng/envs/frontier-py310/bin/python -B -m pytest -q \
  -p no:cacheprovider \
  --basetemp=/data/ycfeng/tmp/codex_review_ge10/pytest \
  tests/unit/test_collective_benchmark_helpers.py \
  tests/unit/test_measured_cc_backend.py \
  tests/unit/test_step5_moe_curves_runtime.py \
  tests/unit/test_comm_operator_families.py
```

The fixture errors were `OSError: [Errno 30] Read-only file system: '/data/ycfeng/tmp/codex_review_ge10/pytest'`. They are environment failures, not evidence of 60 implementation failures. A subsequent attempt to create a review script in the same requested directory also failed as read-only; no alternate output location was used.

Coverage limits: no new native measurements; no H800 E2E run; no successful complete affected-suite rerun; no exhaustive legacy-backend or PD-AF audit. The shortest-rank estimator, trace effects and historical shared-input provenance retain the limits stated above.

## 5. Open questions and next actions

### Recommended next decision

**Adopt a CPU-only post-option-4 accounting and operator-ownership audit using existing data, with no timing-model change.** This replaces recommendation (1); it is not adoption of the recommendation as written. The lead and YC should agree on this revised scope under `requirements.md:1605–1607` before invoking implementation.

Codex can implement a bounded diagnostic that reuses the existing attribution readers and backend lookups, rather than another metric pipeline. It should:

1. Freeze the baseline/current revisions, hashes of consumed data, graph modes, payloads and operator identities.
2. Reprice every collective in the existing component footprint, retaining complete stage/wave blocks, tails and unmatched terms. Explicitly separate fixed-footprint price effects from changed whole-workload scheduling.
3. Audit ownership of FP8 dispatch preparation, attention `prepare_varlen` work and kernel gaps against the native source, profile scopes and current predictor. Preserve the existing routing-policy decision.
4. Produce a table assigning each candidate to confirmed payload/configuration work, benchmark difference, residual or unresolved evidence. Propose no price until its ownership and timing basis are established.

**Acceptance criteria:**

- Reproduce all recorded 14-metric comparisons without changing their definitions or gates.
- Reproduce current one-token eager coverage and the payload-only curve delta.
- Close each complete device-body accounting partition within 0.01 ms, retaining rounding and unmatched terms explicitly.
- Apply each price change once; include expert-plus-combine; do not add expert peer waiting on top of the routed maximum.
- Identify native caller, profile inclusion/exclusion and Frontier owner for each inspected operator. An absent mapping must remain unresolved if another scope may already price it.
- Keep traced/event-time differences and residual uncertainty visible. Do not force the two-window body budgets to equal workload-wide TPOT.
- Make no source timing change, profile-value edit, routing switch, rank-specific adjustment or new measurement.

### Unverified questions

| Question | Evidence needed | Authority |
| --- | --- | --- |
| Is FP8 preparation genuinely unpriced? | Trace the native prepare/finalize path, quantization/defer flags and exact operator-profile scope; rule out inclusion in routed or other costs. `_issue` allocates/casts inputs before the timed collective, but that alone does not prove global ownership. | Existing-data CPU audit can resolve ownership after adoption; adding a term needs YC approval. |
| Is attention missing payload-determined work? | Match `prepare_varlen` and other native calls to the profiler's full layer boundary and execution mode. Compare like timing bases. | CPU source/artifact audit first; modeling or re-collection needs approval. |
| Is the remaining attention gap a counting error? | `kernel_gap.py:195–198` deliberately suppresses attention kernel gaps for CUDA/DEVICE-event composites. Determine whether the composite already covers the relevant intervals. | Do not automatically add all traced gaps; any behavioral correction needs approval. |
| Do current transport-price differences justify correction? | Establish matching collective geometry, mode, estimator and measurement quality, excluding stall contamination. | Existing-data analysis first; table tuning/re-collection requires approval. |
| What explains the full formal G TPOT gap? | A matched post-option-4 component footprint and explicit outside-body/load weighting. Existing ge10 request-only outputs cannot settle this alone. | Diagnostic CPU work may be proposed; new native collection/GPU work needs approval. |

### Principle-review disposition

Sections A–C correctly support uniform pricing and recorded instability residuals, subject to F001's accounting correction and the estimator caveat. Section D appropriately flags the closed P1 adapter, topology-specific dummy-host cadence, inactive idle CPU buckets and finish-check configuration key. None should be silently revived as a gap-closing term.

Section E's protocol explanation is supported by the retained native source: `T/native_pd_20261020/image_source/vllm/v1/engine/core.py:2345–2368` runs dummy work while the global wave is active; lines 2405–2422 check global unfinished state at iteration 1 and the configured interval. This is engine protocol, not rank-instability modeling. Its exact measured cadence should not be generalized beyond its stated scope.

### Corrections in dependency order

1. **F001:** Correct the complete post-option-4 budget and its interpretation; preserve the failed 0.1 gates.
2. **F002:** Agree on the bounded CPU diagnostic above, then implement and verify that diagnostic under the task's adoption process.
3. **F003:** Synchronize both skill passages with payload-specific pooling.
4. Only after ownership evidence is available, seek YC's approval for any proposed price/model change. D4 remains a separate approval candidate with unchanged numerical behavior as its acceptance condition.

Accepting the current result and recording residuals is a valid explicit decision, but it does not establish 14/14 calibration acceptance. New modeling, routing-policy changes, measurement re-collection and GPU runs remain outside the current approval.

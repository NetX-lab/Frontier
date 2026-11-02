# D31.13 decode-shaped DP collective measurement design review

## 1. Review context

This is a read-only design review of P1: measure native-ordered decode DP dispatch/combine on DP4 and DP2, export admitted component prices through the existing measured-collective CSV interface, and verify their use in G/E. No source corrections, GPU submissions, software installations, remote writes, or task-record edits were authorized or performed by this review.

| Item | Resolved scope |
| --- | --- |
| Working root | `/data/ycfeng/Frontier/.worktrees/step5-preview` |
| Design | `task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md`, first version dated November 2, 2026 |
| Design identity | SHA-256 `9b1b06b3057cc8252de1489cf2389f559bf23a2093163143622a67aca9469b32` |
| Repository HEAD | `ac39938101f8906f7631176f93f33047ebb7ee03`, branch `feat/step5-preview` |
| Proposed G/E source | `604385e0447c5d8bbe177ca941439f8b5b8b9a93` |
| Revision interpretation | Named design and supporting sources/artifacts, not a base-to-head implementation diff. The inspected `frontier/` sources, native analyzer, and two H200 tables have no changes between the proposed G/E source and HEAD. |
| Git state | No staged changes. Pre-existing unstaged task-record changes and untracked `.cortexkit/`, `.pi/`, and `attention_census.py` were excluded. The design is present locally but untracked and ignored by `.gitignore:171`. Beginning and ending short status listings matched. |
| Native source | Published source export at `/data/ycfeng/tmp/d29_published_sources01/source/vllm`; it is not a Git checkout. |
| Prior GPU stage | `/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective04/` |
| Reviewer | Codex; caller-declared model `gpt-6.1-sol-sys-paygo`, reasoning effort `ultra` |
| Review scratch | `/data/ycfeng/tmp/codex-review/3fe2c025-7fc4-4d47-9318-393f42052d8a` |

The repository and parent `AGENTS.md` files are byte-identical. Applicable rules include implicit TP ranks and explicit DP ownership lanes (`AGENTS.md:559–588`), preservation of unchanged behavior and simulator fidelity (`AGENTS.md:796–801`), and the 2,000-line benchmark maintainability limit. No applicable `CLAUDE.md` was found.

Task evidence inspected includes the current requirements, current plan and Item 5 section, final progress section, the October 29 device-timeline report, and relevant communication/prediction tickets 12, 21, and 28. The governing requirements are:

- `requirements.md:197–201`, D31.5: within-run CV ≤ 5% for these collective prices; independent-median agreement is diagnostic.
- `requirements.md:225–236`, D31.10: prediction remains a sum of operator and communication components; native whole-step lookup tables are diagnostic only.
- `requirements.md:1543–1551`, D31.13: P1 profiling changes and 32 + 16 H200 measurements are approved; results use the existing `summary.csv` interface; failed candidates are not used; admitted candidates receive G/E CPU verification.

The separately requested TTFT-interference design, older deferred native qualification work, and unrelated worktree changes are excluded. The proposed replay has not been implemented, so successful existing tests establish supporting contracts, not correctness of the future implementation.

## 2. Assessment

**Verdict: changes_required.** The design has a viable component-measurement structure and a compatible consumer path. Its admission gates nevertheless allow systematic attribution error to enter a reusable price table. Tighten those gates and resolve the configuration and statistic definitions before implementation admission.

| Material requirement or question | Assessment |
| --- | --- |
| Component CSV inputs, no Simulator core change | Satisfied by the proposed interface. The consumer can load the planned schema; no whole-step price is proposed. |
| CV ≤ 5% in every admitted pass | Satisfied as a design requirement at §4 A1. Actual measurement quality remains unverified. |
| External captured events read relative to an outer event | Supported by the inspected upstream PyTorch API implementation, subject to same-device completion and version support. Not tested on the pinned image. The proposed preflight does not exercise the complete access pattern. |
| Global TP/PP/DP graph-capture context | Correct for the supplied vLLM tree when all participants execute the sequence. |
| Repeated tensor/workspace use | No demonstrated ordering or buffer-reuse defect was found. The exact 273-call, multi-variant replay still needs a GPU correctness check. |
| Critical-rank counterpart to native analysis | Approximate, not identical; see F002. |
| Event perturbation and attribution admission | Inadequate; see F001. |
| Spin schedule portability across widths and DP sizes | Unverified, and the stated bounding claim has no admission criterion; see F003. |
| Existing Item 5 configuration as stage basis | Requires an explicit call-list expansion; see F004. |
| Candidate lookup for G/E dispatch/combine | Confirmed at the backend interface with 42 synthetic exact lookups. |
| Double counting through Frontier lane maxima | No automatic duplicate charge was found for communication-induced rail waits. Native host/compute waits must remain excluded, and attribution needs a closure check. |
| Width coverage | The seven widths are a reasonable initial grid. The histogram is an estimate from global live requests, not direct evidence of every native or Frontier queried width. |
| G/E verification | Planned and required, not run in this review. |

### Design points confirmed as correct

1. **The retained collective skeleton and template are reproducible.** Rebuilding the template from the eight specified trace exports produced exactly 1,744 rank steps, 450 positions, 273 TP all-reduces, 88 dispatches, 88 combines, one logits gather, and 19,979.5 µs of programmed gaps. The rebuilt JSON equals the supplied template. The plan independently supplies 85 FP8 and three BF16 dispatches (`vllm_forward_collectives.py:403–459`).

2. **Global capture is the correct context for this participating sequence.** In the supplied vLLM source, `parallel_state.py:1683–1703` creates one capture stream and enters TP, PP, and DP group contexts. `parallel_state.py:710–722` orders initialization before that stream. Native `v1/worker/gpu/cudagraph_utils.py:435` uses the same global context. The existing benchmark's group-only capture is specifically justified for isolated per-call measurements (`vllm_collective_benchmark.py:497–504`); that isolation rationale does not apply when the full sequence activates every rail.

3. **The proposed native DP entry points and geometry are appropriate.** Native `distributed/device_communicators/all2all.py:76–85` selects the DP group for this non-sequence-parallel path, and `:193–209` calls `reduce_scatterv_into_output` with explicit sizes and supplied output. `cuda_communicator.py:541–545,857–860` normalizes uniform explicit sizes to the ordinary uniform path. The benchmark prepares matching supplied combine output and checks its returned storage alias (`vllm_collective_benchmark.py:434–464`).

4. **The CSV relabel and pooled-row removal are necessary and compatible.** The backend maps ATTN_DP gather/scatter to `all_gatherv`/`reduce_scatterv` (`measured_cc_backend.py:43–44`). It keys DP points by operation, group size, row bytes, graph mode, unequal-row flag, and payload size; scenario names are not selectors (`:163–186`). It pools medians at matching points (`:208–214`), so retained `graph_idle_b8` rows would dilute a replacement b8 price. Extra `spin_scale`, `cv`, and timing-domain columns do not change lookup.

5. **The prices reach the intended component calls.** `moe_operator_times.py:363–401` derives FP8/BF16 dispatch row layouts and calls `predict_dp_rows` for dispatch and BF16 combine. Synthetic candidates returned all 42 expected values across both DP sizes, three operations, and seven widths. TP and eager DP curves remained unchanged.

6. **TP and stage synchronization do not inherently re-add an identical rail price.** Frontier has no per-TP-rank scheduler (`AGENTS.md:580–582`). `expert_parallel.py:263–284` takes lane maxima and adds each collective duration once. Giving every logical lane the same communication-only scalar does not multiply that scalar by the participant count. Existing TP prices remain separate and unchanged. This supports the proposal to include communication-induced TP-rail coupling in DP prices; it does not justify importing native waits caused by host skew or unequal routed compute.

7. **The timing API is not inherently invalid.** Upstream PyTorch source retrieved into review scratch documents `external=True` as creating captured event nodes (`pytorch_event.txt:180–200`). Its CUDA event implementation uses `cudaEventRecordExternal` during capture (`pytorch_c10_cudaevent.txt:144–152`) and calls `cudaEventElapsedTime` after checking timing enablement, recording, and completion (`:193–212`). This supports an outer event and a captured event being compared after replay completion. These upstream files are not the pinned image's implementation; local Torch is 2.1.0 and lacks the `external` argument.

## 3. Findings

### F001 — P1 high — Admission validates graph duration but not the DP prices being exported

**Confidence:** High for the gate defect; GPU bias magnitude is unverified.

**Location:** [Design §3.3–3.4](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md:45), lines 45–59; §4 lines 89–96; §8 line 123.

**Contract:** A1–A4 are intended to admit valid component measurements. D31.5 establishes repeatability, while D31.10 requires the exported values to remain defensible communication components.

**Trigger:** In-graph events change a DP interval or the selected critical rail while compensating changes occur in TP waiting, gaps, or another phase. Alternatively, the implementation reads incorrect outer-relative offsets despite a passing internal-event interval check.

**Expected:** Admission establishes that the three exported DP statistics are accurately attributed, and that instrumentation has not materially moved time into or out of those statistics.

**Actual:** The only perturbation gate is `|timed/plain − 1| ≤ 2%` over the entire graph. Per-call event-free reconciliation is diagnostic only. The preflight checks the interval between two captured events, while production reads captured events relative to an outer, non-captured event.

**Evidence:** A synthetic 50 ms plain/timed pair can have identical total duration while each of the three BF16 dispatch intervals gains 100 µs and TP waiting loses 300 µs in total. Aggregate perturbation is zero, repeat CV can be zero, and collective counts and runtime identity remain unchanged. All four gates can pass while the BF16 price is wrong. This is a counterexample to sufficiency, not a claim that the proposed GPU run will exhibit that bias. Even without cancellation, the roughly 20 ms sleep portion dilutes the total-time gate.

**Impact:** A stable, systematically biased DP price can be admitted and multiplied over model layers. The backend does not use `cv` or `timing_domain` to validate measurements (`measured_cc_backend.py:140–186`), so the task analyzer is the admission boundary.

**Correction:** Extend the preflight to use the actual outer-begin → captured-event access path over multiple replays with deliberately changed offsets. Require finite, completed, ordered offsets within the outer window. Define a phase-attribution reconciliation for the exported FP8 dispatch, BF16 dispatch, and combine values, with DP time, TP time, programmed/measured sleeps, and overlap accounted for on compatible scopes. Keep the 2% whole-graph test as an additional check, not evidence of per-call accuracy. An independent plain-replay device timeline or staged instrumentation comparison can supply the missing attribution evidence.

**Verification:** A CPU gate test must reject the equal-total/changed-DP counterexample. On the pinned image, the preflight must demonstrate refreshed outer-relative offsets on successive replays. GPU admission must report per-component reconciliation errors and their dispositions.

### F002 — P2 medium — The critical-rank statistic is not the native analyzer's rule

**Confidence:** High for the difference; observed aggregate effect in retained traces is small.

**Location:** [Design §3.6](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md:70), lines 70–76. Supporting contract: `tests/integration/step5_pd/native_decode_critical_path.py:113–147`.

**Contract:** The design claims the same critical-rank rule as the native analyzer and uses its numbers as the native comparison.

**Trigger:** TP exit timestamps differ slightly across local ranks, or the following TP kernel starts before a combine kernel has fully ended.

**Expected:** The selected rank and charged intervals match the native endpoint-based, overlap-free attribution, or a measured tolerance establishes the approximation's error.

**Actual:** The native analyzer selects the latest TP **kernel start** (`:115–116`), clips preceding work to that start and the previous group endpoint (`:119–138`), and records overlap separately (`:142–147`). The design selects the largest `r1 − ref` using each rank's own reference and exports raw `a1 − a0`/`r1 − r0` durations.

**Evidence:** With rank 0 `ref=1`, `r1=102`, and TP start 102, and rank 1 `ref=0`, `r1=101.5`, and TP start 101.5, the native rule selects rank 0 but the proposed rule selects rank 1. This reversal needs only a 1 µs reference spread.

A local TP-group check of the supplied trace windows found 220/10,032 and 151/9,152 MoE-layer selections differing from the native TP-start rule. Reference spread was p50 0.664 µs, p90 1.032 µs, and maximum 1.905 µs. The average change in the selected raw dispatch-plus-combine cost was only +0.0374 and −0.0220 µs per layer. Raw versus TP-start-clipped combine means differed by approximately 1.66–1.69 µs. These local-group results test rule equivalence; they do not replace the published all-DP matched native summary.

**Impact:** The claimed equivalence is false without qualification. Raw intervals also do not directly reproduce the analyzer's overlap-free accounting. The retained difference is too small to explain the main TPOT gap, but the proposed job has no gate bounding it.

**Correction:** Specify this as an approximation unless validated. Use a reference-alignment/arrival check and an independent plain device timeline to compare selected ranks and phase sums with the native rule. Account explicitly for the negative combine-to-TP overlap and TP exit skew when reconciling to native numbers. If an exact event-only counterpart is unavailable without cross-rank clocks, retain that limitation and establish a numerical error bound before price admission.

**Verification:** Add synthetic tests with unequal references, near-tied arrivals, and combine/TP overlap. Report selection disagreement and per-step attribution differences on the actual replay, rather than assuming the reference is sufficiently aligned.

### F003 — P2 medium — Diagnostic spin sensitivity does not bound the template's portability

**Confidence:** High.

**Location:** [Design §3.5](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-11-02_p1_decode_sequence_collective.md:63) is specified in the reviewed file at `task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md:63–65`; §4 lines 96–98; §8 lines 121–124.

**Contract:** The design uses one DP4/b16 schedule for all widths and DP2, and says the spin-scale check bounds that approximation.

**Trigger:** Exported DP prices change substantially between spin scales, or timing depends on width-specific gaps that the two diagnostic cases do not cover.

**Expected:** The sensitivity result either supports portability within a declared budget or prevents an unsupported portability claim and limits candidate use.

**Actual:** Sensitivity runs only at DP4/b16 and DP2/b32, and every sensitivity result is diagnostic. A1–A4 impose no condition on the result. An arbitrarily large sensitivity can coexist with full admission of all spin-1.0 rows.

**Evidence:** A1–A4 contain CV, whole-graph perturbation, kernel identity, and runtime/preflight checks only. None compares spin-scale prices. §8 nevertheless states that the spin-scale check “bounds this effect.” Scaling all gaps also does not test the different per-layer and per-operator gap changes associated with width. Sleep kernels reproduce delay, not the memory traffic, cache state, or resource usage of native compute.

**Impact:** A repeatable schedule-conditioned price can be presented as a generally usable size curve without evidence that its conditioning is appropriate. The conclusion at line 98 is also too strong: equality to the five-call result establishes a null result for this proxy, not that all remaining native excess must be host skew or compute imbalance.

**Correction:** Predeclare a disposition for sensitivity: an accepted portability budget, restricted use, or no price admission when dependence is material. Use available width-specific traces or add representative schedule variations if the result is sensitive. State sleep/resource and TP-fusion differences as limitations of the DP result too; TP timings being diagnostic does not remove their influence on rail coupling. Treat the five-call/native ordering and the null-result interpretation as hypotheses, not causal conclusions.

**Verification:** The analyzer must handle a low-CV row set with materially different spin-scale prices without issuing an unconditional portability claim. The report must quantify sensitivity and explain which widths and runtime regimes the candidate supports.

### F004 — P2 medium — The copied Item 5 call list cannot build the specified full sequence

**Confidence:** High for the artifact mismatch.

**Location:** [Design §3.2](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md:36), lines 36–41; §3.5 line 66; §7 line 115. Prior stage: `d31_item5_collective04/before5/benchmark.json:70–75` in the external worktree named in the context.

**Contract:** The sequence maps to the configured native call plan and must contain 273 TP all-reduces plus logits. The same-allocation control is described as the existing all-ten-call plan with Item 5 `native_call_names`.

**Trigger:** Stage preparation copies the referenced Item 5 native-call selection while adding the new sequence section and widths.

**Expected:** The generated configuration includes every call needed by the complete-forward mapper and the promised control.

**Actual:** The supplied Item 5 `before5/benchmark.json` selects only `attention_all_reduce`, FP8 dispatch, BF16 dispatch, and combine. `forward_collectives` filters out all other calls when that list is supplied (`vllm_forward_collectives.py:330–339`).

**Evidence:** CPU planning against the exact prior configuration yielded four selected names, 92 TP all-reduces, and zero logits calls. A complete native plan yielded ten distinct names, 273 TP all-reduces, and one logits call. The copied configuration cannot pass the proposed position-count validation.

**Impact:** Literal reuse of the documented stage basis fails sequence construction, or requires an undocumented bypass of the call-selection contract. The planned CPU listing can catch this before a GPU allocation if it is made an explicit stage check.

**Correction:** Specify the required expansion to the complete native call list in the design and generated benchmark configuration. Include embedding, dense down-projection, shared-expert down-projection, routed-expert TP reduction, and logits in addition to the existing selection. Define host DP synchronization as a control-only call outside the 450-position sequence. Preserve native into-output naming.

**Verification:** Run the generated configuration through the future `--list-cases` path and assert all seven widths, both DP geometries, 273/85/3/88/1 sequence counts, and ten distinct control calls before stage dry run or submission.

### F005 — P3 low — The step-delta estimate needs FP8/BF16 weighting

**Confidence:** High that the formula needs an explicit definition.

**Location:** [Design §5](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md:104), line 104; §3.6 line 74.

**Contract:** The G/E verification budget must use the same component multiplicities as Frontier's per-layer pricing.

**Trigger:** FP8 and BF16 dispatch prices change by different amounts.

**Expected:** At a fixed width, the direct component delta is `85 × ΔFP8_dispatch + 3 × ΔBF16_dispatch + 88 × Δcombine`.

**Actual:** The design gives `88 × (Δdispatch + Δcombine)` without defining a weighted dispatch delta, although the export deliberately produces separate FP8 and BF16 prices.

**Evidence:** With dispatch deltas of 10/30 µs and combine delta of 20 µs, the weighted change is 2,700 µs. Using the dominant FP8 dispatch delta in the stated shorthand gives 2,640 µs. Across G/E, reached widths and scheduler feedback further prevent one fixed-width delta from being an exact TPOT prediction.

**Impact:** The admission report can misstate the expected change or attribute a discrepancy to the simulator when it comes from the comparison formula.

**Correction:** Write the weighted formula, or explicitly define `Δdispatch=(85×ΔFP8+3×ΔBF16)/88`. Distinguish the direct fixed-shape component delta from the resulting workload TPOT change.

**Verification:** A synthetic unequal-delta example must reproduce the component sum. G/E verification should report queried-width effects and observed aggregate changes separately.

## 4. Verification

Commands ran from the working root unless noted. `S` below is `/data/ycfeng/tmp/codex-review/3fe2c025-7fc4-4d47-9318-393f42052d8a`, and `PY` is `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`. These abbreviations resolve every command below to an absolute executable/output location.

| Check | Exact command or invocation | Expected versus observed | Status |
| --- | --- | --- | --- |
| Scope and revisions | `git status --short`; `git show -s --format=%H%n%D%n%s`; `git diff --cached --stat`; `git rev-parse 604385e0` | HEAD and proposed source resolved; staged diff empty; pre-existing changes excluded. | PASS |
| Supporting source identity | `git diff --name-only 604385e0447c5d8bbe177ca941439f8b5b8b9a93 HEAD -- frontier tests/integration/step5_pd/native_decode_critical_path.py data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv data/profiling/network/h200_dgx/step5_tp8_dp2/summary.csv` | Expected compatible source inspection; no changed paths returned. | PASS |
| Design tracking | `git ls-files --error-unmatch task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md`; `git check-ignore -v` on the same path | First command reported the file is not tracked; second identified `.gitignore:171`. This was used to resolve scope, not treated as a defect. | PASS |
| Focused regression | `env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1 "$PY" -B -m pytest tests/unit/test_collective_benchmark_helpers.py tests/unit/test_vllm_forward_collectives.py tests/unit/test_measured_cc_backend.py tests/unit/test_native_decode_critical_path.py -q -p no:cacheprovider --basetemp="$S/pytest"` | All existing contracts expected to pass; **280 passed in 4.84 s**. | PASS |
| Template reproduction | `env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_p1_decode_sequence/build_sequence_template.py "$S/rebuilt_template.json" /data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}_dp{0..3}.json.gz` | 1,744 rank steps; expected 450 positions and counts; 19,979.5 µs gaps. JSON comparison with the supplied template returned `True`. | PASS |
| Synthetic CSV integration | `env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -B "$S/check_candidate.py" "$S"` | Both candidates loaded; 21 exact lookups per DP size; 72 old rows removed per table, including nine `graph_idle_b8` rows; TP and eager DP curves unchanged. | PASS |
| Native rule equivalence | `env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -B "$S/check_native_rule.py" "$S/native_rule_result.json"` | Exact equivalence was claimed; 371 of 19,184 local-group layer selections differed. Cost effects were small as quantified in F002. | FAIL — equivalence claim |
| Copied configuration coverage | CPU heredoc loading the exact prior `before5/benchmark.json`, constructing `ModelShape.from_hf_config`, `ServingParallelism.from_engine`, `scenarios_from_grid`, and `forward_collectives` with its `grid.native_call_names` | Required 273 TP calls and one logits call; copied selection returned 92 and zero. Complete selection returned the required counts. | FAIL — copied configuration coverage |
| Hardware availability | `python3` heredoc importing Torch and printing `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, and `inspect.getsource(torch.cuda.Event)` | Local Torch **2.1.0+cu121**, CUDA availability `False`; local Event has no `external` parameter. This is not the target image. | PASS — environment diagnosis |
| Pinned-image event preflight, numerical collective checks, timed/plain attribution, spin sensitivity | Not executed | Requires the future implementation and authorized GPU execution outside this review. | NOT_RUN |
| G/E CPU simulations and final accuracy gates | Not executed | No admitted measurement candidate exists; synthetic sentinel tables are integration fixtures only. | NOT_RUN |

Review helper scripts, synthetic CSVs, and JSON results were written only to scratch. Upstream PyTorch event source was downloaded read-only for API inspection and retained there. A direct NVIDIA documentation fetch timed out; the timing assessment therefore relies on inspected PyTorch implementation and remains version-qualified.

The existing tests do not exercise the proposed sequence implementation. No full simulator fidelity matrix, GPU performance result, candidate admission, or G/E accuracy claim follows from these checks.

## 5. Open questions and next actions

The following remain unverified rather than confirmed defects:

- **Pinned Torch and FlashInfer graph behavior:** confirm the image supports external events, that timestamps refresh on every replay, and that all 273 TP calls produce correct results across repeated timed/plain captures. The supplied vLLM wrapper uses a shared workspace and documents rotating Lamport slots (`flashinfer_all_reduce.py:449–535`), but the exact underlying pinned FlashInfer implementation and hardware behavior were not exercised. Use rank-dependent finite inputs and validate expected gather/scatter/reduction outputs, not kernel counts alone.
- **Actual width coverage:** `lane_width_histogram.py:11–15` derives a padded width from `ceil(global_live/DP)`. That is useful for prioritization but does not prove maximum per-owner scheduled width, dummy padding, or mixed/PIECEWISE first-D-step coverage. Native batch descriptors and Frontier queried shapes are needed to substantiate “G and E never reach” rows above b32. Existing rows above b32 remain available, so this is a coverage/interpretation question, not a demonstrated lookup failure.
- **Proxy representativeness:** equal sleeps exclude unequal expert work, but they also exclude native compute resource traffic and change TP fusion/PDL behavior. A sequence result equal to five-call timing cannot uniquely localize the remaining native gap. Retain that result as a controlled-proxy observation.
- **Per-step closure:** the mean across a call's layers preserves that call's sum within a replay. Separate replay/pass medians, averaging across TP groups, and Frontier's phase maxima do not automatically preserve a workload critical-path sum. Report reconciliation before interpreting price changes as a closed TPOT budget.
- **Lookup scope:** scenario labels such as `sequence_decode_b16` do not restrict consumption to decode. Matching graph-shaped dummy lanes and PIECEWISE steps receive the same prices; eager and unequal-row curves remain separate. Plain logits rows are skipped (`measured_cc_backend.py:157–161`), and logits pricing continues through existing hidden-state curves. Document this scope when admitting the candidate.

Corrections should proceed in this order:

1. Resolve the complete configuration and control contract (**F004**), and verify it with CPU planning.
2. Define critical-rank equivalence, overlap accounting, and component-delta arithmetic (**F002**, **F005**).
3. Strengthen the actual timing-path preflight and component-attribution admission (**F001**).
4. Define sensitivity disposition and qualify portability/null-result claims (**F003**); substantiate reached widths from actual descriptors.
5. Implement the profiling-only change, run its new tests and existing regression suites, then stage the separately authorized GPU execution.
6. Build candidates only from admitted rows, verify exact replacement keys and unaffected curves, and run the required frozen-source G/E comparisons.

No CUDA API prohibition, confirmed Lamport deadlock, existing backend lookup defect, or automatic Frontier duplicate-wait charge was established. The confirmed issues are the design's admission and equivalence claims, its configuration mismatch, and its underdefined comparison formula.

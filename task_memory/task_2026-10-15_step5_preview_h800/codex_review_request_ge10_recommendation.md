# Review request: D31.13 option-4 results, analysis and recommended next decision

Report language: English. Review only; do not edit source, data, or task files. Scratch output, if any, goes under `/data/ycfeng/tmp/codex_review_ge10/`.

## Context

- Project: Frontier LLM inference simulator, worktree `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`.
- Task records: `task_memory/task_2026-10-15_step5_preview_h800/` (`requirements.md`, `plan.md`, `progress.md`). Read `requirements.md` from the line "Follow-up, 2026-11-03: I reported the decomposition" to the end for the decisions in force, especially YC's modeling principle:
  - A collective with the same payload costs the same on every rank; Frontier does not model particular ranks, rails or engines.
  - Gaps caused by hardware or cluster instability, or revealed only by measurement and root-cause analysis (entry skew, slowest of N equal ranks, rare stalls, exit skew), are not modeled; they stay recorded residuals.
  - The main simulation workflow must extend to other scales, models and settings without depending on such error sources.
- Calibration target: Step-5 on H200, P32 + D32. G = `h200_64` (DP4/TP8/EP32), E = `h200_32` (DP2). 6144 input / 1024 output tokens, 128 requests, QPS 1. Gate: each of 14 metrics within 0.1 relative error of native.
- Authority in force: option-4 source and data-format change approved and done. Any other new modeling, any measurement re-collection and any GPU run need YC's approval. CPU-only analysis of existing data is allowed when YC adopts it.

## Change set to review

Commits on `feat/step5-preview` (oldest first): `f01277cf` (option 4: last-entry collective prices, TP all-reduce keyed by graph mode), `e7544abe` (one summary row per collective group payload; uneven TP rows become samples, uneven EP rows stay holdouts), `8e780e41`, `afbe6d13` (records and ge10 results). Skill commit `d05c45b4` on `main` of `/data/ycfeng/Frontier` (`skills/frontier-calibration`). ge08 baseline commit: `604385e0`.

Key artifacts:

- `task_memory/task_2026-10-15_step5_preview_h800/test_report_2026-11-03_option4_collective_prices.md` (sections 1-6).
- `task_memory/task_2026-10-15_step5_preview_h800/review_2026-11-03_uniform_collective_principle.md` (principle review, sections A-E).
- `task_memory/task_2026-10-15_step5_preview_h800/progress.md`, sections "D31.13 follow-up 2", "D31.13 follow-up 3", and the option-4 section at the end.
- Earlier decomposition reports: `test_report_2026-11-03_nonmoe_device_time.md`, `test_report_2026-11-03_dispatch_sync_decomposition.md`, `test_report_2026-11-02_dp4_dp_wait_decomposition.md`.
- ge10 outputs: `/data/ycfeng/tmp/d31_ge10/<case>/` (copies in `evidence/d31_13_option4/ge10/`); ge08 outputs: `/data/ycfeng/tmp/d31_ge08/<case>/`; ge09 failure record: `/data/ycfeng/tmp/d31_ge09/`.
- Payload-row evidence: `/data/ycfeng/tmp/d31_13_option4/resummarize_payload/` (`curve_diff.txt`, `lookup_check.txt`, `forward_totals_diff.txt`, unit logs).

## What the lead reported to YC (summary of the delivered reply)

1. Results: ge10 TPOT falls about 3 ms per step against ge08 in both cases (E −2.73, G −2.99 ms). E: 12/14 within 0.1 (ge08 14/14; TPOT p50 −10.5% and E2E p50 −10.3% now fail). G: 2/14 within 0.1 (ge08 2/14). Both 14/14 within 0.3.
2. Analysis (test report section 6, "Reading"): the price no longer carries entry skew; native skew and slowest-of-N waits are residuals under the principle. The G TPOT gap (10.0 ms) was said to be of the size of: dispatch-side residuals 4.3-5.3 ms + non-MoE decode device-time gap about 1.5 ms + the 2.7-3.0 ms that collective prices no longer carry.
3. ge09 diagnosis and payload-row fix: an idle PREFILL engine's one-token dummy step is eager in native vLLM (`vllm/v1/worker/gpu/dp_utils.py:156-171`); measurement coverage lacked a one-token eager TP point; one-row TP groups of uneven eager scenarios supply it (4.89 us).
4. Recommended next decision: (1, recommended) investigate the non-MoE decode device-time gap (about 1.5 ms per step), CPU only with existing data; (2) accept the current result and record residuals; (3) approve D4 (move the DP finish-check interval key to the engine-build configuration, no numeric change).

## Lead's own pre-review concern (please verify, do not take as given)

While preparing this request I found that recommendation (1) appears to repeat D31.13 follow-up 2, which already reconciled the non-MoE decode device time (per-block gap +1.60 / +1.49 ms = about 3.0 ms underpriced minus 1.45 ms of TP all-reduce overpricing). Option 4 removed most of that TP all-reduce overpricing, so the 1.5 ms figure and the section-6 sum may double count. Section 6 also omits the expert-phase + combine block, which ge08 matched within 0.1 / 1.0 ms but whose combine price option 4 lowered by about 10%.

## Questions

1. Results: are the ge10 numbers, the ge08 comparison and the gate counts correctly derived from the outputs? Is ge10 a valid single-cause comparison against ge08 (runtime source differs only by option 4 and the payload rows)?
2. Payload-row fix: is treating one-row TP groups from uneven eager DP scenarios as samples at their own payload consistent with YC's principle and with how vLLM forms TP groups? Any hidden bias (for example concurrent traffic on other DP ranks during the measurement)? Is keeping uneven EP rows as holdouts right?
3. Analysis: is the section-6 attribution of the remaining G TPOT gap sound, or does it double count or omit blocks? What is a correct, non-overlapping per-step gap budget after option 4, from the existing evidence, split into (a) residuals under the principle, (b) differences specific to the native benchmark (for example `position_cyclic` routing), and (c) payload- or configuration-determined price errors that Frontier may legitimately correct?
4. Recommendation: does recommendation (1) hold? If not, what should the recommended next step be, given the principle and the authority limits above? Prefer a step that is CPU-only with existing data and that Codex can implement and verify; name its acceptance criteria. Say which candidates need YC's approval (new modeling, re-collection, GPU).
5. Anything in the principle review (sections A-E) or the skill change that conflicts with the principle or with the code.

Return a verdict for the results, the analysis and the recommendation separately (pass / pass with corrections / fail), with findings ranked by severity and file:line evidence.

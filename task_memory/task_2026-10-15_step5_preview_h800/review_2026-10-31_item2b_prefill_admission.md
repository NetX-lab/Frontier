# Item 2b PREFILL MoE admission review — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Review four completed PREFILL analyses, verify retained source support, distinguish checker failure from missing paired operators, and identify the smallest native remeasurement scope. |

## Reviewer and scope

Reviewer: OpenAI Codex, GPT-6, current workspace session. Standards and Spec were inspected locally by this reviewer; no independent sub-agent verdict is claimed. This is a bounded artifact and admission review, not a branch-wide code review.

Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Requirements: `requirements.md` D31.5 and D31.10; current Item 2b in `plan.md`, particularly the measured source coverage and numerical admission prerequisites. The review request requires retaining qualified measurements and fitted caches as candidates, rejecting failed source scopes, completing the two original decode jobs, and withholding publication, routing changes and G/E reruns. L2 is outside this review.

**Disposition: accept candidate retention and the source-local rejections. Admission for prediction remains INSUFFICIENT_EVIDENCE.** Four successful analyses and partial support do not establish a runnable complete predictor or fitted generalization.

## Inspected artifacts

Artifact root `R` is `/data/ycfeng/tmp/d31_direct_profiling_20261031_01`. Each package below was inspected through its `collection.json` and `analysis01/{summary.json,observations.csv,heldout_predictions.csv}`. Its two native CSVs were streamed to verify physical row counts, recorded SHA256 values, source keys and observation statistics.

| Package directory under `R/results/` | Recorded job | Physical CSV rows | Quality-pass observations | Supported held-out queries | Supported and quality-pass held-out observations | Fitted candidate partitions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `item2b_h20032_prefill_cuda_event_20261030_01` | `exp-1031-120144-133888` | 108 | 113/126 | 76/84 | 75 | 7/7 |
| `item2b_h20032_prefill_kernel_only_20261030_01` | `exp-1031-120143-860024` | 72 | 78/84 | 40/42 | 39 | 6/7 |
| `item2b_h20064_prefill_cuda_event_20261030_01` | `exp-1031-120144-100346` | 216 | 207/252 | 142/168 | 136 | 6/7 |
| `item2b_h20064_prefill_kernel_only_20261030_01` | `exp-1031-120144-000904` | 144 | 162/168 | 84/84 | 81 | 7/7 |
| Total | Four packages | 540 | 560/630 | 342/378 | 331 | 26/28 |

All four local collection receipts record `Succeeded`, `ANALYSIS_COMPLETE`, analysis exit 0 and `admitted=false`. Platform states are retained receipts, not fresh platform observations.

Additional inspected artifacts:

- `R/h200_{32,64}_prefill_support02/{summary.json,queries.jsonl,missing_queries.json}` and their existing model receipts.
- `R/check_prefill_support01.py`, `check_prefill_support01_failed.py`, `h200_32_prefill_support01.log`, and both support02 logs.
- `R/moe_curve_analysis01.py`; retained analysis commands bind this entry to SHA256 `fb9dbbd239810d024d14ff87f1deb1915f564bde392c81ae37ab9e0b0dcb231c`.
- `/data/ycfeng/tmp/d31_inventory_20261030/h200_{32,64}_source02/{inventory_summary.json,source_forwards.jsonl.gz}` and `h200_{32,64}_coverage01/prefill_inputs.json`.
- Repository support owners: `tests/integration/step5_pd/moe_curve_coverage.py`, `frontier/execution_time_predictor/{step5_moe_curves.py,moe_operator_curves.py}`, the existing `frontier_workload.py` device mapping, and the prior source-support and MoE-selection reviews. These code reads establish error attribution; they do not reopen implementation review.

## Standards

No admission-rule violation was found in the inspected quality filtering. Recomputing native CSV `std/mean` and the declared statistics, sample and kernel-count checks reproduced all 630 observation verdicts with zero mismatches. Every observation has 20 samples and positive integral recorded operator kernel counts. All 70 rejected observations fail CV; they remain visible. The eight local CSV hashes match the collection receipts and analysis summaries. All 26 cache-file hashes match the retained support receipts.

D31.5 permits row admission at CV <=5%; an independent second median is diagnostic. No additional independent-median gate is recommended. Retaining a fitted cache is acceptable candidate retention; it does not make every source key or the whole predictor qualified.

The inspected analysis targets individual operator medians and kernel counts. No whole-step time lookup is introduced by these artifacts; this is consistent with D31.10. This statement is limited to the reviewed artifacts, not an audit of every E2E input.

## Spec findings

### F1 — Distinguish partial key support from absent paired gating models

The support02 counts are independently reproduced from `queries.jsonl`, including deduplication of missing keys and matching recorded forward frequencies:

| Retained schedule | PREFILL inputs / observed mode combinations | Supported query rows | Failed query rows | Unique missing keys | Paired source initialization |
| --- | ---: | ---: | ---: | ---: | --- |
| H20032 | 3 / 3 | 116/126 | 10 | 5 | CUDA_EVENT groups pass; KERNEL_ONLY BF16 fails |
| H20064 | 5 / 5 | 368/420 | 52 | 5 | CUDA_EVENT BF16 fails; KERNEL_ONLY groups pass |

These are operator/lane/rank query counts over unique recorded input/mode combinations, not counts of fully executable forwards. The inventories contain 1,376 H20032 PREFILL forwards and 1,024 H20064 PREFILL forwards. Query frequencies agree with those inventories.

Seven unique misses occur within existing fitted source models: the exact `(source_physical_rows, source_live_rows)=(1,0)` row failed quality admission. Three more unique misses belong to two entirely absent qualified paired operators:

- H20032, KERNEL_ONLY, gathered width 2, BF16 layers `88-90`: `moe_gating_linear`. Both training source observations fail CV: 9.0872% and 12.3261%; admitted training rows are 0. No candidate for this operator was fitted.
- H20064, CUDA_EVENT, gathered width 6131, BF16 layers `88-90`: `moe_gating_routing_topk`. All four training source observations fail CV. The active `(6128,6128)` row has CV 108.5938%; the three `(1,0)` rows have CV 15.2421%–21.1879%. Admitted training rows are 0. The missing operator affects both active and dummy source keys.

The source support checker deliberately constructs a lightweight predictor and enumerates available operator support. `check_prefill_support01.py:39-45` separately records paired-source initialization failures. The actual initialization path in `step5_moe_curves.py:43-85` requires the paired source operators before using the gathered model. Therefore the successful query rows cannot override these failures. The current `INSUFFICIENT_EVIDENCE` status and false publication/routing flags correctly preserve this distinction.

All enumerated gathered operator queries pass their support checks. Rejecting whole grouped-GEMM partitions or repeating all four PREFILL packages would discard useful evidence without addressing the localized source failures.

### F2 — The initial local checker failure has a separate cause

The retained `h200_32_prefill_support01.log` fails in `ReplicaConfig.__post_init__` with `ValueError: [BaseNodeSKUConfig] Invalid type string: h200_pairwise_nvlink`. The failed script constructs the unsupported network identifier before attempting to replace it. The corrected script obtains `device, network_device` from `DEVICES/CASES` before construction; the existing H200 mapping is `('h200', 'h200_dgx')`.

This is a local checker configuration failure before model support inspection. It is neither a failed native measurement nor the missing paired gating-operator failure in support02. The retained log and corrected support02 artifacts support the repair attribution; no GPU rerun follows from it.

### F3 — Held-out support does not establish fitted generalization

The 342 supported held-out predictions include 11 observations that fail CV; only 331 are both supported and quality-pass. Preserve their quality labels when reporting errors. Every supported prediction uses an exact feature lookup, and every supported gathered prediction uses an already measured ordered count vector. All four summaries report zero non-exact-count and zero estimated-active held-out predictions; source/order pair comparisons remain `NOT_COLLECTED`.

These artifacts provide exact-key repeat evidence. They do not verify the fitted estimator on unseen active features or non-exact ordered counts. The previously recorded finite BF16 active error of 12.6176% remains a separate unresolved result; these PREFILL measurements do not supersede it. No new fitted generalization, canonical accuracy or E/G acceptance claim is supported.

## Exact gaps and smallest targeted native remeasurement plan

Every key below is source-local, PREFILL, `operator_curves`, with `gating_context=standalone_legacy`. FP8 denotes layers `3-87` / DeepGemmExperts; BF16 denotes layers `88-90` / TritonExperts. Preserve the selected native source, precision, method and gathered-width binding.

| Topology / method / gathered width | Layer group | Operator | Exact physical/live keys | Existing state | Unique keys |
| --- | --- | --- | --- | --- | ---: |
| H20032 / CUDA_EVENT / 6129 | FP8 and BF16 | `moe_gating_linear`, `moe_gating_routing_topk` | `(1,0)` for each operator/group | Model exists; exact row rejected | 4 |
| H20032 / KERNEL_ONLY / 2 | BF16 | `moe_gating_linear` | `(1,0)` | No qualified paired operator | 1 |
| H20064 / CUDA_EVENT / 6131 | FP8 | `moe_gating_linear`, `moe_gating_routing_topk` | `(1,0)` for each operator | Model exists; exact row rejected | 2 |
| H20064 / CUDA_EVENT / 6131 | BF16 | `moe_gating_linear` | `(1,0)` | Model exists; exact row rejected | 1 |
| H20064 / CUDA_EVENT / 6131 | BF16 | `moe_gating_routing_topk` | `(6128,6128)` and `(1,0)` | No qualified paired operator | 2 |

Recommended continuation, not executed by this reviewer:

1. Complete collection and admission analysis of the **two original decode jobs**, preserving their original identities. This remains required independently of PREFILL gaps; do not relaunch them. Keep the qualified PREFILL observations and 26 existing fitted caches as candidates.
2. Before another timing attempt, inspect the retained source-local measurement samples and timing boundaries to test a concrete explanation for the high CV. The inspected aggregate statistics do not establish a cause such as warm-up, clock variation or timer placement. Do not alter CV, clip samples or substitute a different measurement family.
3. Use one bounded supplement containing only three existing logical input shapes: H20032 active PREFILL `[6128,1]` with live rows `[6128,0]`, CUDA_EVENT; H20032 all-dummy PREFILL `[1,1]` with live rows `[0,0]`, KERNEL_ONLY; H20064 active PREFILL `[6128,1,1,1]` with live rows `[6128,0,0,0]`, CUDA_EVENT. Their existing input IDs are respectively `h200_32_prefill_00000`, `h200_32_prefill_00001`, and `h200_64_prefill_00000`. Target only the operators/keys in the table. The current producer may execute complete frames as necessary; passing grouped and quantization scopes do not need a blanket repeat.
4. Obtain a qualified training observation for each missing exact key using the existing 20-sample plan and CV <=5%, retaining fresh evaluation observations separately. Preserve existing held-out inputs as evaluation-only. Do not borrow H20064 KERNEL_ONLY rows for H20032 or CUDA_EVENT, or promote held-out rows silently. Once justified by new native measurements, rebuild only affected operator candidates, then repeat paired-source initialization and the affected retained-source support checks. Done means no missing exact keys and valid paired source initialization, not merely analysis exit 0.
5. Separately satisfy the existing non-exact active held-out requirement where recorded inputs provide such cases. If they do not, report the unavailable evidence explicitly. Complete P/D support on the actual position-priced schedule and the required decision review before publication, routing changes or clean G/E reruns. Keep cadence off, collective B unchanged and PREFILL queue 2.

The three shapes are the smallest input scope supported by the observed ten-key gap list. They are not a promise that repeating timing without a diagnosed cause will pass, nor a prescription to rerun the full campaign.

## Verification and limits

Read-only verification used `/usr/bin/python3`, Python 3.10.6, with standard-library `json`, `csv`, `gzip`, `hashlib`, `collections` and `math`. CSV inspection used `csv.field_size_limit(sys.maxsize)` and streaming `csv.DictReader`; bounded native-CSV and forward-inventory checks ran under `timeout 60s`. Recorded analysis commands, interpreter paths and original work directories are retained exactly in each `collection.json`; none was executed by this review.

Observed checks: eight local CSV hash matches; 540 physical rows matching declared inventories; all 630 raw observation verdicts reproduced; four summary counts reproduced; 26 fitted-cache receipt hashes matched; both missing-key sets and forward-frequency mappings reproduced. Support receipts bind `moe_curve_coverage.py` to SHA256 `af0138d3923ab28a35e3741c694c6a56733a9aad2f20739ca9775d9dec343b49`, matching the inspected source. The reviewer read the existing support and initialization evidence and its owners; no new predictor execution or fitting was performed.

The milestone self-check used the current requirements, plan and progress: this requested admission review is complete; native missing-key repair, original decode completion, non-exact held-out evaluation and actual position-schedule coverage remain unfinished. No unrelated implementation work was added. Only this review record was written; no staging or commit was performed.

No GPU, platform or SSH operations occurred. Cloud paths and native terminal states were read from local receipts only. Raw per-sample distributions, a causal explanation for high CV, current decode terminal states, complete runtime initialization, fitted generalization, actual position-priced schedule coverage and E/G accuracy remain unverified by this review. L2 remains with its separate reviewer.

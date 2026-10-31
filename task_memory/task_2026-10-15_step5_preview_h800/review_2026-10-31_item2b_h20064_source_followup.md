# D31 Item 2b H20064 full-source follow-up: numerical and support outcome review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Review completed support03 and the new/old CUDA_EVENT observations and held-out results; inspect four remaining source-key statistics and record partial admission and the smallest disposition. |

**Verdict: accept the completed follow-up as partial native numerical evidence. Its 70 qualified training observations may remain in this generation's candidate models; its 141 qualified held-out observations remain validation-only. Full source coverage and price publication remain unqualified.** The BF16 active-source routing initialization blocker is resolved. Four exact CUDA_EVENT masked-source gating keys remain unsupported because their measured observations fail CV admission. No unchanged full-source rerun or timer/core repair is justified by this outcome.

Reviewer: OpenAI Codex, the independent reviewer requested by the user, using the session's default Codex model. Component: H20064 PREFILL, TP8/DP4/EP32, original-producer full-source follow-up. Review date: October 31, 2026. This review is independent of the original decode jobs/collector, Faraday's L2 gaps, and the closed H20032 retained-neighborhood investigation.

## Scope, records and inspected artifacts

This is a read-only outcome review. The reviewer read the completed `support03` summary/missing/query artifacts, new and old `analysis01` summaries/observations/held-out predictions, the analysis/support scripts as text, and selected fields for the remaining four exact raw statistics. No support command, fit, stage build, GPU or platform action, external advisor, test, or trace campaign was executed. Only this review file is written; main task records remain unchanged.

Requirements reread: `requirements.md:182–184` retains within-run CV at most 5% and treats independent-median agreement as diagnostic; `:188–190` excludes new qualification machinery; `:208–213` restricts whole-step tables to diagnosis. Relevant parent state was read at `plan.md:205–207` and `progress.md:286–292`; the user's newer completed-follow-up instruction supersedes their earlier in-progress wording for this slice.

Path aliases used below:

- `ROOT`: `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01`.
- `SUPPORT`: `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/h200_64_prefill_support03`.
- `NEW`: `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/analysis01`.
- `OLD`: `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_prefill_cuda_event_20261030_01/analysis01`.
- `RAW`: `ROOT/results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/artifacts/train/moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv`.

| Artifact | Exact inspected path | SHA-256 of the local artifact |
| --- | --- | --- |
| SUPPORT summary | `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/h200_64_prefill_support03/summary.json` | `390f47acce18e16070879338678d80f7ce4b66dbbd26c0088586332c5e1f1586` |
| SUPPORT missing | `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/h200_64_prefill_support03/missing_queries.json` | `c39563d4b84f6f59eaee51d7b060e6203ed0f34f6cce49924b946d6373cd365b` |
| SUPPORT queries | `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/h200_64_prefill_support03/queries.jsonl` | `80c71ca91fede00518c5c14a35c00c60d1e735d66ccb6a820e2de0ef49910c3a` |
| NEW summary | `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/analysis01/summary.json` | `07f8ad6e0c2f5d1bf2f8634676497511ff0c9cabc69d0cdf647dc5023b33f025` |
| NEW observations | `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/analysis01/observations.csv` | `188b38c6bfb3101b49b15664677b41b2f57ae7273fd352d06f64664f25ae89f1` |
| NEW heldout | `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/analysis01/heldout_predictions.csv` | `ec747990bab7e38092ea95551a2e6c4db7e2a15dfb563bd468841e37d3398a7a` |
| OLD summary | `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_prefill_cuda_event_20261030_01/analysis01/summary.json` | `9deaf93b19e5d8c85b8b057b36b2d09aea80e0e5a9c03b62ff7bf855a8fbbc98` |
| OLD observations | `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_prefill_cuda_event_20261030_01/analysis01/observations.csv` | `71b5fd8df47729383a271bf3d5e33cb3c5487e065c4fee5adbee37b27793e125` |
| OLD heldout | `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_prefill_cuda_event_20261030_01/analysis01/heldout_predictions.csv` | `03a85e8d93a6db19bb4614ee0ec60458fe34eeecf44215ee6771794939bf433b` |
| Completed collection | `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/collection_state01.json` | `fb78001ced21aa3411b4412495bb2964e93456a8bc47490bada9be8a1134069f` |

The completed collector records job `exp-1031-124700-710254`, terminal `Succeeded`, analysis exit 0 and `ANALYSIS_COMPLETE`. Those persisted receipts were read; the platform was not re-inspected. Recorded input CSV hashes agree between the collector and NEW summary: train `95f0db8fc9265d16263654c4319b64fecedd23934deb974501d0e754fc2e4acd`, held-out `9250e3181bafa273512d8e2d55aae21505eae704b4c281451bc96cb6cd4a9acd`. The reviewer did not perform another full raw-CSV hash pass. The collector reports 72 training and 144 held-out physical CSV rows, corresponding to 84 training and 168 held-out operator observations.

## H001 — High: paired initialization passes, but four consumed source keys remain missing

`SUPPORT/summary.json` reports 372/420 supported queries, compared with the main agent's previously confirmed 368/420 baseline. The persisted query rows independently show:

| Measurement family | Supported | Unsupported | Total |
| --- | ---: | ---: | ---: |
| CUDA_EVENT | 288 | 48 | 336 |
| Original KERNEL_ONLY | 84 | 0 | 84 |
| Combined PREFILL support03 | 372 | 48 | 420 |

There are five input rows and five observed forward-mode combinations. The four CE cases have graph modes `NONE/NONE/NONE/NONE`; the separate KERNEL_ONLY case is supported by the existing original models. This is the existing balanced-schedule inventory check, not a forward-frequency-weighted accuracy measurement or a decode check.

All four persisted source-initialization checks pass: CUDA_EVENT for routed groups `3-87` and `88-90` at gathered width 6131, and original KERNEL_ONLY for those two groups at width 4. The support script deliberately checks initialization separately from individual query support (`check_prefill_support03.py:40–61`). A model's existence and paired-source initialization do not supply every exact source-local feature key.

The four remaining semantic keys are:

| Routed group / precision | Operator | Family / role | Gathered width | Source physical/live rows | Context | Missing query instances |
| --- | --- | --- | ---: | --- | --- | ---: |
| `3-87` / FP8 | `moe_gating_linear` | CUDA_EVENT / PREFILL | 6131 | `(1, 0)` | `standalone_legacy` | 12 |
| `3-87` / FP8 | `moe_gating_routing_topk` | CUDA_EVENT / PREFILL | 6131 | `(1, 0)` | `standalone_legacy` | 12 |
| `88-90` / BF16 | `moe_gating_linear` | CUDA_EVENT / PREFILL | 6131 | `(1, 0)` | `standalone_legacy` | 12 |
| `88-90` / BF16 | `moe_gating_routing_topk` | CUDA_EVENT / PREFILL | 6131 | `(1, 0)` | `standalone_legacy` | 12 |

Each key occurs in three masked source placements across the four CE input/mode cases, hence 48 unsupported query instances. `missing_queries.json` retains one representative per semantic key, using input `h200_64_prefill_00000`, source lane 1. The failure reason is exactly `MoE source-local curve requires an exact physical/live measured key`. Here `all_dummy=false`: the global input still has an active source, while these particular source frames have one physical row and zero live rows. They cannot be replaced by the active `(6128,6128)` source key, a global all-dummy key, another gathered width, another precision/backend, or the KERNEL_ONLY family.

The new BF16 active routing training row is `NEW/observations.csv:146`: source lane 0, `(6128,6128)`, median 47.056001 us, CV 1.717762%, 20 samples, twelve kernels. The old corresponding row fails at CV 108.593816%. The new model supplies the four supported BF16 CE routing queries at active lanes 0/1/2/3 in observed input indices 0/2/3/4. This explains the four additional supported query instances. It also resolves the old BF16 routing model absence without resolving the masked-source keys.

Disposition: close the active BF16 initialization blocker. Preserve `SUPPORT.status=INSUFFICIENT_EVIDENCE`; 372/420 is partial coverage. `decode_coverage_checked=false`, `position_priced_schedule_checked=false`, `price_publication=false`, and `routing_switch=false` remain material limits.

## H002 — High: admit qualified observations individually and keep held-out rows out of training

The persisted observations reproduce the reported numerical totals:

| Measure | Original CE | Full-source follow-up CE |
| --- | ---: | ---: |
| Physical CSV rows | 216 | 216 |
| Operator observations passing quality | 207/252 | 211/252 |
| Training observations passing quality | 69/84 | 70/84 |
| Held-out observations passing quality | 138/168 | 141/168 |
| Held-out queries supported | 142/168 | 144/168 |
| Held-out observations both quality-passing and supported | 136/168 | 141/168 |
| Supported held-out observations failing quality | 6 | 3 |
| Maximum relative error among quality-passing, supported held-out observations | 1.922415% | 7.150439% |

NEW excludes 41 observations, all with reason `cv`: fourteen training and twenty-seven held-out observations. No observed rejection is due to sample count, nonfinite/invalid statistics or kernel count. Every observation records twenty samples and a positive integral kernel count. The analysis does not insert held-out observations into the training input: `moe_curve_analysis01.py:145–160` records qualities for both splits, then selects only passing training rows; `:184–201` evaluates held-out rows separately. The resulting seven partitions are fitted using the 70 admitted training observations.

Thus “211 admitted observations” is a quality total across both splits. It is not 211 training rows, 211 independently supported canonical queries, or permission to publish all physical rows. The 141 passing held-out observations are validation evidence only. The thirty-nine observations that fail in both runs and the two old passes that fail in the new run remain retained as failures in their respective generation.

The new passing set is not a superset of the old passing set. Matching all 252 observation keys gives 205 pass in both runs, 39 fail in both, six newly pass, and two newly fail. Specifically, the new FP8 quantization training observation at source lane 1 fails (CV 8.903170%, `NEW/observations.csv:27`), although it passed previously. FP8 grouped-GEMM held-out rank 27 at original input/source lane 3 now fails (CV 6.184534%, `NEW/observations.csv:97`), although it passed previously. The total gain of four quality passes should not be described as uniform numerical improvement.

Disposition: retain the 70 current training observations and 141 current validation observations as this generation's individually qualified evidence. Retain all 41 rejected observations in the original artifacts. Do not recover missing keys by clipping samples, weakening CV, substituting a failed old/new observation, or treating a supported query as a quality pass.

## H003 — Medium: held-out error worsened and the valid comparison is limited to exact measured features

Per-operator disposition is as follows. Training, support, both and maximum error are shown as original -> follow-up; both means quality-passing and supported. Source operators have eight held-out observations; grouped GEMM has sixty-four per precision group.

| Routed group | Operator | Qualified training | Held-out support | Held-out both | Maximum valid relative error |
| --- | --- | --- | --- | --- | --- |
| FP8 `3-87` | gating linear | 1/4 -> 1/4 | 2/8 -> 2/8 | 2 -> 2 | 0.620148% -> 0.666804% |
| FP8 `3-87` | routing top-k | 1/4 -> 1/4 | 2/8 -> 2/8 | 2 -> 2 | 1.922415% -> 7.150439% |
| FP8 `3-87` | input quantize | 3/4 -> 2/4 | 8/8 -> 8/8 | 2 -> 6 | 0.214410% -> 1.470588% |
| FP8 `3-87` | grouped GEMM | 31/32 -> 32/32 | 64/64 -> 64/64 | 64 -> 63 | 0.553341% -> 0.552031% |
| BF16 `88-90` | gating linear | 1/4 -> 1/4 | 2/8 -> 2/8 | 2 -> 2 | 0.117269% -> 0.108239% |
| BF16 `88-90` | routing top-k | 0/4 -> 1/4 | 0/8 -> 2/8 | 0 -> 2 | unavailable -> 3.084471% |
| BF16 `88-90` | grouped GEMM | 32/32 -> 32/32 | 64/64 -> 64/64 | 64 -> 64 | 0.552149% -> 0.855441% |

The largest valid new error is FP8 routing top-k at `NEW/heldout_predictions.csv:16`, input `h200_64_prefill_00004_heldout_source_order`, source lane 2:

- Actual median: 45.200001 us; predicted median: 48.432000 us.
- Absolute error: 3.231999 us; relative error: 7.150439%.
- Held-out CV: 0.959381%; actual/predicted kernel count: 12/12.
- `domain_membership=inside`, `observation_admitted=True`, `exact_feature_lookup=True`.

The second FP8 routing comparison (`:13`) has actual 45.311999 us, predicted 48.432000 us and relative error 6.885597%. The corresponding old maximum (`OLD/heldout_predictions.csv:16`) has actual 46.608001 us, predicted 45.712002 us and relative error 1.922415%. The current active training median is higher while the current held-out medians are lower; the observed discrepancy is larger. These aggregates do not identify the timing cause, and D31.5 does not require an independent second median to agree as an admission gate.

All 141 valid new predictions use exact feature lookup. The 127 valid grouped-GEMM predictions also have exact ordered expert counts; the fourteen valid source predictions do not use that expert-count field. Kernel-count absolute error is zero for all valid new predictions. NEW summary records zero non-exact-count predictions and zero estimated-active held-out predictions. This is measured-feature and source-placement evidence, not demonstrated interpolation/extrapolation accuracy or complete position-priced-schedule support.

The 7.150439% maximum applies only to the qualified and supported subset. Among the three supported held-out quality failures, FP8 input quantization at `NEW/heldout_predictions.csv:18` has CV 8.603144% and relative error 17.611507%; at `:23` quantization has CV 9.915143% and error 2.084331%; at `:53` grouped GEMM rank 27 has CV 6.184534% and error 0.281333%. These rows remain failures even when their prediction error is small. Reporting 7.150439% as a maximum for all supported rows would be false.

Disposition: report the larger valid error explicitly. No valid new subset error exceeds 10%, but that observation does not establish the full source path, an E2E acceptance result, or price publication. Preserve the old run as an independent comparison instead of replacing its measured history or choosing a generation merely because its maximum is smaller.

## H004 — High: exact raw statistics confirm that the four masked-source gaps are CV failures

The two representative RAW CSV records contain the four requested statistics: FP8 routed group at line 3 and BF16 routed group at line 39. Each has source lane 1, `num_tokens=1`, `live_routing_token_count=0`, `masked_routing_token_count=1`, gathered width 6131, eager graph mode and `standalone_legacy` context. Their provenance fields record `evidence_kind=native_measurement`, `measurement_type=CUDA_EVENT`, source revision `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`, architecture `step5`, profiling precision BF16 and dummy weights. FP8/BF16 in this table identifies the routed layer group; it does not assert an FP8 gate kernel.

All values below are microseconds, converted from the retained millisecond statistics. CV is `std / mean * 100`.

| Routed group / operator | Raw line | Samples / kernels | Min | Max | Mean | Median | Std | CV |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 gating linear | 3 | 20 / 1 | 6.912000 | 47.552001 | 9.088000 | 7.088000 | 8.824728 | 97.103077% |
| FP8 routing top-k | 3 | 20 / 12 | 140.799999 | 437.344015 | 201.508801 | 185.999997 | 63.784560 | 31.653486% |
| BF16 gating linear | 39 | 20 / 1 | 6.880000 | 54.816000 | 11.059200 | 7.104000 | 12.004114 | 108.544146% |
| BF16 routing top-k | 39 | 20 / 12 | 124.608003 | 283.616006 | 174.393601 | 168.623999 | 39.726989 | 22.780073% |

These values reproduce `NEW/observations.csv:3`, `:15`, `:135`, and `:147`. The corresponding masked-source lanes 2/3 also fail for both operators and groups (`:4–5`, `:16–17`, `:136–137`, `:148–149`), so there is no admitted duplicate `(1,0)` training key hidden behind the representative lane-1 failure. The three masked frames per group account for twelve failed gating training observations. The other two failed training observations are FP8 input quantization.

The four representative raw observations have finite, ordered statistics, twenty samples, and positive integral paired kernel counts. They are excluded because CV greatly exceeds 5%, not because the stage omitted them or initialization lacks an operator model. The linear maxima are far above their medians; top-k spans are also broad. Aggregate min/max/mean/std cannot identify sample order, host/event delay, kernel execution variation, or a causal intervention. No retained trace was read and no sample was removed in this review.

Disposition: keep these four exact keys unsupported. An unchanged full-source retry would repeat a path whose masked-source gates fail in both the old and current collection. It would not answer a new causal question. Any further decision should begin with the retained evidence for these four CE source keys, keeping the layer group, native binding, `(1,0)` rows, gathered width and context intact. This outcome review selects no timer change or GPU intervention.

## Native identity and generation boundary

For the six partitions fitted in both runs, the parsed measurement identities differ only in `native_source.profile_generation`: original `item2b_h20064_prefill_cuda_event_20261030_01` versus current `item2b_h20064_prefill_cuda_event_source_followup_20261031_01`. The other parsed identity fields, including installed native-source hashes, source/config revision, model-config hash, backend/context, quantization signature and runtime identity, compare equal. BF16 routing has no old fitted identity because no old training observation qualified.

Within each completed analysis, the code requires train/held-out physical partitions and source/runtime identities to agree (`moe_curve_analysis01.py:133–159`); it applies the unchanged support validator and exact/estimated lookup policy (`:94–118`). The active exact-key support gain is therefore meaningful for the measured producer/native context. It does not justify silently rewriting the generation field or assembling a union of the best-CV old/new rows. Keep this generation's candidate evidence separate, with the original data preserved for comparison. This review performs no cross-generation merge, loading change or refit.

## Smallest justified disposition and remaining blockers

1. Accept the completed original-producer follow-up and retain its seven existing candidate partitions, 70 passing training observations and 141 passing held-out validation observations. Close the old active BF16 routing initialization blocker. Preserve the 41 failures and the old independent run.
2. Keep publication and full-source admission withheld. The real remaining PREFILL source-support blockers are exactly the four CE masked `(1,0)` gating keys above, representing 48 observed query instances. Paired initialization is no longer the blocker; there is no evidence for bypassing the exact measured key or CV rule.
3. Close this outcome review without another full-source run. If the main agent pursues the source-variance question, limit its next decision to retained evidence for those four keys; aggregate statistics do not select a repair or intervention. The independent decode collection and L2-gap work retain their existing owners. Actual position-priced-schedule coverage and any later full training/price publication are outside this review and remain unverified here.

## Read method, verification limits and completion checkpoint

Reviewer inspections used standard-library Python 3.10.6 with `-B`, `csv.DictReader` and `csv.field_size_limit(128 * 1024 * 1024)`. Counts were derived from `observations.csv` split/admission fields and `heldout_predictions.csv` domain/quality fields. Only rows with both flags were included in the valid maximum; their kernel-count and exact-lookup fields were summarized. Support multiplicities were summarized from persisted `queries.jsonl`. RAW inspections exported selected identity and timing fields; native-facts/point-diagnostics bodies were not reviewed in full. Identity comparisons were reported by changed keys rather than using provenance text as evidence of numerical accuracy. One initial read treated the observations' Python-list `reasons` representation as JSON; the corrected read used `ast.literal_eval` and reproduced the CV-only rejection counts. It changed no artifact.

The support and analysis commands preserved by the main agent were read as receipts, not executed. No model was loaded or fitted by the reviewer. `heldout_pair_check=NOT_COLLECTED` and the single-method paired-count check is `NOT_APPLICABLE_SINGLE_METHOD`; zero predicted-count error in this review is not a new cross-method paired experiment. Native execution receipts, collected CSVs and published analysis flags do not establish complete runtime prediction or publication.

Completion self-check under the already-read `check-progress` skill: persisted outcome counts, old/new interpretation, exact four-key disposition, and this sole English review are complete. D1–D7 were checked with no drift: inspections remained on the requested completed artifacts, no support/fit/GPU retry occurred, the raw-stat read answered the named missing-key question, and independent work was not duplicated. S1–S6 revealed no new defect in this finite review slice; newer user completion facts govern the older parent in-progress wording. The route is to return this verdict, preserve partial evidence and the four blockers, and let the main agent continue its separately authorized work. These are deliverable completion findings, not production approval.

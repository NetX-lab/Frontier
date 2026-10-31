# D31 Item 2b: preserve admission when exporting MoE inputs

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Define fresh model evaluation for the exported observations using immutable heldout measurements and inputs. |
| 2026-10-31 | Inspect the existing CSV consumer and quantify conservative whole-frame admission from completed reports. |

## Required behavior

The existing finite analyzer admits each operator independently. A raw source-local physical CSV row contains all applicable gating and quantization observations, some of which can fail D31.5 while others pass. The production shared trainer consumes those complete rows without the task's CV filter. Passing the original raw CSV would therefore reintroduce rejected observations. Removing individual timing fields or typed contracts is incompatible with `filter_moe_operator_rows`, which requires the complete applicable physical scope.

Use the existing CSV representation and role-specific input paths. Export a physical row only if every applicable operator observation on that row passes the original20-sample/CV<=5% rule. Keep every field of retained rows unchanged and preserve original raw CSVs and rejection reports separately. Held-out rows never enter exported training inputs. No new core flag, metadata schema, selector, source identity or quality threshold is proposed.

## Observed effect on existing generations

The preparation reads completed `observations.csv` reports and frozen training-input JSONs; it does not rerun native profiling, fitting or model support.

| Case / role / method | Physical train cells | Jointly qualified cells | Additional absent source keys |
| --- | ---: | ---: | ---: |
| H20032 PREFILL CUDA_EVENT | 36 | 34 | 1 |
| H20032 PREFILL KERNEL_ONLY | 36 | 33 | 1 |
| H20032 DECODE KERNEL_ONLY | 12456 | 12278 | 12 |
| H20064 PREFILL CUDA_EVENT follow-up | 72 | 66 | 1 |
| H20064 PREFILL KERNEL_ONLY | 72 | 69 | 0 |
| H20064 original DECODE KERNEL_ONLY | 11520 | 11095 | 2 |

The additional source-key losses occur only in already incomplete original input/mode groups:261 groups for H20032 and12 for H20064. The previously complete3348/2668 groups lose no source-key availability. This is a key-availability statement, not recomputed support or timing validation. The first task-only impact calculation omitted role and incorrectly transferred a PREFILL exclusion to DECODE; `frame_impact02` includes role and supersedes that diagnostic. Both records remain on file.

Current width64 measurement is independent and continues unchanged. Its eventual replacement must receive the same whole-frame assessment; the original H20064 width64 rows must be removed in full when a new compatible generation is selected. This preparation does not approve that selection before native quality and independent review.

## Export and validation plan

1. Independent review checks the production consumer contract, unchanged source identities, held-out isolation and the finite whole-frame selection above.
2. Stream retained raw records into new per-role/per-method CSVs. Standard `.csv.gz` compression may be used if the existing pandas consumer is directly verified; no custom reader is needed. Preserve immutable original generations and record source paths plus exact retained physical-cell identities.
3. Validate the exported physical cells, every applicable operator's original quality verdict, full typed/source metadata and training-input ownership. Reuse unchanged operator models only when the existing cache key and selected training observations match exactly. Changed source subsets require the normal trainer and fresh numerical/support evidence; original analyzer results cannot be relabeled as the exported tables' results.
4. Keep independent source96/PREFILL/L2 gaps explicit. Complete compatible inputs, actual position-priced schedule support and routing review remain prerequisites for clean G/E.

This plan concerns MoE input assembly only. It does not reopen native variance experiments, publish prices, switch routing, or establish E2E accuracy. D31.10 remains unchanged.

## Preparation evidence

`/data/ycfeng/tmp/d31_h20064_width64_20261031_01/check_frame_admission01.py`, `frame_admission02.json`, `check_frame_impact02.py`, and `h200_{32,64}_frame_impact02.json`. Commands: `ulimit -Sv 31457280`, then each script through `timeout 60s python3 -B`. Both complete with exit0. Output and source review remain preparation for the actual exporter.

## Fresh models and unchanged evaluation observations

The five exported inputs now pass the actual production CSV and physical-scope consumers (`a40ea13f`). Whole-frame filtering additionally removes276 previously qualified operator observations across these five files:1/4/265/1/5 respectively in the table's order. This is expected conservative filtering; it cannot justify relabeling the old models as new.

Use the existing `ExecutionTimePredictionModelManager._train_single_model` for each exported partition with the same config, measurement family, role, source identity, features and selected layer contract. Read the qualified training file with the existing Step5 loader's `float_precision="round_trip"` semantics, then use the existing binding and feature selection. The default CSV parsing already verified in the export step checks enumeration/physical-contract compatibility; it does not establish equality with production training's float parsing. Preserve the input file and all failures. The normal manager may reuse a previous cache entry only when its full existing cache key and selected measurement identity match. Keep a separate output cache; never overwrite or write through links into original results. If no exact cache match exists, fit the new input normally. Do not alter cache-key semantics to avoid fitting.

Evaluate the resulting models on the original heldout physical observations, without a new native measurement. The original `heldout_predictions.csv` retains the actual median, kernel count and observation-quality verdict for every physical cell. Its original frozen heldout input JSON retains per-source physical/live rows, routing positions, gating context and gathered width. These two inputs determine the numerical features, but do not establish complete measurement provenance. Also require the original `summary.json.partitions[*].measurement_identity`, whose analyzer checked original training/heldout equality, and the original selected-layer cache identity. Uniquely associate generation/case/role, method, operator, layer group, width, native binding and gating context. Compare the complete old measurement identity and selected layer contract with the new training context/model. A missing or conflicting identity retains an explicitly unpaired result; never derive the old observation's provenance from the new model. H20064 DECODE later binds each original/new partition to its own generation's heldout; old width64 actual values cannot be paired with the new generation.

Bind each old observation key to exactly one frozen heldout input and physical scope, reconstruct features with existing source-count/curve-feature functions, and call the existing model support plus `query_model` policy. Preserve every original evaluation row, including CV-rejected observations and missing new training partitions, as explicit results. Never drop an unmatched row, turn an old predicted value into an actual value, or grant old model support to a new model. Preserve old actual/CV values by round-trip parsing and retain their original CSV fields. These are reused original quality verdicts, not a new sample-quality audit.

The evaluation artifact must retain each old actual value and original observation-quality verdict exactly, record fresh duration/kernel predictions and absolute/relative errors, distinguish exact features/ordered counts from estimates, and record any unsupported domain or missing model. A missing source context in an exported PREFILL input remains an unsupported heldout result; the five-partition H20032 KERNEL_ONLY file must not be described as seven fitted partitions. Compare keys and counts against the immutable original heldout report. The raw heldout CSV remains on its original cloud path; no duplicate local restoration is necessary for this compact evaluation if independent review confirms the reconstruction covers every required feature and source binding.

This next numerical step does not rerun the original fits, change a threshold, admit missing source keys or establish actual position-priced workload support. Review this concrete reconstruction and cache policy before running the new fits. H20064 DECODE follows only after its complete qualified width replacement is assembled and checked; the current original width64 fit/support/review remains independent and unchanged.

Independent Codex/Dirac review identifies the two requirements incorporated above: complete old measurement/layer identity and production round-trip training parsing. Its compact CSV/JSON audit checks84/42/756/168/84 original evaluation rows across the five inputs,1134 total including60 quality-rejected rows, with no duplicate keys or frozen-input/lane/rank mismatch. All1134 remain in the new evaluation inventory. Detailed review: `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/model_evaluation_design_review01.md`.

## H20064 DECODE assembly and generation-specific evaluation

The new width64 numerical review is complete. The prepared assembly selects42 original non-width64 partitions and all7 new width64 partitions. Whole-frame admission retains9061 original plus2370 new physical frames,11431 total,12819 operator observations. It removes all2160 old width64 physical frames before selecting the new generation. The manifest at `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h20064_decode_preparation01/manifest.json` binds each selected partition to its source summary, full measurement identity, selected-layer identity, original cache, frozen heldout inputs and original heldout rows. Those selected partitions define1176 evaluation rows; all old width64 actuals are excluded from this selected generation. The original report and every quality rejection remain preserved separately.

The existing qualified-model runner needs this manifest only to resolve the original context of each partition. Keep a partition-to-origin mapping; each origin supplies its original analysis directory, full identity, heldout inputs and exact old actual/quality rows. Read the combined qualified training CSV once with production round-trip parsing, use the same shared-manager fitting loop, and resolve old identity/cache plus heldout features from the selected partition's origin. Seed copied caches from the two immutable source directories and let unchanged full cache keys decide reuse. A new duration/kernel prediction must match the selected partition's source identity and selected layer contract. Do not substitute one generation's actual, input geometry or support when the other origin is unavailable. Preserve every selected1176 row with explicit unpaired/unavailable/rejected outcomes as appropriate.

For single-generation receipts, this same origin mapping has one origin and leaves the validated five-input behavior unchanged. Before any H20064 new fit, verify the actual combined CSV consumer and its49 complete identities against the manifest, review this small origin-binding extension, check every selected heldout binding and reproduce the saved original predictions for those selected rows without refitting. Then evaluate new qualified models on exactly that inventory. This is input/numerical evidence; actual position-priced support and clean G/E remain subsequent steps. No new measurement, admission threshold or core schema is introduced.

# D31 Item 2b L2 missing-width input design — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Apply review F001/F002: identify CV-rejected measurements and require raw linear attribution plus a recorded discriminator before execution. |
| 2026-10-31 | Map the 28 completed trainer range failures to exact frozen observations and source frames; define three minimal, unexecuted producer calls and the PREFILL diagnostic boundary. |

## Decision and scope

The gaps lack qualified operator observations. Their original inputs are **previously measured, CV-rejected observations**, so the shapes were already measured. Every one of the 28 runtime range failures has exactly one original frozen L2 observation, with 20 samples and exclusion reason `cv` only. Their CVs range from **5.053532% to 142.686849%**, above the unchanged 5% admission limit. They remain rejected. The failure lists and fitted ranges are reused from the completed trainer sidecar; no fitting, query, cache, fidelity, full stage verification, GPU, platform, or cloud operation is repeated here.

Use these exact input subsets if the main agent later decides to collect the missing observations: **PREFILL CUDA_EVENT [1]; PREFILL KERNEL_ONLY [1]; DECODE KERNEL_ONLY [1,2,4,8,40,48]**. Two role packages contain three native producer invocations. The unchanged writer projects **16 physical CSV rows and 96 operator observations**, of which 28 are targets, eight are incidental embeddings, and 60 are other incidental non-embedding observations. This is an input design, not a causal fix, a prepared stage, an execution authorization, or an admission verdict.

Review F001/F002 is applied: **raw linear evidence -> bounded timing attribution -> a recorded discriminator and measurement decision** precedes staging or execution of all three invocations. Faraday owns the raw linear evidence slice in `test_report_2026-10-31_item2b_l2_source_variance.md`. Neither the gating diagnostic nor the qualifying H20064 active source baselines releases the L2 calls. If the original traces cannot distinguish a cause, record that limit; unchanged reruns to seek a passing CV remain withheld. The exact 28 locators and three input subsets stay unchanged.

The old trainer task is complete as a bounded consumption check: 101 observed-family candidates consumed; 33 duration and 22 count fits; 55 isolated cache hits; 104/144 existing queries accepted (90 exact, 14 interpolation). The remaining 40 points are these 28 non-embedding range gaps plus 12 optional embedding gaps. Its report is `test_report_2026-10-31_item2b_l2_trainer_consumption.md`. Full manager initialization, numerical interpolation accuracy, future position-schedule coverage and price publication remain unqualified. The 68 unused DECODE CUDA_EVENT candidates stay deferred.

## Exact original observations

The join is `(role, method, operator, num_tokens)` against the frozen `l2_candidates01/observations.json`, followed by the ledger's actual `row_index` into the original CSV. All 28 joins are unique. Both CSV data-row indices and frozen ledger array indices below are **zero-based**. The ledger has no separate observation-ID field: the exact locator is `(run_id, method, row_index, operator)`, preserved in `gap_rows.json`; these indices are not inferred from sorted widths.

PREFILL run ID: `item2b_l2_linear_prefill_20261030_01`; DECODE run ID: `item2b_l2_linear_decode_20261030_01`. Each method has its own CSV. The 28 observations occupy 14 method-specific physical rows. All 22 target KERNEL_ONLY observations have original per-call kernel count 1. CUDA_EVENT rows retain their original absence of kernel counts.

| Role / method | Operator | Width | Original CSV row | Frozen ledger index | Median ms | CV % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PREFILL / CUDA_EVENT | `mlp_act` | 1 | 3 | 18 | 0.00518400012515 | 142.686849 |
| PREFILL / CUDA_EVENT | `mlp_down_proj` | 1 | 3 | 19 | 0.0224000001326 | 46.873844 |
| PREFILL / CUDA_EVENT | `share_expert_act` | 1 | 3 | 21 | 0.0574559997767 | 12.473169 |
| PREFILL / CUDA_EVENT | `share_expert_down_proj` | 1 | 3 | 22 | 0.0285279992968 | 6.728855 |
| PREFILL / CUDA_EVENT | `share_expert_up_proj` | 1 | 3 | 23 | 0.0310559999198 | 7.181453 |
| PREFILL / CUDA_EVENT | `step5_ffn_merge` | 1 | 1 | 11 | 0.0474079996347 | 6.837143 |
| PREFILL / KERNEL_ONLY | `input_layernorm` | 1 | 1 | 33 | 0.002016 | 11.814695 |
| PREFILL / KERNEL_ONLY | `mlp_act` | 1 | 3 | 42 | 0.001056 | 5.917089 |
| PREFILL / KERNEL_ONLY | `post_attention_layernorm` | 1 | 1 | 34 | 0.001744 | 6.431411 |
| PREFILL / KERNEL_ONLY | `share_expert_act` | 1 | 3 | 45 | 0.0009285 | 6.161096 |
| PREFILL / KERNEL_ONLY | `step5_ffn_merge` | 1 | 1 | 35 | 0.001152 | 6.047273 |
| DECODE / KERNEL_ONLY | `final_residual` | 1 | 8 | 205 | 0.001152 | 6.532123 |
| DECODE / KERNEL_ONLY | `final_residual` | 2 | 7 | 199 | 0.001184 | 18.178474 |
| DECODE / KERNEL_ONLY | `final_residual` | 40 | 1 | 163 | 0.0016 | 6.371559 |
| DECODE / KERNEL_ONLY | `final_residual` | 48 | 0 | 157 | 0.001664 | 5.055879 |
| DECODE / KERNEL_ONLY | `input_cast` | 1 | 8 | 206 | 0.002496 | 6.719952 |
| DECODE / KERNEL_ONLY | `input_layernorm` | 1 | 8 | 207 | 0.0019515 | 6.360331 |
| DECODE / KERNEL_ONLY | `input_layernorm` | 2 | 7 | 201 | 0.001936 | 7.040919 |
| DECODE / KERNEL_ONLY | `input_layernorm` | 4 | 6 | 195 | 0.00192 | 10.590856 |
| DECODE / KERNEL_ONLY | `input_layernorm` | 8 | 5 | 189 | 0.001968 | 6.651853 |
| DECODE / KERNEL_ONLY | `post_attention_layernorm` | 1 | 8 | 208 | 0.001728 | 5.053532 |
| DECODE / KERNEL_ONLY | `post_attention_layernorm` | 2 | 7 | 202 | 0.0017755 | 7.254785 |
| DECODE / KERNEL_ONLY | `post_attention_layernorm` | 4 | 6 | 196 | 0.001744 | 15.556428 |
| DECODE / KERNEL_ONLY | `post_attention_layernorm` | 8 | 5 | 190 | 0.0017755 | 5.719082 |
| DECODE / KERNEL_ONLY | `share_expert_act` | 1 | 17 | 261 | 0.00096 | 6.057285 |
| DECODE / KERNEL_ONLY | `share_expert_act` | 2 | 16 | 255 | 0.0009285 | 5.517366 |
| DECODE / KERNEL_ONLY | `share_expert_act` | 4 | 15 | 249 | 0.000992 | 5.971487 |
| DECODE / KERNEL_ONLY | `share_expert_act` | 48 | 9 | 213 | 0.001152 | 5.477341 |

`evidence/d31_item2b_l2_missing_widths_20261031/gap_rows.json` retains each full previous failure, fitted-width list, original collection receipt with local/cloud path/hash/bytes, complete original min/max/mean/median/std/count/kernel_count strings, frozen CV/reason, exact typed operator contract and source-frame references. `gap_rows.csv` provides a compact integration table. `row_identities.json` preserves the complete non-statistic row identity, referencing exact native-facts and quantization-signature fields stored once per distinct value. The three original CSVs used by this mapping match their frozen collection receipts; candidate data are only read through their frozen ledger and are not changed.

## Source frames and retained sample limits

`source_frame_witnesses.json` preserves the original H20032/H20064 source02 input ID, input index, source lane, physical/live rows, query/context intervals, gathered width, graph mode, first matching forward/JSONL index, source batch ID and request IDs. It records first witnesses for dummy, active padded and active unpadded states where observed, with occurrence counts. These are **original balanced-schedule demand witnesses**. The linear producer takes scalar token widths and generates its own tensors; its CSV rows are not bound to a particular MoE input ID or signed source-frame content. Do not present the demand join as replay provenance.

| Family / widths | H20032 source witness | H20064 source witness |
| --- | --- | --- |
| P CUDA_EVENT 1 | `h200_32_prefill_00000`, lane 1, physical/live 1/0, NONE; 128 lane occurrences | `h200_64_prefill_00000`, lane 1, 1/0, NONE; 384 occurrences |
| P KERNEL_ONLY 1 | `h200_32_prefill_00001`, lane 0, 1/0, FULL; 2,496 occurrences | `h200_64_prefill_00001`, lane 0, 1/0, FULL; 3,584 occurrences |
| D KERNEL_ONLY 1,2,4,8 | Original FULL frames, including dummy width 1 and active/padded states; exact IDs and intervals in JSON | Same width demand observed; exact witnesses in JSON |
| D KERNEL_ONLY 40 | `h200_32_decode_00803`, lane 0, 40/33, PIECEWISE; 56 occurrences; active-unpadded witness also retained | Not observed in original source02 |
| D KERNEL_ONLY 48 | `h200_32_decode_01348`, lane 0, 48/41, PIECEWISE; 132 occurrences | Not observed in original source02 |

Twenty-five target points have same-width demand in both original inventories. The three H20032-only points are `final_residual` 40/48 and `share_expert_act` 48. The source graph label is retained separately from the reviewed outside-attention FFN family. In particular, D PIECEWISE width40/48 remains KERNEL_ONLY as recorded by the completed coverage/admission evidence. Converting an attention graph label directly into a linear measurement family would lose those witnesses. Source02 is the earlier balanced schedule; this design does not establish demand on a future canonical position-priced schedule.

Original **linear CUDA_EVENT sample arrays were not persisted**. The CSV retains their summaries, so an original event outlier cannot be located or reconstructed. KERNEL_ONLY samples are derived by the unchanged RecordFunctionTracer from correlated CUDA kernels, but the exact local collection records retain only CSVs, not a linear trace-to-row index, trace hashes or trace members. Both exact local linear `profiler_traces` directories are absent. The predicted personal-cloud trace directories are recorded for recovery context; no remote existence, members or trace binding is claimed. No raw linear samples were recovered or synthesized.

`related_gating_trace_evidence.json` retains six matching original MoE gating records, including their per-call arrays and exact trace restoration references, from existing `source_timing01.json`. Those arrays belong to gating calls. They cannot substitute for any of the 28 original linear observations or for the unpersisted event samples.

## Current PREFILL source-timing diagnostic coverage

The current review closes F001 on **stage02**, with script SHA-256 `2524dd4623a3b8a7482996678674734cff8e7558eb9f8438cedc10083c3dcce9` and manifest SHA-256 `e0d8f2f0f52e2eb1fbd03b847205ca24d874bd83c2dd760df525f5c2d2f9e498`. Its corrected inference context is accepted as the existing review result; compilation, full hash checks, dry runs and platform state are not replayed. The prior stage01 open finding is historical. `source_timing_review_snapshot.txt` and `diagnostic_coverage.json` record the snapshot used here.

| Dependency | Existing diagnostic or prepared MoE follow-up | What remains for L2 |
| --- | --- | --- |
| Source-local gating linear/top-k | Diagnostic executes only native `SigmoidBiasGatingNetwork` scopes `moe_gating_linear` and `moe_gating_routing_topk`, group 88–90. H20032 CE and KO cases share the relevant 1/0 source geometry; H20064 CE case is 6128/6128. | Relevant gating timer evidence, with no direct measurement of any linear gap. Width/group/method limits remain. |
| Shared expert up/activation/down | No `ShareExpertMLP` in the diagnostic callable. Prepared MoE follow-ups likewise do not invoke the linear shared-expert branch or write `share_expert_*` metrics. | P CE all three width1 scopes, P KO activation1, and D KO activation1/2/4/48 remain unresolved. |
| Native dense activation/down, norms, cast, residual and merge | Not invoked by the gating diagnostic. | All other mapped L2 points remain unresolved. |
| Source preparation and gathered routed experts | Prepared MoE follow-ups run source preparation and native inclusive gathered experts. The diagnostic itself runs neither. | These are different physical scopes and cannot supply shared-expert or merge prices. |

The diagnostic calls `_run_gating_with_runtime_context` in `standalone_legacy`, which skips the optional generic prefill-hot prefix. That optional prefix is generic matmul/SiLU work and would still not establish native Step shared-expert measurements. The diagnostic uses two warmups and 20 active samples with its existing paired profiler/event experiment. The linear wrapper instead uses its original GPTModel context and its own repeat/timer sequence. A positive event intervention result therefore supports the measured gating case only; it does not qualify the linear CV failures or identify their cause. No currently known diagnostic covers all relevant shared/gating dependencies for closing these 28 gaps.

## Concrete minimal inputs through unchanged owners

`minimal_input_design.json` contains the complete **unexecuted** argument arrays, proposed generation/stage/cloud paths, pinned source/image/model config and receipt inputs, projected rows, and the exact target original locators for each call.

| Role / producer method | Token list | Physical rows | Native operator observations | Target gaps |
| --- | --- | ---: | ---: | ---: |
| PREFILL / `cuda_event` | [1] | 2 | 12 | 6 |
| PREFILL / `record_function` | [1] | 2 | 12 | 5 |
| DECODE / `record_function` | [1,2,4,8,40,48] | 12 | 72 | 17 |
| Total | Three invocations | 16 | 96 | 28 |

Each selected width naturally writes one TP1 replicated row (embedding, cast, norms, residual, merge) and one TP8 dense/shared row. Preserve dense effective width **13824**, shared effective width **1536**, hidden width **4096**, native Step FP32 normalization/merge contracts and source BF16 input precision. The exact 28 typed contracts are retained; selected estimator precision must continue to come from the unchanged selector. Actual row graph metadata remains the producer's `eager`; source graph labels are separate witnesses.

Use the existing composition from `/data/ycfeng/tmp/d31_l2_linear_20261030_01/build_stage.py`: role-specific plan `linear_tokens` -> `frontier.profiling.step5.job.describe_p0_profiles` -> filter existing `producer_commands` to family `linear` and the methods above -> `frontier.profiling.common.step5_job.describe_job` / `stage_package`. Native argument construction remains `frontier.profiling.linear_op.step5_job.profile_arguments`; no per-operator skip flag exists in the inspected CLI. The original builder emits both methods; the DECODE command selection here retains only `record_function`. The worker calls the unchanged `tests/integration/step5_profiling/run_on_worker.sh` for each selected array and retains separate existing method logs. No builder, producer, timer or core source is edited, and none of these owners is invoked by this design sidecar.

Retain the original source checkout `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`, commit `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`, original native image/installed-source/derivation receipts, model-config SHA-256 `e535c5c9e6385e5c39d55daf346fc0b42dd93496bf5e540ea442168b2524bb63`, and offline site `/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site`. Proposed output generations are `item2b_l2_missing_prefill_20261031_01` and `item2b_l2_missing_decode_20261031_01`. Proposed local stages are under `/data/ycfeng/tmp/d31_l2_missing_widths_20261031_01`; their durable output roots are solely `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/<generation>`. No proposed directory or remote output is created here.

This width set is minimal for directly collecting every mapped missing exact shape with the existing writer. D [1,48] alone would only extend some fitted ranges and leave several original failed widths to unqualified interpolation; it would not supply the 28 requested exact observations. P6128 and D16/24/32 are not added. The 14 prior accepted interpolations are not promoted to new missing-input requirements. Incidental operator outputs at selected widths are unavoidable with the unchanged producer and do not justify more shapes or follow-up loops. Embedding remains optional and excluded under its existing mixed outer/internal-sample rule.

## Qualification and stop conditions

1. Any later collection must use the same native operator boundaries and per-repeat L2 ordering. `LinearOpWrapper.profile` enters inference mode; CUDA_EVENT uses three warmup forwards and 20 active forwards, each with one internal repeat. KERNEL_ONLY performs its original untraced 20-repeat priming forward, then one traced 20-repeat forward. GPTModel evicts before every internal embedding/block repeat; it does not independently evict before every operator. Do not replace the context with an isolated operator loop or a different cache regime.
2. Retain all original summaries and failures. Admit a target only when its actual unchanged statistics are finite/ordered/positive with 20 samples and CV <=5%; KERNEL_ONLY additionally needs its actual positive integral per-call kernel count. Independent median agreement remains diagnostic. No threshold relaxation, rejected-tail insertion, cross-method borrowing, sample trimming or blanket retry is proposed. Persistent CV failures remain concrete unresolved inputs.
3. Preserve actual role/method, BF16 source precision, quantization signature, runtime stack signature, evidence kind and typed/cache selection. The generic linear selector checks these source identities and resolves operator precision; source/native receipts must also remain honest. A new profile generation changes native shared facts and runtime fingerprint. Keep those new values rather than copying an old fingerprint. Any later compatible-input integration must use unchanged selection rules and a new isolated cache namespace; this design does not claim compatibility or rebuild caches. The old merged04 base has a different runtime stack signature and remains excluded.
4. The PREFILL gating diagnostic's result cannot release shared/dense/norm/merge failures. Raw linear evidence and bounded attribution must identify a recorded discriminator and measurement decision before all three proposed invocations. The main agent records that decision using Faraday's exact original-trace result; an unresolved cause does not release unchanged retries. This sidecar ends with the input design. Staging, native measurement, later compatible integration and consumed-shape readiness remain future work; no prices or routing are switched.

## Execution evidence and disposition

Mapping environment: `/data/ycfeng/envs/frontier-py310/bin/python`, Python **3.10.6**, local zsh, 30 GiB virtual-memory limit and 60-second timeout. Repository HEAD during the mapping: `05e85a987b0b9ec4d27c12f803b760f60daf9193`; main-session commits are read-only observations.

Exact successful command from the repository root:

```sh
ulimit -Sv 31457280
timeout 60s /data/ycfeng/envs/frontier-py310/bin/python -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_missing_widths_20261031/map_frozen_gaps.py > task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_missing_widths_20261031/mapping_attempt02_stdout.json 2> task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_missing_widths_20261031/mapping_attempt02_stderr.txt
```

Attempt02 exits 0 with empty stderr. It reads exact frozen inputs and writes this evidence projection, not a trainer/profiling test. The first mapping attempt incorrectly used source graph labels to select D modality and failed on the missing width40/48 witnesses; its original script and complete AssertionError are retained as `mapping_attempt01.py` and `mapping_stderr.txt`. The completed review/source-width inventory supplies D KERNEL_ONLY family membership; the correction preserves PIECEWISE frames without replaying runtime queries. A preliminary CSV read also hit the standard-library 131072-character field limit; the reader was bounded to 16 MiB per field for the original large native metadata. This was a read-configuration correction, not a data rewrite.

`input_index.json` records exact paths/hashes/bytes of the narrow mapping inputs and inspected source excerpts. `mapping_summary.json`, `diagnostic_coverage.json`, `minimal_input_design.json`, and the evidence index make the result independently reviewable. The only new durable paths are this design and `evidence/d31_item2b_l2_missing_widths_20261031/`. Active direct collection, original inventories, raw/candidate CSVs, stages, caches and main records remain preserved; no Git staging/commit occurred.

**Disposition: exact frozen mapping and minimal input design complete; numerical qualification gaps remain open.**

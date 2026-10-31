# D31 Item 2b L2 trainer consumption — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Validate actual unchanged linear-family training and isolated cache reuse; record every frozen candidate disposition and fail-closed queries at the observed source widths. |

## Result

**Minimal actual trainer consumption: PASS.** All **101** frozen candidates in the currently observed families are consumed, with **zero additional drops**. The remaining **68 DECODE CUDA_EVENT** candidates stay deferred under `review_2026-10-31_item2b_l2_admission.md`. No additional admission review or GPU measurement is repeated.

The unchanged manager trains **33 duration models and 22 paired kernel-count models**. Every initial fit is a cache miss in a new task-owned cache. A subsequent unchanged training call reconstructs the model/count pairs from **55/55 cache hits**, retaining identical model hashes and cache-file checksums. No minimal manager or invoked-family initialization fails.

**Observed-width readiness remains incomplete.** Actual Step operator queries accept **104/144** requested operator/width points: **90 exact lookups and 14 estimates within the measured range**. They reject **40** points: **28 non-embedding points outside the fitted range**, plus **12 optional embedding points** with no admitted model. Embedding is required only if the proposed path consumes its standalone metric. Excluding embedding, readiness is **104/132** points. Successful estimates establish runtime acceptance, not numerical accuracy.

Price publication and routing switching remain disabled. No core code is edited, generic tests or full-fidelity runs are executed, or GPU/platform operations are performed. Raw/candidate bytes and existing predictor options are preserved. Only the requested report/evidence and the new scratch directory are written; no shared task document is edited, staged, or committed.

## Scope and execution

Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Source inspection began from the reported native collection checkpoint `f289486047c14a7ab264cae508d6250855abf374`; concurrent main-thread work reached `07002fd2cbfc6f665da8461d03cf5987aea961db` at evidence retention. Exact trainer-source SHA-256 values before and after each invocation are in the preservation records; all match.

Inputs: `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/l2_candidates01`. The existing admission review, `step5_operator_training_rows`, and its `observed_source_widths.json` are reused. The latter describes the original observed source schedule, not a future position-priced schedule or complete later H20064 demand.

Scratch: `/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01`. Each family has a separate cache below its own `PREFILL_CUDA_EVENT`, `PREFILL_KERNEL_ONLY`, or `DECODE_KERNEL_ONLY` directory. Total fitted-cache size is **10,819,909 bytes**. Models remain in scratch; durable evidence contains their exact paths, hashes, identities, and consumption records.

Python: `/data/ycfeng/envs/frontier-py310/bin/python`, **3.10.6**. Observed packages: pandas **2.3.3**, NumPy **2.2.6**, scikit-learn **1.7.2**, SciPy **1.15.3**. Every memory-heavy command uses `ulimit -Sv 31457280` and `timeout 60s`; BLAS/OpenMP/MKL threads and training jobs are one, bytecode writes are disabled, and temporary files use the new scratch directory.

For the authorized minimal CPU fit, the existing RandomForest configuration selects one existing parameter combination: `num_estimators=[250]`, `max_depth=[8]`, `min_samples_split=[2]`, `k_fold_cv_splits=2`, `num_training_job_threads=1`, `enable_dummy_mode=False`. This is not the complete default grid or a production model selection. The unchanged single-row branch directly fits its default estimator, whose observed `n_estimators` is 100; multi-row fits use the declared 250-estimator grid combination. Both behaviors are recorded in the actual estimator parameters.

`consume_l2.py` uses an empty `ExecutionTimePredictionModelManager` to isolate the existing training APIs without invoking full construction or bundle publication. Its input-normalization/stage family and mixed-layer dense-MLP calls are unchanged. Shared expert operations use the existing shared-up typed loader and `_train_single_model`, preserving its frame reuse. Post-attention norm and merge use the existing TP1 loader and fit. This exercises the linear slice without starting unrelated MoE/attention training. Read-only `sys.setprofile` observes the actual `_fit_single_model` return, filtered dataframe indices, target, features, precision, and model identity; no implementation is replaced.

The replica remains Step-5-Preview/H200, attention TP8/DP2, MoE TP1/EP16. Replicated norm/stage/merge profiles retain TP1, while dense/shared profiles retain TP8 and effective widths **13824/1536**. Source measurement types, input precision, quantization, runtime signatures, role contexts, and selected typed cache identities remain intact.

## Actual consumption and cache verification

| Observed role/method | Frozen observations | Actually consumed | Additional drops | Duration fits | Count fits | Sum of measured API-call time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PREFILL CUDA_EVENT | 16 | 16 | 0 | 11 | 0 | 13.39 s |
| PREFILL KERNEL_ONLY | 17 | 17 | 0 | 11 | 11 | 30.10 s |
| DECODE KERNEL_ONLY | 68 | 68 | 0 | 11 | 11 | 47.82 s |
| Total observed families | 101 | 101 | 0 | 33 | 22 | — |
| DECODE CUDA_EVENT, deferred | 68 | Not invoked | Not classified as dropped | 0 | 0 | — |

Each selected observation matches the frozen ledger's exact original row index and token width. Duration/count row sets, exact feature keys, measurement identities, and selected typed identities agree for every KERNEL_ONLY operator. Persisted models retain the fit's exact lookup, identity, and model hash. The cache-reuse calls all hit the same files without rewriting them; runtime Step queries also validate the paired identities.

Full errors and output are retained. Both KERNEL_ONLY trainer commands and the cache/query command exit 0. The PREFILL CUDA_EVENT trainer reaches its normal final summary with all calls passing and empty stderr; its subsequent shell wrapper exits 1 because `status=$?` tries to assign zsh's read-only `status` variable. Its Python exit code was not captured. The exact wrapper error is retained separately; no training rerun is used to erase it.

`accepted_observation_dispositions.json` covers all **169** candidates. Family `observations.json` and `fits.json` identify each consumed observation and its duration/count models. `fit_index.json` provides a compact join. All **95** original exclusions remain excluded in the unchanged candidate; no rejected observation is reintroduced.

## Existing base rows and sparse inputs

The existing admitted base named by merged04 predictor options is inspected at `/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/linear_op{,_kernel_only}.csv`. Model profile, measurement type, input precision, quantization signature, and evidence kind agree, but **`runtime_stack_signature` differs**. An actual unchanged `step5_operator_training_rows` call combining a matching base norm observation and a retained L2 norm observation fails with:

```text
ValueError: Step input_layernorm mixes incompatible source identity runtime_stack_signature
```

All three full tracebacks and comparison fingerprints are retained as `base_compatibility_error.txt` and `base_compatibility.json` in the family evidence. **Zero base rows enter these fits.** The native single-row branch permits the sparse candidate to train, so extra rows are not necessary for fitting. The inspected base cannot fill missing widths while preserving exact identity; no relabeling, cross-method borrowing, rejected-tail insertion, or fallback is performed.

## Actual observed source-width queries

`query_l2.py` reuses the existing `CurveCoveragePredictor` lightweight construction and calls the unchanged `_predict_step5_ffn_operator` at the inventory's actual source widths. It binds the appropriate dense/routed/stage layer and selects models through the real precision/typed registry. The existing kernel-gap input from merged04 options is read for the KERNEL_ONLY prerequisite; no gap or price is changed. These are isolated operator queries, not full layer/stage execution.

| Role/method | Required widths | Operator/width queries | Accepted | Exact | Estimated | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PREFILL CUDA_EVENT | 1, 6128 | 24 | 16 | 16 | 0 | 8 |
| PREFILL KERNEL_ONLY | 1 | 12 | 6 | 6 | 0 | 6 |
| DECODE KERNEL_ONLY | 1, 2, 4, 8, 16, 24, 32, 40, 48 | 108 | 82 | 68 | 14 | 26 |
| Total | Original observed widths | 144 | 104 | 90 | 14 | 40 |

The exact count is lower than the consumption count because some retained PREFILL KERNEL_ONLY observations at 6128 tokens are outside that family's recorded current width demand. All accepted KERNEL_ONLY queries return positive integral counts. All rejection tracebacks are preserved. The following are **actual runtime range rejections**, not a list of every missing exact measurement:

| Operator | PREFILL CUDA_EVENT rejected widths | PREFILL KERNEL_ONLY rejected widths | DECODE KERNEL_ONLY rejected widths |
| --- | --- | --- | --- |
| `input_cast` | None | None | 1 |
| `final_residual` | None | None | 1, 2, 40, 48 |
| `input_layernorm` | None | 1 | 1, 2, 4, 8 |
| `post_attention_layernorm` | None | 1 | 1, 2, 4, 8 |
| `mlp_act` | 1 | 1 | None |
| `mlp_down_proj` | 1 | None | None |
| `share_expert_up_proj` | 1 | None | None |
| `share_expert_down_proj` | 1 | None | None |
| `share_expert_act` | 1 | 1 | 1, 2, 4, 48 |
| `step5_ffn_merge` | 1 | 1 | None |

`mlp_up_proj` has no rejected observed point. Optional `emb` is unavailable at both PREFILL CUDA_EVENT widths, PREFILL KERNEL_ONLY width 1, and all nine DECODE KERNEL_ONLY widths.

The **14 estimated** DECODE KERNEL_ONLY points are: final residual 8/24; input cast 32; input norm 40; post-attention norm 40; dense activation 24/40; shared activation 16/24; and merge 4/8/16/24/32. They remain within the fitted bounds and use the unchanged estimator path. No held-out accuracy, independent prediction error, or numerical admission is established for them.

## Deliverables and qualification boundary

Durable evidence: `evidence/d31_item2b_l2_trainer_consumption_20261031/`.

- `integration_summary.json`: exact counts, environment, cache bytes, preservation, and execution limits.
- `accepted_observation_dispositions.json`, `fit_index.json`, and per-family `fits.json`: consumed/deferred observations and actual fit receipts.
- `queries.json`, `width_readiness.json`, and per-family `query_error_*.txt`: every width query, returned value, or full failure.
- `cache_replay.json`, `cache_replay_preservation.json`, and per-family `cache_receipts.json`: all 55 cache identities/checksums and unchanged reuse.
- `frozen_inputs_verification.json`, per-family `input_preservation.json`, and `query_input_preservation.json`: original/candidate, source, and option preservation.
- `commands.md`, exact scripts/stdout/stderr/errors, `command_outcomes.json`, `checkpoint.md`, and `evidence_index.json`: reproducible execution and the bounded completion audit.

The first final evidence audit found that `queries.json` had been omitted by the retention filename prefix. The exact completed scratch file was copied, the prefix was corrected, and the final audit passed without repeating training or queries. The full original audit traceback is retained as `final_verification_error_01.txt`.

The four original CSV hashes and four candidate hashes still equal their frozen receipts. Full manager initialization, optional embedding consumption, all observed-width coverage, future canonical position-schedule demand, numerical prediction accuracy, and production publication remain unqualified. Work stops at these concrete qualification gaps. No blanket L2 rerun or generalized tooling is started.

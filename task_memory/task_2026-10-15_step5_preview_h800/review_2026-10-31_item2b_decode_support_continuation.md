# Review of the Item 2b decode support continuation

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Identify the independent reviewer during main integration; no findings or execution limits changed. |
| 2026-10-31 | Reviewed the waiting CPU continuation, unchanged coverage CLI, native registry selection, and four existing PREFILL cache models. |

## Disposition

Reviewer: independent Codex subagent Faraday, using the inherited session model. Component and phase: D31 Item 2b post-collection model indexing and source-support continuation, before actual DECODE support evidence is available.

**No findings.** The selected complete generations can share one model index and manager without overwriting PREFILL/DECODE or measurement-method bindings. No script or core correction is requested.

This is a direct review of the specified continuation, not an executed support result. At the local observation on October 31, 2026, 05:19:42 UTC, PID 2504783 remained `WAITING_FOR_ORIGINAL_COLLECTOR`, with both cases pending. Neither original DECODE result directory yet contained `collection.json` or `analysis01/summary.json`. The reported native progress was not rechecked through the platform.

Only this report was written. No consumer, fit, query, coverage CLI, GPU control, promotion, publication, or Git staging/commit was performed by the reviewer.

## Reviewed sources

| Source | Reviewed version or relevant interface |
| --- | --- |
| `/data/ycfeng/tmp/d31_decode_support_20261031_01/continue_support02.py` | 8,715 bytes; SHA256 `e964833f4f472e46bf801650ca857ec65c7c3391ce947e95c76f339b8901845a` |
| `/data/ycfeng/tmp/d31_decode_support_20261031_01/moe_curve_coverage01.py` | 15,810 bytes; SHA256 `af0138d3923ab28a35e3741c694c6a56733a9aad2f20739ca9775d9dec343b49` |
| `/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_coverage.py` | Byte-for-byte equal to the copied CLI above. |
| Clean import root: `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7` | Actual manager, registry, role selector, operator binding, support validation, and workload command modules. |

Under that clean import root, relevant code is `frontier/execution_time_predictor/shared_prediction_model_manager.py:62` and `:171`; `prediction_model_registry.py:252`, `:341`, `:370`, `:515`, `:670`; `step5_moe_curves.py:22`; `step5_cost.py:76`; `moe_operator_curves.py:141`; and `tests/integration/step5_pd/frontier_workload.py:21`.

## Role, method, and width ownership

`continue_support02.py:33–40` selects exactly three complete analyses per case. H20064 PREFILL CUDA_EVENT comes entirely from `item2b_h20064_prefill_cuda_event_source_followup_20261031_01`; its original CUDA_EVENT generation is not included. PREFILL KERNEL_ONLY and DECODE KERNEL_ONLY come from their corresponding original generations. H20032 uses its original generations throughout.

The index at lines 82–95 retains fitted partitions and symlinks whole existing cache files under `<method>/cache/<operator>_<model_hash>.pkl`. It does not combine rows or edit model metadata. A repeated destination is accepted only after comparing the original file bytes by SHA256; different bytes fail the assertion instead of replacing the link.

The loader sets the active method before `_store_model_precision`. CUDA_EVENT and KERNEL_ONLY enter separate `device_event` and `kernel_only` registries. Native storage uses the composite key `(operator, (typed_layer_identity, precision, canonical_native_binding))`. The canonical binding retains native source provenance and selected metadata, including `prediction_cluster_type`, gathered width, and layer IDs. The role is present in the **cached measurement identity**, even though the partition's shorter `native_binding` field describes only the native context.

The registry can replace a model at an identical complete composite key. That general assignment does not collapse these P/D generations: their role and source bindings differ. Same operator names alone are insufficient to collide.

`_step5_native_expert_models` filters count-domain models by the requested role, layer group, typed identity, and precision. `input_queries` then requires exactly one gathered-width candidate. Paired source operators are resolved using that same native binding, precision, and typed identity. `_get_family_model` returns no model on a native mismatch and raises for ambiguity; it does not substitute a legacy model. Consequently, the combined index cannot make a missing D partition count as P support or borrow a P source operator for D.

## Admission and side effects

The original analysis uses only sample/CV-admitted training rows to fit each retained model (`moe_curve_analysis01.py:149–181`). The continuation skips every `fitted=False` partition. The inspected H20032 PREFILL KERNEL_ONLY `moe_gating_linear`, layers `88-90`, width 2 remains unfitted with zero admitted rows and the original error `No training observations pass sample/CV admission`. No alternative partition or generation is substituted for it.

The coverage manager is constructed with an empty cluster-config mapping. Its existing `all(empty)` dummy initialization skips both `_train_all_required_models` and `_publish_step5_model_bundles`; the copied predictor also bypasses normal predictor initialization and rejects estimator/grid-search construction. The reachable support path reads models and invokes their existing support validation. Source-local support requires exact physical/live keys; expert support retains the admitted ordered-count domain and empty-launch distinctions. In-memory metadata/membership updates do not write through the symlinks to original caches.

No reachable call in this continuation fits models, promotes heldout rows, writes profiling prices, switches mainline routing, or controls GPU jobs. Fresh outputs and temporary files are confined to the continuation's case directory. `SUPPORT_ANALYSIS_COMPLETE` denotes completion of the diagnostic: `domain_status` and role-separated missing counts remain explicit even when coverage is `INSUFFICIENT_EVIDENCE`. It is not a readiness or promotion verdict.

## Existing cache metadata

Four selected cache files were unpickled only to read metadata. No estimator prediction, support query, manager construction, or fit was invoked by the reviewer.

| Existing generation | Cache file under `analysis01/<method>/cache/` | Role / method / gathered width | Exact keys / expert-domain points |
| --- | --- | --- | --- |
| H20064 PREFILL source follow-up | `moe_grouped_gemm_072d8a8a.pkl` | prefill / CUDA_EVENT / 6131 | 3 / 3 |
| H20064 PREFILL source follow-up | `moe_gating_linear_b7e38ddd.pkl` | prefill / CUDA_EVENT / 6131 | 1 / source-local |
| Original H20064 PREFILL KERNEL_ONLY | `moe_grouped_gemm_189e86bd.pkl` | prefill / KERNEL_ONLY / 4 | 1 / 1 |
| Original H20032 PREFILL KERNEL_ONLY | `moe_grouped_gemm_347fe99e.pkl` | prefill / KERNEL_ONLY / 2 | 1 / 1 |

The follow-up root is `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/`. The original roots are `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_prefill_kernel_only_20261030_01/` and the corresponding `item2b_h20032_prefill_kernel_only_20261030_01/`.

All four had full cached measurement identities equal to their summary entries, matching native context and generation, nonempty typed identities, `operator_curves` coverage, and matching support owner hash/identity/width. Their attached duration/count models retained identical native bindings and the same method. All inspected models belong to layers `3-87`; the gating model is FP32 and the expert models are FP8. Their training input IDs are respectively `h200_64_prefill_00000` for both follow-up models, `h200_64_prefill_00001`, and `h200_32_prefill_00001`.

These narrow existing domains are a real qualification limit, not an index defect. This review does not establish complete runtime support or numerical accuracy. DECODE cache metadata was unavailable at the observation time and is not claimed verified.

## Command and import evidence

The waiting wrapper's observed cwd was the preview worktree; it imports only standard-library modules. The actual child command explicitly uses the clean root:

```text
timeout 7200s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_decode_support_20261031_01/moe_curve_coverage01.py --inventory-dir /data/ycfeng/tmp/d31_inventory_20261030/<case>_source02 --analysis-dir /data/ycfeng/tmp/d31_decode_support_20261031_01/<case>/model_index --cache-root /data/ycfeng/tmp/d31_decode_support_20261031_01/<case>/model_index --output-dir /data/ycfeng/tmp/d31_decode_support_20261031_01/<case>/support01
```

Its configured cwd and `PYTHONPATH` are `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`; `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1`, and OMP/OpenBLAS/MKL thread counts are 1. The reviewer checked imports with that same interpreter, cwd, and environment: registry, manager, `frontier_workload.__file__`, and `frontier_workload.REPO` all resolved to the clean root. Python was 3.10.6. This did not import or execute the coverage entry point.

All inspection commands used `ulimit -Sv 31457280` and `timeout 60s`. Reads were scoped to the specified scripts/interfaces, four PREFILL summaries, four selected cache files, the local waiting state, selected nonsecret process fields, and applicable task records. No raw traces or full-cache hash scan were read. The two script fingerprints identify the reviewed source versions only.

One metadata-reading expression incorrectly applied `json.loads` to an already normalized dictionary and raised `TypeError: the JSON object must be str, bytes or bytearray, not dict`. Using the dictionary returned by the existing normalizer completed the four metadata reads successfully. This was a reviewer expression error, not a consumer failure. An earlier read of an unfitted partition attempted to access its absent `measurement_identity` and raised `KeyError: 'measurement_identity'`; the consumer correctly skips such partitions before reading that field.

## Completion check

Requirements D31.5, D31.7, and D31.10 were reread: admission remains unchanged; no additional script qualification campaign or whole-step timing substitute was introduced. The scoped check-progress self-check found no mainline drift: the assigned review is complete, and observer work, original trace attribution, and fitting were not reopened. The next action remains with the main agent's existing continuation after original DECODE analysis completes, interpreting P/D support counts and `domain_status` separately. No extra consumer or generalized tooling is needed.

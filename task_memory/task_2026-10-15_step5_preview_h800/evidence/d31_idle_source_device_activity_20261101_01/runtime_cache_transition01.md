# D31.11 runtime cache transition `fb55acce` -> `604385e0` (seam note)

| Date | Change |
| --- | --- |
| 2026-11-01 | Actual four-pair/current-loader verification confirms code compatibility only under unchanged options; normal-init path changes invalidate all four sampled duration names. |
| 2026-11-01 | Primary verifies the existing clean604 runtime worktree, corrects the dirty-main recommendation and CPU execution label, and removes absolute hash-uniqueness claims. |
| 2026-11-01 | Created. Read-only code investigation of the KERNEL_ONLY operator_curves candidate cache under the Cause-A pricing transition; no fit, no data read, no platform action. |

Task ID: `D31.11-runtime-cache-transition01`. Scope: code only. Source repo
`/data/ycfeng/Frontier/.worktrees/step5-preview`, HEAD `94c340d0` (docs-only commit over
`083f1ac1`). `git diff 604385e0 HEAD -- frontier/ tests/` is empty and the whole tree of
`083f1ac1` equals `604385e0` (`13d6fbde27bdacec22cbb57be257336a4b3892a3`), so the runtime code
here is byte-identical to accepted clean `604385e0`. Baseline is `fb55acce` (Cause-B).

## 1. What the transition adds (facts)

- `frontier/execution_time_predictor/step5_moe_pricing.py:9-14` `step5_moe_role_bound` =
  count-domain coverage **or** (Step position context **and** `CUDA_EVENT`); `:17-22`
  `step5_moe_duration_statistic` returns `device_activity_median` only for
  `PREFILL` + `CUDA_EVENT` + `ep_agnostic` + `live_rows == 0`.
- `:24-46` `step5_moe_pricing_rows` materializes `time_stats.<op>.source_pricing_median`,
  extends features with `live_routing_token_count`, and returns identity keys
  `duration_statistic` / `source_duration_statistics` / `feature_columns`.
  `:29` short-circuits to `(frame, facts, {})` when every row resolves to `median`.
- Wiring: `step5.py:543-545` (pricing applied inside `step5_operator_training_rows`),
  `:556-561` (role metadata on the role-bound branch), `:580` (`identity.update(pricing_identity)`).
- Consumers: `sklearn_moe_execution_time_predictor.py:187-207` validates the declared
  statistic against the selected scope; `step5_moe_curves.py:36-43` filters cached points by
  role; `step5_moe_curves.py:158-161` and `moe_routing_workload.py:230-232` add
  `live_routing_token_count` to source-local queries.

## 2. Hash formation and warm validation (facts)

- `prediction_family_trainers.py:1769-1794`: when `operator_facts` is present (`measured_scope`,
  the MoE path), `hash_name = json.dumps([model_name, measurement_identity])`, so the **measured
  identity is inside the hash key**. `prediction_model_registry.py:128-176` computes
  `md5(config + hash_name + df.to_json() + profiling_precision + measurement_type + layer_contract)`;
  `:166` truncates to 8 hex chars. Cache file is `{model_name}_{model_hash}.pkl` (`:626`, `:638`).
- Warm hit `prediction_family_trainers.py:1796-1811` then calls
  `_validate_cached_measurement_identity` (`prediction_model_registry.py:756-768`), which raises on
  a marker mismatch. But an identity change also changes `hash_name`, hence the filename, so the
  normal failure mode of a changed identity is a **miss that refits** (`:1876-1941`). A filename
  hit still requires full marker validation. An 8-digit hash is not a mathematical guarantee
  against collisions or an incorrectly stored cache, so actual names and identities remain
  verification requirements.
- `_get_hash_relevant_config` (`:58-100`) excludes `num_training_job_threads`, so the `4`-thread
  flag in the init recipe does not move the key.
- Test evidence for the coupling: `tests/unit/test_step5_moe_device_pricing.py:172-201` trains the
  pre-transition context (`old`) and the priced context (`cold`) into one cache and asserts
  `old._frontier_model_hash != cold._frontier_model_hash` while the warm manager must not refit.

## 3. Answer for the `fb55acce` KERNEL_ONLY operator_curves cache

Facts that decide it:

- `tests/unit/test_step5_moe_device_pricing.py:135-146` parametrizes
  `(PREFILL, KERNEL_ONLY, source_local=True, live=0) -> "median"`, i.e. the pricing rule never
  fires for `KERNEL_ONLY` at any role, source class, or live-row value.
- Therefore `step5_moe_pricing.py:29` returns the frame unchanged: no `source_pricing_median`
  column, no `live_routing_token_count` feature, and `pricing_identity == {}` so
  `step5.py:580` adds nothing.
- `step5.py:556-561` is entered by the same predicate as before for `KERNEL_ONLY` (count-domain
  coverage only), and the added line is `moe_prediction_coverage(x).name`, which is idempotent
  because `row_metadata["moe_prediction_coverage"]` is already that name string
  (`moe_dataset_training.py:77-81`, `moe_load_imbalance.py:55-60`). Absent keys stay absent
  (`moe_prediction_coverage(None).name == "physical_point"` is only written on the role-bound
  branch, which `KERNEL_ONLY` does not take).
- `moe_dataset_training.py:436-441` and `prediction_family_trainers.py:1663-1667` rebind features
  and target from the bound facts; for `KERNEL_ONLY` those equal `facts["feature_columns"]` and
  `time_stats.<op>.median`, i.e. the previous values.

Verified correction: the `KERNEL_ONLY` code transition is inert for identity and selected
frame, but these are not the entire key. Analyzer `D31.11b-admission-cache-confirm02` executed
four actual duration/count pairs under clean604 with the original B options05. All hashes,
canonical identities, filenames and companion markers match; eight pkl SHA values remain
unchanged. All four current `load_case` calls accept the full126 partitions without fitting.

**Exact reuse also requires equal hash-relevant configuration and selected-frame content,
including row indices.** `_get_hash_relevant_config` includes both MoE input paths for every
model. Holding frame and identity fixed but substituting normal-init options02 changes all
four duration hashes: `54b8f54d→4680de73`, `4d3b7f4f→bf6aab29`,
`13d21183→be6307b8`, `58a20668→afb28c95`. The unconditional runtime warm-reuse claim
was incorrect. Freeze final combined options before checking names; changed names are normal
configuration misses, not KO pricing incompatibility. Use existing normal-init fitting, not
pkl renaming, hash overrides or replacement of protected old input paths.

Decisive evidence: `evidence/d31_11b_rebuild_20261101_01/admission_cache_confirm02/recommendation02.md`
and `result02.json`; actual verification7.480s, peak355MiB, estimator creation/fits/cache writes0.

Contrast, same code (why this is not a general licence to reuse `fb55acce` artefacts): a
`PREFILL` + `CUDA_EVENT` + `ep_agnostic` frame with idle rows gains a column and identity keys, so
`old != cold` hashes (asserted by the test above) and its `fb55acce` pkl is a miss; additionally
the new query selector requires `prediction_cluster_type` for position `CUDA_EVENT`
(`sklearn_moe_execution_time_predictor.py:128-133`) and `step5_moe_curves.py:41` indexes that key,
so a `fb55acce` Cause-A position model cannot satisfy the clean604 lookup at all. Cause-A must be
produced by clean604; KO reuse additionally requires actual final-configuration key equality.

## 4. Raw qualified B inputs (facts)

- `tests/integration/step5_pd/moe_qualified_models.py:122-123` requires `quality_policy` in the
  analysis summary and `:156-157` in the exported receipt, plus equality against the manifest
  (`:163-164`) and the analysis policy (`:203-204`, `:351-352`). Generations with different
  policies cannot merge (`:175-176`).
- Partition fields are optional: `:226` and `:262` fall back to
  `time_stats.<op>.<identity.duration_statistic or median>`, and `:239-253` falls back to the
  original model's feature names. For `KERNEL_ONLY` those defaults **are** the declared
  declaration, so a `fb55acce` KO analysis summary remains a valid input without regeneration.
- Receipt provenance differs by generation: the D31.11b rebuild exporters write `quality_policy`
  (`evidence/d31_11b_rebuild_20261101_01/export_qualified_frames01.py:89`,
  `export_assembly.py:94`), while the earlier `evidence/d31_qualified_moe_inputs_20261031/`
  exporter record (`export_qualified_frames01.py:88`) does not. The older receipts are rejected by
  `:156-157`; the rebuild receipts pass. The exported CSV bytes are unaffected either way.

## 5. Candidate cache vs shared runtime cache (facts)

- `moe_qualified_models.py:360-383` builds `<out>/<method>/cache`, copies origin-generation `.pkl`
  files by filename, then copies `--seed-cache` files that are not already present, and hands the
  directory to the same `ExecutionTimePredictionModelManager` used in production. Seeding supplies
  candidate filenames; only final-configuration key equality makes one a warm load. A mismatch
  is a normal miss.
- The candidate cache and the runtime cache are the same artifact format and namespace
  (`prediction_model_registry.py:626/638`). Populate a combined cache only from the selected KO
  duration/count models referenced by the B fit receipts under
  `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/models01/<case>/<role>/KERNEL_ONLY/KERNEL_ONLY/cache`
  and numerically admitted clean604 A models. Do not copy unclassified extra seed files as KO.
  Different methods normally resolve distinct filenames because
  `measurement_type` is inside the hash (`prediction_model_registry.py:164`); actual seed
  inventories must not silently overwrite conflicting files.
- The existing mechanism that produces a valid combined runtime model set is unchanged normal
  initialization: `ExecutionTimePredictionModelManager(clusters, config.metrics_config)` with the
  exact options and the populated cache directory, as wrapped by
  `/data/ycfeng/tmp/d31_input_integration_20261031_01/init_production02.py:111`. The same init
  loads warm names and fits + stores misses. Prior accepted behaviour on `cabcff41` was
  301 loads / 17 fits / 0 seeded refit (H20064) and 336 / 46 / 0 (H20032), so "seeded model is
  loaded, miss is fitted" is already the proven seam. No fallback or compatibility branch is
  needed for the KO half.

## 6. Runtime target repo recommendation

Use the existing `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, not main:

- Primary executed `git status --porcelain=v1` there: empty output.
- `git rev-parse HEAD` returns accepted `604385e0447c5d8bbe177ca941439f8b5b8b9a93`.
- `git -C frontier/cc_backend/backends/collective-sim rev-parse HEAD` returns the materialized
  pin `3dac53c544e546574cb6e8078cd14053d0916113`, retained from clean source verification.
- Main has the same accepted runtime code but unrelated dirty task records and untracked files.
  They must be preserved and they fail the recipe's whole-tree clean assertion; code-only
  cleanliness is insufficient. No new runtime or GPU execution followed this target check.

Do **not** create an uninitialized packaging worktree for this gate: it would add a submodule
initialization plus pin verification step without changing any runtime byte. The one required
edit is to the evidence recipe, not the repo: `init_production02.py:15-16` pins
`REPO`/`COMMIT = cabcff41…` and `:33-34` asserts that HEAD and a clean tree, so a revised recipe
must re-point both to the clean604 worktree and keep the same assertions.

## 7. Required verification at the next gate

1. CPU, no fit: original-options verification is COMPLETE for one KO partition per case/role:
   `filter_moe_operator_rows` -> `step5_operator_training_rows` -> `select_moe_operator_features`
   under clean604 and compare (a) the canonical `measurement_identity` string and (b) the
   `_get_model_hash` result against the existing `moe_*_<hash>.pkl` names from the rebuild cache.
   Exact equality is verified under options05. Preparation must freeze combined configuration
   and check its actual names; do not repeat the completed options05 proof.
2. CPU loader checks are COMPLETE: four rebuild receipts pass current `load_case`,
   `quality_policy` guards and126 partition pairs without fitting or promotion.
3. CPU init, after A/B numerical eligibility: use the existing recipe and actual matching seed
   keys. Record warm loads and configuration misses separately. No estimator is expected for
   an actual matching warm key; changed-configuration keys legitimately fit. There is no
   blanket zero-KO-refit promise for old candidate filenames.
4. CPU Frontier runtime/actual-position coverage: the previously failing idle PREFILL lane (EP rank 8, physical/live 1/0, gathered
   width 6131, group 3-87) must resolve `moe_gating_linear` and the 19 KO / 10 Cause-A keys must
   close; confirm the idle source price is 19-21 us against 558-603 us active pre-dispatch
   (materiality only, no lane max change expected).
5. Do not seed any `fb55acce` Cause-A (PREFILL `CUDA_EVENT`) pkl into the combined cache; those
   names are misses and their models lack the role metadata the clean604 selector requires.

## 8. Genuine blockers

None at code level for the KO seam. Three items are traps rather than blockers: (a) the
`init_production02.py` pin on `cabcff41` must be re-pointed before use; (b) only rebuild-era
receipts carry `quality_policy`, so the pre-rebuild receipts cannot be fed to the clean604
consumer; (c) final combined configuration must be frozen before checking cache names. Code
compatibility and four original-options key checks are verified; new-path configurations can
also miss unchanged non-MoE names. Candidate numerical eligibility is recorded in the separate
A/B analyzer reports and parent progress, not established by this seam inspection. Actual
combined-config warm loads, full position coverage, routing review and G/E remain unverified.

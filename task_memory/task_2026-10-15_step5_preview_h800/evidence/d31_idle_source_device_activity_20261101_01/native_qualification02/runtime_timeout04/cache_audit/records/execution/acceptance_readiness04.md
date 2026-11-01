# D31.11 normal-initializer acceptance readiness (read-only reuse map)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Primary confirms that the shared trainer checks MoE exact-key parity after both fresh fits and cache hits; distinguish call evidence from stored marker evidence. |
| 2026-11-01 | Initial read-only survey of existing capture/verification paths for the two running normal initializers; records reuse points, mandatory checks, non-reusable old assertions, timeout path, and unresolved evidence. |
| 2026-11-01 | Correction pass (same Task ID): `n_reuse` is derivable per key from `fit_calls.jsonl` (`run_recovery_init01.py:128-139`), so the earlier "requires pickle reads" claim is withdrawn; added the producer-derived duration/kernel-count model pairing markers (Section 3.12); the A/B numerical evidence is explicitly scoped out of covering this new cold-refit cache; §3.7/§3.8 renamed to call count/timing consistency; `registered_roles` representation fixed to the actual `str()`-of-dict-key form. |

Task ID: `D31.11-normal-acceptance-readiness04`. Read-only. No initializer, observer, fit, termination, config/source/script change, cloud/GPU/network access or delegation. Nothing was written outside this file.

## 1. Verdict

An existing acceptance path exists and covers the required checks, but **it is not executable as-is** against the current generation. Reuse the *predicate and its recorded artifacts*, not the old script file:

- The complete normal-initialization capture/verification function is `main(case)` in `/data/ycfeng/tmp/d31_init_recovery_20261101_01/capture_normal_result01.py:21-94`.
- Its completion predicate is duplicated, verbatim, as the release gate in `/data/ycfeng/tmp/d31_init_recovery_20261101_01/launch_recovery01.py:50-58`. That gate (exit 0 + `COMPLETE` + `normal_initialization_complete` + `seeded_keys_refit == 0`) is the reusable termination-consumption rule.
- Every hard-coded root/repo/commit and four artifact paths in the old script belong to the previous generation and must be replaced (Section 5). Running it unchanged fails at `capture_normal_result01.py:25` (`recovery01/state01.json` absent) and `:29` (`HEAD` is `604385e0`, not `cabcff41`).

Recommendation: primary executes one small read-only check block (Section 6) rather than a copied/edited script. `capture_normal_result01.py` is a one-shot script with no importable helpers; the only reusable program text is its assertion sequence.

## 2. Artifact map for the current generation

Root `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01` (both cases `h200_32`, `h200_64`).

| Artifact | Path | Written by |
| --- | --- | --- |
| External actual exit | `<root>/<case>/external_terminal03.json` | `runtime_execution03/start_normal_init03.sh:55-60` |
| Launch identity snapshot | `<root>/<case>/launch_start03.json` | `start_normal_init03.sh:47-53` |
| Supervisor stdout (terminal JSON) | `<root>/<case>/launch03.log` | `start_normal_init03.sh:15`, print at `:61` |
| Native state cache | `<root>/<case>/normal_init02/state01.json` | `run_recovery_init01.py:108-109` (`save()` per call) |
| Per-call records | `<root>/<case>/normal_init02/fit_calls.jsonl` | `run_recovery_init01.py:115-144` |
| Recovered argv | `<root>/<case>/normal_init02/command.json` | `run_recovery_init01.py:88` |
| Seed receipt (0 copies) | `<root>/<case>/normal_init02/seed_receipt01.json` | `run_recovery_init01.py:74-76` |
| Model cache | `<root>/<case>/normal_init02/cache/*.pkl` | atomic publish, `run_recovery_init01.py:176` |
| Exclusive run log | `<root>/<case>/normal_init02.log` | `start_normal_init03.sh:45` |
| Frozen identity | `<root>/frozen_manifest02.json`; `<root>/<case>/{predictor_options02.json,commands02/normal_command.json,seed_manifest02.json}` | preparation02 |
| Launch process census (one-time) | `native_qualification02/runtime_execution03/startup_telemetry03.json` | launch snapshot |

Recorded identity values, re-read read-only today and all matching on disk:

| Item | Value |
| --- | --- |
| frozen manifest | `01c0473efe7c50451f0d2b9478a5a4425a46518679f8b366f5575fadc7230fd2` |
| initializer entry `run_recovery_init01.py` | `0a931710dedf2a12cd3831934aa99236938ddb1f6db2603a9b281ff824af7319` (`execution_decision03.md:30`) |
| options H32 / H64 | `789383ed…e7d9` / `afc3db77…6d15` (`frozen_manifest02.json` `configurations[*].options_sha256`) |
| normal command H32 / H64 | `616f7248…622e` / `3354cdb4…0414` (`configurations[*].commands.normal_init02.sha256`) |
| seed manifest H32 / H64 | `35bddc41…974e` / `728bb21f…834b51` |
| source | `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify` @ `604385e0…` clean; collective-sim `3dac53c5…` clean (verified) |

## 3. Mandatory acceptance checks (all read-only, all must be present per case)

1. **Actual external exit 0.** `external_terminal03.json` must exist and `actual_exit_code == 0`. Existence of this file is the only proof the supervisor reached `child.wait()` (`start_normal_init03.sh:54-60`). Absent file ⇒ NOT TERMINAL, regardless of `state01.json`.
2. **Native COMPLETE.** `state01.json['status'] == 'COMPLETE'` and `normal_initialization_complete is True`. Exit 0 with a non-COMPLETE state is a contradiction and must FAIL (`run_recovery_init01.py:180` only returns 0 for COMPLETE).
3. **Registered P/D.** Exact representation: `state['roles']` and `state['registered_roles']` are **JSON lists of lowercase strings** produced by `list(map(str, …))` — `state['roles'] = list(map(str, clusters))` over `config.get_clusters()` (`run_recovery_init01.py:156`) and `state['registered_roles'] = list(map(str, manager._cluster_configs))` (`run_recovery_init01.py:166`), where `_cluster_configs` is the `get_clusters()` dict (`shared_prediction_model_manager.py:63`) keyed by `ClusterType` (`frontier/types/cluster_type.py:4-9`). Historical exact JSON from a completed run: `roles == registered_roles == ["prefill", "decode"]` (both cases, `normal_complete01/*/normal_state01.json`), i.e. `str(ClusterType.PREFILL) == 'prefill'`. Check `sorted(state['registered_roles']) == ['decode','prefill']` (order-insensitive) and `state['configuration_parsed'] is True`. Empty string, enum reprs such as `ClusterType.PREFILL`, or a dict are all failures.
4. **Frozen source identity.** Source worktree `HEAD == 604385e0…`, `git status --porcelain --untracked-files=all --ignore-submodules=none` empty, collective-sim `HEAD == 3dac53c5…` and clean; `state['candidate_commit'] == 604385e0…`. (Same asserts the entry itself ran at `run_recovery_init01.py:35-38`; re-check at acceptance because they are now historical.)
5. **Frozen entry/options/command identity.** `entry_sha256` == `0a931710…` == sha256(`run_recovery_init01.py`); sha256(`<case>/predictor_options02.json`) == `state['options_sha256']` == manifest value; sha256(`<case>/commands02/normal_command.json`) == `state['source_command_sha256']` == manifest `commands.normal_init02.sha256`; sha256(`normal_init02/command.json`) == `state['command_sha256']`; and parsed `command.json` argv equals parsed frozen argv **element for element**. Expected difference list is **empty** (Section 5, item 4).
6. **Zero seeds.** `seed_manifest02.json['selected_seed_files'] == 0` and `['copies'] == []` (SHA `35bddc41…`/`728bb21f…`); `seed_receipt01.json['copied_files'] == 0`; `state['seeded_model_files'] == 0`, `state['cache_seeded'] is False`, `state['seeded_cache_load_calls'] == 0`, `state['seeded_keys_refit'] == 0`. Note `seeded_keys_refit == 0` is **vacuous** under seed 0 (`test_report_2026-11-01_cold_normal_init03.md:48`); it is kept only as a guard.
7. **Call count consistency.** With `calls = [json.loads(l) for l in fit_calls.jsonl]`: `len(calls) == state['completed_fit_calls']`; `n_new = sum(r['estimator_creations_during_call'] > 0) == state['estimator_fits_started'] == state['missing_key_fit_calls']`; `n_seed = sum(r['from_seed_cache']) == state['seeded_cache_load_calls'] == 0`; `state['completed_fit_calls'] == n_new + n_seed + n_reuse`. Every row records `model_name`, `model_hash`, `from_seed_cache`, `estimator_creations_during_call`, `method`, `cluster`, `input_file`, `started_at_utc`, `completed_at_utc` (`run_recovery_init01.py:117-121,128-139`), so **`n_reuse` and its per-key attribution are computable from the rows alone**: `n_reuse = sum(not r['from_seed_cache'] and r['estimator_creations_during_call'] == 0)` (same-generation cache loads), attributable to key `f"{r['model_name']}_{r['model_hash']}"`. No pickle read is needed and none should be attempted while the cache is live. Report `n_reuse` and its key set; do not assert `n_reuse == 0` (it is expected to be non-zero with 0 seeds). `from_seed_cache` is always `False` here by construction (`run_recovery_init01.py:128` compares only against the external seed set), so it distinguishes external seeds, not reuse. Historical observation: `estimator_creations_during_call` took only `{0, 1}` in both completed cases, with 0 reuse rows because every hit was an external seed.
8. **Call timing consistency.** Per call, not per model: every row has `started_at_utc <= completed_at_utc`; `wall = finished_at_utc - started_at_utc`; `sum(per-call durations) <= wall` (single serial process; CV parallelism is inside one call). `state['active_fit']` absent in a COMPLETE state. Report per-cluster and per-method (`KERNEL_ONLY`/`CUDA_EVENT`) duration sums and call counts; a call that leaves `active_fit` set or never gets a `completed_at_utc` is an unpaired partial (`execution_decision03.md:97`). This is wall-clock accounting for the calls; it does **not** establish model-level duration/kernel-count pairing, which is item 12.
9. **Cache identity.** `state['created_model_files']` non-empty; every path exists with size > 0; names unique. The producer's filename is exactly `f"{cache_dir}/{model_name}_{model_hash}.pkl"` for both load and store (`frontier/execution_time_predictor/prediction_model_registry.py:626,638`; sklearn path identical at `sklearn_execution_time_predictor.py:3105-3113`), so the set of basenames must equal `{f"{r['model_name']}_{r['model_hash']}.pkl" for r in calls}`. Any difference must be reported in both directions — it is the concrete test that seed-0 "new generation" files are exactly the recorded calls and nothing else. Ignore non-`.pkl` leftovers (including `*_model_lock.file`) from the locking/atomic publisher but count them.
10. **State/log consistency.** Last JSON object in `normal_init02.log` must decode to the same `case/status/normal_initialization_complete/estimator_fits_started/completed_fit_calls/error` as `state01.json` (`run_recovery_init01.py:178-179`); `launch03.log` must be non-empty and its single JSON line must equal `external_terminal03.json` (`start_normal_init03.sh:61`).
11. **Limit/boundary claims.** Record `30 GiB` RLIMIT_AS and `4` training workers from `launch_start03.json` and state (`run_recovery_init01.py:87,162`); do not restate `187/163` files, `382/318` calls, `336/301` seed loads or `46/17` fits as targets — they are history only (`execution_decision03.md:98`, `test_report_2026-11-01_cold_normal_init03.md:48`).
12. **Duration/kernel-count model pairing markers in the new cache.** This is the check `test_report_2026-11-01_cold_normal_init03.md:48` calls "consistent fit/load records and duration/count markers"; it is **new-generation** evidence and is not covered by the accepted A/B numerical admission (Section 8). Derivation from the producer, not a new gate:
    - Model identity markers written into every estimator and then the pickle: `_frontier_model_hash` and `_frontier_target_col` / `_frontier_feature_names` (`prediction_family_trainers.py:1926-1930`), `_frontier_measurement_identity` via `_set_measurement_identity` before atomic store (`prediction_model_registry.py:744-753`, set at `prediction_family_trainers.py:1932-1935`), plus `_frontier_exact_lookup` when `persist_exact_lookup` (`:1938-1943`). The registry's own metadata contract requires `_frontier_model_hash`, `_frontier_feature_names`, `_frontier_target_col` and `_frontier_measurement_identity` to be present and non-empty (`prediction_model_registry.py:823-` `_bundle_model_metadata`).
    - Count sibling: `count_name = f"{model_name}_kernel_count"`, count target `time_stats.<profiling_name>.kernel_count`, attached as `model._frontier_kernel_count_model` with `count_model._frontier_operator_name` (`prediction_family_trainers.py:1691-1698`); the second, KERNEL_ONLY gap path does the same in `kernel_gap.py:109-125` **after** the duration model is cached (its docstring at `kernel_gap.py:106-108` states the cached time model therefore does not carry the attach), so `_frontier_kernel_count_model` inside a `.pkl` is expected only on the operator-facts path (`prediction_family_trainers.py:1708` stores after the attach).
    - Check derivable from `fit_calls.jsonl` alone, no pickle read: every row whose `model_name` ends `_kernel_count` must have an immediately preceding row with the same `model_name` minus that suffix, same `cluster` and same `input_file`, and its `target` endswith `.kernel_count` while the sibling's does not. `KERNEL_ONLY` pairs are 1:1; `CUDA_EVENT` count rows exist only for families that declare a kernel-count target (`prediction_family_trainers.py:1684-1696` plus the `_active_measurement_type is not KERNEL_ONLY` early return at `kernel_gap.py:112-113`), so do not require 1:1 there. Historical observation, not a target: H32 175/175 KERNEL_ONLY pairs and 24 duration vs 8 count CUDA_EVENT rows; H64 143/143 and 24 vs 8; all 183/151 count rows were immediately adjacent to their duration row.
    - Post-TERMINAL stored-marker confirmation reads `_frontier_model_hash`, `_frontier_target_col`, `_frontier_feature_names`, `_frontier_measurement_identity`, exact-key sets and the attached `_frontier_kernel_count_model` for the relevant MoE pairs. The embedded model hash must equal the call's `model_hash` and the filename suffix; a file-content SHA is a separate quantity. Compare the duration and count identities/features and paired exact keys, preserving their intentionally different target columns. A two-file sample establishes only sampled marker evidence; it cannot establish all newly created MoE pairs. Do not fit or predict.
    - Primary source correction: `_validate_cached_measurement_identity` (`prediction_model_registry.py:756-767`) checks identity on a cache hit. The shared trainer then calls duration/count `fit(...)` at `prediction_family_trainers.py:1683,1693`, which may return fitted or cached models, before the MoE exact-key parity check at `:1699-1701` and support attachment/cache save at `:1706-1708`. Thus that parity check applies after warm loads as well as fresh fits; the earlier "fit-time only/no load revalidation" claim is withdrawn. COMPLETE supports execution of this code path, while completed call rows and stored markers provide the new generation's retained evidence.

## 4. Real process identity checks (no polling)

Baseline is `startup_telemetry03.json` (one-time; `purpose` field states it is not completion polling). Per case, 9 processes with `start_ticks`:

| Case | supervisor | timeout | initializer | loky workers |
| --- | --- | --- | --- | --- |
| h200_32 | 2683641 / 399361486 | 2683646 / 399361490 | 2683648 / 399361490 | 2684282, 2684285, 2684287, 2684288, 2684289, 2684291 |
| h200_64 | 2683752 / 399361530 | 2683756 / 399361533 | 2683758 / 399361533 | 2684431, 2684434, 2684435, 2684436, 2684437, 2684439 |

At acceptance:

- `terminal.supervisor_pid == launch_start03.supervisor.pid` and `terminal.timeout_pid == launch_start03.timeout.pid` (values above).
- `launch_start03.command == ['timeout','7200s','/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python','-u','-B','<root>/run_recovery_init01.py','<case>']`.
- `state['pid'] == telemetry.cases[*].process_tree[initializer].pid` and `state['started_at_utc'] == telemetry.normal_state_at_start.started_at_utc` (`10:34:38.441577Z` / `10:34:38.809318Z`).
- For each recorded pid: `/proc/<pid>` absent, **or** present with a `starttime` (field 22; `stat` tail index 19 as read in `start_normal_init03.sh:37-38`) different from the recorded `start_ticks` (pid reuse). Present with matching `start_ticks` ⇒ still running ⇒ not a terminal state, do not accept and do not restart.
- `not Path(f"/proc/{pid}").exists()` alone (the old style at `run_recovery_init01.py:50`) is insufficient because of pid reuse; use the `start_ticks` comparison above.

## 5. Old assertions that must NOT be reused

From `capture_normal_result01.py`:

1. `:13-14` `REPO = …/step5-d31-gating-physical-20261031`, `COMMIT = 'cabcff41…'` — wrong worktree and commit; current is `step5-d31-11a-verify` @ `604385e0…` plus the `3dac53c5…` submodule pin.
2. `:25` `ROOT/case/recovery01/state01.json` and `:27-28` `normal_exit_code`/`normal_status` — that launcher does not exist in this generation. Replacement: `<case>/external_terminal03.json` `actual_exit_code`, plus `state01.json['status']`.
3. `:29-30` `git status --porcelain` without `--untracked-files=all --ignore-submodules=none` — weaker than the entry's own check (`run_recovery_init01.py:36`); would pass a dirty/untracked tree.
4. `:48` `assert {row['flag'] for row in differences} == {'--metrics_config_output_dir','--metrics_config_cache_dir'}` — **wrong for this generation**. `run_recovery_init01.py:83-85` rewrites those two flags to exactly the values already present in `commands02/normal_command.json` (both paths are `<root>/<case>/normal_init02/{metrics,cache}`), and `--log_level info` is already present. Expected differences = `[]`; the old assertion turns a correct run into a FAIL. Real check: zero element-wise differences vs the frozen argv.
5. `:31-41` seed-based classification (`seeded`/`fitted` partition, `names` from `seed_receipt01.json`) — vacuous with 0 seeds, and structurally unable to see same-generation reuse (`run_recovery_init01.py:128`). Keep the count identities, replace the partition with item 7 of Section 3.
6. `:59-60,68-70` `recovery01/observer_binding01.json`, `runtime01/state01.json`, `:81-86` `actual_observer_started`, `observer_pid`, `observer_entry_sha256`, `runtime_snapshot_is_prefix`, `simulator_initialization_complete`, `canonical_position_schedule_coverage` — observer chain is deliberately absent (`start_normal_init03.sh:13-15`, report `:17`). Drop; do not re-create an observer autochain.
7. `:77-79` `seeded_model_files`, `loaded_seed_names`, and any count of `created_model_files` as a target — 0 seeds means `loaded_seed_names == 0`; `187/163` are history.
8. `launch_recovery01.py:59-69` (observer spawn) and `observe_recovery01.py:19` / `runtime_observe_scheduler01.py:24` normal-state gates — same observer chain; only the predicate `status=='COMPLETE' and normal_initialization_complete` is reusable.
9. `verify_recovery01.py`…`verify_recovery04.py` (`verify_recovery04.py:46-188`) — mock-`Manager` fixture tests for the launcher/initializer scripts. They prove script logic, never a live run; do not cite them as acceptance.
10. Old hard counts anywhere (`382/318` calls, `336/301` seeds, `46/17` fits, `6777.160 s`/`4446.208 s`) — not reproducible and explicitly not targets.

## 6. Smallest direct read checks (proposed, no new script file)

One `/usr/bin/python3 -B` read per case, `timeout 60s`, no imports of `frontier`, nothing written outside the primary's receipt. Order:

1. Load `external_terminal03.json`, `launch_start03.json`, `normal_init02/state01.json`, `normal_init02/command.json`, `commands02/normal_command.json`, `predictor_options02.json`, `seed_manifest02.json`, `seed_receipt01.json`, `frozen_manifest02.json`, and `fit_calls.jsonl`.
2. Stop immediately (report `NOT_TERMINAL`) if `external_terminal03.json` is missing — do not infer termination from `state01.json`.
3. Apply Section 3 items 1-6 as assertions, printing each as PASS/FAIL with the observed value.
4. Apply Section 3 items 7-9 and 12 as computed counts/sets, printing `n_new`, `n_seed`, `n_reuse` with its per-key set, per-cluster/per-method call timing sums, wall, both directions of the cache-name set difference, and the duration/count sibling pairing result (paired, orphaned by method).
5. Apply Sections 3.10 and 4 (log tail, launch03.log, pid/start_ticks).
6. Write the receipt (PASS/FAIL per check, observed counts, SHA set, paths) under this evidence directory; do not copy `.pkl` files.

If the primary prefers a script file over inline checks, the cheapest consistent option is a copy of `capture_normal_result01.py` in the new root with exactly these six edits: `ROOT` (new root), `REPO`/`COMMIT` (Section 5.1), replace lines 25-28 with `external_terminal03.json` + `launch_start03.json`, drop lines 59-60/68-70 and observer-only result fields, replace line 48 with an empty-difference assertion, and extend lines 31-41 with the `n_reuse` and cache-set identities. That is a new script, so it is a primary decision.

## 7. Timeout / failure path

- Classification: `external_terminal03.json` present with `actual_exit_code == 124` (SIGTERM from `timeout 7200s`, `start_normal_init03.sh:42`) ⇒ `TIMED_OUT`. Any other non-zero code ⇒ `FAILED`/signal. Absent terminal file ⇒ `UNKNOWN_NOT_TERMINAL`.
- **A stale `RUNNING` state is not success and not failure evidence.** `state01.json` stays `RUNNING` with `active_fit` set because `timeout` SIGTERMs the process and Python `finally` may not run (`execution_decision03.md:97`). Require terminal file + Section 4 process-tree exit (supervisor, timeout, initializer, 6 loky/resource-tracker pids) before any recovery decision.
- **`state['created_model_files']` does not exist on the timeout path** — it is only assigned in the `finally` block (`run_recovery_init01.py:171-177`). On timeout, inventory the cache directory from the filesystem and mark every file that has no matching completed `fit_calls.jsonl` record as an unpaired partial (Section 3 items 7-9 and 12 without the `state` counter comparison, which will be stale).
- Preserve `normal_init02.log`, `launch03.log`, `state01.json`, `fit_calls.jsonl`, `joblib/`, `cache/`, `exception.txt` if present. No retry, no cap change, no deletion, no relabeling; existing A/B numerical admission is unaffected by an initializer timeout (`test_report_2026-11-01_cold_normal_init03.md:50`).
- Success and failure stay per-case independent: one case may be accepted while the other times out (separate roots, separate supervisors).

## 8. Unresolved / limits

- No completed run of this generation exists, so the Section 3.9 cache-name set equality and the Section 3.12 sibling pairing have not been observed even once; treat a mismatch as a finding to report, not as a pre-known failure mode.
- `n_reuse` **is** derivable per key from the completed rows — each row carries `model_name`, `model_hash`, `from_seed_cache` and `estimator_creations_during_call` (`run_recovery_init01.py:117-121,128-139`) — so no pickle read is needed for reuse accounting, same-generation or otherwise. An earlier draft of this section claimed otherwise; that claim is withdrawn.
- The new cold-refit cache's duration/count markers are **not** covered by the accepted A/B numerical evidence (`native_qualification02/admission_confirm02/summary.md`): that evidence pairs profiling-frame duration and kernel-count statistics for the selected MoE operator models, on different inputs, and predates this run's cache. Current launch acceptance requires its own new-cache markers (`test_report_2026-11-01_cold_normal_init03.md:48`); Section 3.12 gives the checks derived from producer source, row-level first.
- `frozen_manifest02.json` intentionally keeps `numerical_admission: false`, `runtime_started: false`, `pricing_publication: false` as its historical snapshot; do not "fix" those bytes and do not read them as a current-state denial (`execution_decision03.md:22`).
- `run_recovery_init01.py:39,49` still depends on `/data/ycfeng/tmp/d31_init_recovery_20261101_01/terminal01/receipt01.json` (`TIMED_OUT`/`124`). It already passed at launch; acceptance must not depend on the old root.
- Acceptance proves normal initialization only: no Simulator initialization, no position coverage, no routing admission, no G/E result, no price publication.

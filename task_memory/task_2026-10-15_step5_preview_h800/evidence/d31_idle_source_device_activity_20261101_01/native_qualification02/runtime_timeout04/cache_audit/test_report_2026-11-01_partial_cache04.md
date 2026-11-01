# D31.11 Cold Timeout: Verified Partial Cache

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Retain both terminal packets; inspect all 286 published pickle files and completed-record/model-pair correspondence without changing the original runs. |

Task ID: `D31.11-cold-timeout-cache04`.

## Outcome and acceptance boundary

**PASS for the currently published partial cache only. Both normal initializations remain TIMED_OUT.**

| Observation | H20032 | H20064 |
| --- | ---: | ---: |
| Actual external exit | 124 | 124 |
| External terminal UTC | 2026-11-01T12:34:37.177574Z | 2026-11-01T12:34:37.587976Z |
| Native state | stale RUNNING | stale RUNNING |
| Completed fit/load calls | 258 | 268 |
| Estimator creation calls | 143 | 143 |
| Same-generation cache reuse calls | 115 | 125 |
| External seed loads | 0 | 0 |
| Published pickle files / deserialized | 143 / 143 | 143 / 143 |
| Published bytes | 95,810,338 | 95,244,565 |
| Unique CUDA_EVENT / KERNEL_ONLY files | 27 / 116 | 27 / 116 |
| Completed count rows | 121 | 126 |
| Unique stored duration/count pairs | 66 | 66 |
| MoE persisted pairs | 53 | 53 |
| Generic kernel-gap pairs | 13 | 13 |
| Malformed, unmatched or incomplete recorded pairs | 0 | 0 |
| Published filename / completed-key differences, either direction | 0 | 0 |
| Pending `active_fit` marker | absent | absent |
| Started but uncompleted estimator creation calls | 0 | 0 |
| Partial/temp/joblib files | 0 | 0 |
| Residual model-lock files / bytes | 143 / 0 | 143 / 0 |

The retained state does **not** contain `registered_roles`, `created_model_files`, `finished_at_utc` or an initializer completion JSON. `normal_initialization_complete` remains false. No observer or Simulator ran. Absence of an active fit marker does not establish completion: the actual supervisor receipts determine TIMED_OUT.

Terminal references: `records/root/h200_32/external_terminal03.json:3-8`, `records/root/h200_64/external_terminal03.json:3-8`. Native flags and counters: `records/root/<case>/normal_init02/state01.json:24-41`. Aggregate findings: `verification_report04.json:171-211` and `:382-422`.

## Verification performed

1. Rechecked all **18 original exact PID/start-tick identities** before reading current records, and again before each per-case pickle pass. All were absent. The four recorded supervisor/timeout process groups were empty. See `process_identity_before_capture04.json` and `<case>/process_identity_before_metadata04.json`. This is a terminal boundary check, not polling.
2. Read the current terminal/state/launch/fit/log/command/seed records once and retained **24 byte-exact small records**, with source path, size and SHA256 in `record_sha_index04.json`. Missing `exception.txt` files are explicitly indexed as absent. All original records, logs, cache and joblib directories remain unchanged.
3. Read each of the 143 published `.pkl` files per case **sequentially**, retaining name, original path, size and file SHA256 but **no pickle copies**. Deserialized the same bytes, rejected trailing pickle bytes, and compared the embedded model hash, feature names and target to every corresponding completed row and filename.
4. Checked all stored measurement identities are nonempty canonical JSON; method fields and any declared feature columns match completed-row/stored feature markers. All identities agree within their duration/count pair. Persisted exact feature-key sets agree, and attached MoE count hashes/features/targets/identities/keys match the standalone count pickle.
5. Checked every completed `_kernel_count` row is immediately preceded by its matching duration row, with the same method, role, input file and feature schema; targets intentionally differ. Every KERNEL_ONLY duration file has its recorded count sibling. Zero orphaned or malformed pairs.
6. Checked command argv and command SHA against the retained frozen command; recorded entry/options/source-command hashes match retained/frozen values; launch JSON equals the external terminal receipt and PIDs correspond. All checks PASS. Original raw dataframe and dataset hashes were **not** recomputed, and no model hash was recalculated from inputs.

The full requested measurement identity is not recorded in `fit_calls.jsonl`. Consequently, this audit verifies the stored canonical identities, their pair correspondence and fields available in completed rows; it does not independently regenerate the requested identities from raw inputs. The separately verified frozen inputs/options/source are trusted as instructed.

### Creation and reuse, by role/family

| Case | Role / measurement | Calls | Create | Reuse |
| --- | --- | ---: | ---: | ---: |
| H20032 | PREFILL / CUDA_EVENT | 32 | 27 | 5 |
| H20032 | PREFILL / KERNEL_ONLY | 48 | 38 | 10 |
| H20032 | DECODE / KERNEL_ONLY | 178 | 78 | 100 |
| H20064 | PREFILL / CUDA_EVENT | 32 | 27 | 5 |
| H20064 | PREFILL / KERNEL_ONLY | 48 | 38 | 10 |
| H20064 | DECODE / KERNEL_ONLY | 188 | 78 | 110 |

Per-filename creation/reuse attribution is retained in `<case>/call_audit04.json`; reuse is derived from `estimator_creations_during_call == 0` and `from_seed_cache == false`, not inferred from file count. See retained initializer `records/root/run_recovery_init01.py:115-143`.

### MoE persistence versus generic attach-after-cache

For **53 MoE pairs per case**, the duration pickle contains the attached count estimator, with exact-key and stored identity correspondence verified. The shared trainer's parity check executes **after both `fit(...)` returns, including cache hits**: clean source `frontier/execution_time_predictor/prediction_family_trainers.py:1683-1708`; cache identity validation: `prediction_model_registry.py:756-767`. This audit explicitly confirms stored markers; it does not treat partial completed rows as native COMPLETE.

For **13 generic pairs per case**, the duration pickle correctly lacks the attachment. `frontier/execution_time_predictor/kernel_gap.py:104-125` attaches the count estimator after the duration model is cached. The standalone count files and their keys/features/identities are valid; absence of this attachment in those generic duration pickles is **expected, not malformed**.

`acceptance_readiness04.md:65-70` supplies the corrected interpretation. Its older numerical line references for metadata writes differ from the clean604 source; the actual clean source locations are `prediction_family_trainers.py:1915-1941` and `prediction_model_registry.py:744-767`.

## SHA evidence and actual possible seed names

| Index | SHA256 |
| --- | --- |
| Small original-record index | `a98d17623b8f53434c9ad392477bb522775edf642150187057c6e9cdc1dfe99f` |
| H20032 143-pickle name/size/SHA index | `837f4fe754c34c15fc1d144ae0c74b0b11daa96aa7326bee4ca29f84c4b9e224` |
| H20064 143-pickle name/size/SHA index | `77ea564041d64045de5a45bf7cf9a9af4d89d974ff51a1116cda52ba6d952dec` |

Every actual potential seed name is explicitly listed in `actual_candidate_seed_names04.json`, independently for each case. The same exact names, original paths, bytes and SHA256 values are in `<case>/pkl_sha_index04.json`. There are **143 metadata-verified possible names per case**, with no copied/renamed cache files. This list supplies evidence for the primary's recovery decision; it is not approval to seed or restart anything.

## Exact execution and artifacts

- Workdir and `PYTHONPATH` for the cache inspection: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, source `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, materialized collective-sim `3dac53c544e546574cb6e8078cd14053d0916113`. Recorded source identity is trusted from the separately verified run.
- Interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python **3.10.6**. No environment changes or installations.
- Each bounded inspection used `timeout 60s`; pickle inspection used **30 GiB RLIMIT_AS** and single-thread OMP/OpenBLAS/MKL/NumExpr. No systemd scope was retried.
- Exact ordered commands: `exact_commands04.sh`; invoked wrapper: `run_audit04.sh`; actual cache audit script: `records/audit/audit_partial_cache04.py`; aggregation-only script: `summarize_audit04.py`.
- Logs: `capture04.log`, `h200_32_metadata04.log`, `h200_64_metadata04.log`, `summary04.log`.
- Machine-readable findings: `verification_report04.json`, `<case>/cache_report04.json`, `<case>/model_markers04.json`, `<case>/stored_pairs04.json`, `<case>/call_audit04.json`.
- All capture, H20032 and H20064 inspection, and aggregation commands exited **0**. Expected conditions were all files readable, exact completed-key filename correspondence and consistent required model/pair markers; observed **286/286** readable files and **0** mismatches. No audit error or traceback was produced.

## Limits and next owner

No fitting, prediction, manager construction, restart, process control, original-cache/state/log/temp mutation, pickle copy, GPU/cloud/network action or delegation occurred. Timing-log analysis and recovery mechanism design remain with their separate owners.

No new numerical-accuracy, position-coverage, routing, G/E or publication claim follows from this PASS. Preserve both failed terminal runs. The primary may now make a concrete recovery decision from the exact potential seed-name/SHA indexes and the independently owned recovery analysis.

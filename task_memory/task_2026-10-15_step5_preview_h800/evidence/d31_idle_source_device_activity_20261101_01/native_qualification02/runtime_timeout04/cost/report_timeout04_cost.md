# D31.11-cold-timeout-cost04 — Where the 7200 s Normal Initializers Spent Their Time

Task ID: `D31.11-cold-timeout-cost04`. Read-only evidence investigation. No reproduction, no code/harness/options/parent-document change. One report and one JSON are written here; scratch scripts live in `/data/ycfeng/tmp/d31_11_timeout_20261101_04/cost/`.

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Initial read-only cost partition of both 7200 s normal initializers (`actual_exit_code=124`), with source-point labeling and prior-receipt recurrence check. |

## Inputs and method

Actual failing trace, no re-execution:

- Runtime root `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01`, cases `h200_32`/`h200_64`: `normal_init02/fit_calls.jsonl`, `normal_init02.log`, `normal_init02/state01.json`, `cache/`, `launch_start03.json`, `external_terminal03.json`.
- Clean source `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify` @ `604385e0` (read only for gap labeling).
- Prior-generation receipts `/data/ycfeng/tmp/d31_init_recovery_20261101_01/terminal01/receipt01.json` (comparison only).
- Qualified-input receipts next to the MoE symlink targets (row/byte counts and retained cell keys only; the CSV itself was never loaded).

Exact commands (all read-only; the first four are stdlib/`json` only):

```bash
mkdir -p /data/ycfeng/tmp/d31_11_timeout_20261101_04/cost
# gap histogram, inter-call gaps, creation/reuse split
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_11_timeout_20261101_04/cost/gap_hist.py
# phases, decode iterations, hash uniqueness
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_11_timeout_20261101_04/cost/phase_gap.py
# gap -> log-event attribution
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_11_timeout_20261101_04/cost/gap_attribute.py
# receipt writer (produces timeout04_cost.json in this directory)
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_11_timeout_20261101_04/cost/build_receipt.py
# cache/state/log inventory and receipt-derived group counts
ls -l <case>/normal_init02/cache/*.pkl | wc -l ; grep -c "Loading MoE data for decode" <case>/normal_init02.log
python3 -c 'import json;...'   # state keys, pkl<->row pairing, receipt cell counts
```

No process polling, no GPU/cloud/network access, no estimator fit, no pickle read, no full CSV load.

## Result — wall partition (measured, not a sum-of-calls substitute)

`wall = inter-call gaps + completed-call durations + pre-first-call + tail-to-kill`; the four parts add to the measured wall within rounding (≤0.1 s).

| Item | h200_32 | h200_64 |
| --- | --- | --- |
| Window | 10:34:36.947 → 12:34:37.178 Z | 10:34:37.382 → 12:34:37.588 Z |
| Wall | 7200.23 s | 7200.21 s |
| Actual exit | 124 | 124 |
| Completed calls | 258 | 268 |
| … estimator-bearing (`creations>0`) | 143 calls, 3978.8 s (55.3 %) | 143 calls, 4034.9 s (56.1 %) |
| … same-generation reuse (`creations=0`) | 115 calls, 3.3 s (0.05 %) | 125 calls, 3.1 s (0.04 %) |
| All completed-call duration | 3982.1 s (55.3 %) | 4038.1 s (56.1 %) |
| Inter-call gaps (257 / 267) | 3162.1 s (43.9 %) | 3055.0 s (42.4 %) |
| … of which contain a completed MoE CSV read | 3131.0 s (99.0 % of gaps) | 3019.8 s (98.9 % of gaps) |
| … all other gaps (206 / 207) | 22.6 s total, max 0.9 s | 16.9 s total, max 0.9 s |
| Pre-first-call | 2.17 s | 2.07 s |
| Tail to kill | 53.8 s | 105.1 s |
| Creation-call duration | mean 27.8 s, median 29.9 s, max 79.0 s | mean 28.2 s, median 29.9 s, max 67.2 s |

Interpretation: the two terms are comparable in size — fitting is the single largest block (≈55 %), and idle-outside-fit is ~44 %, not noise. No wall time is unaccounted for.

### Phase boundaries (log `--- Processing Cluster:` / `Family:` markers)

| Phase | h200_32 wall / calls(cre) / fit / gap | h200_64 wall / calls(cre) / fit / gap |
| --- | --- | --- |
| prefill, eager | 579.0 s / 30(27) / 571.5 / 6.2 | 611.0 s / 30(27) / 601.1 / 8.0 |
| prefill, kernel_only | 876.0 s / 46(38) / 868.0 / 6.7 | 934.0 s / 46(38) / 924.8 / 8.1 |
| decode, kernel_only | 5744.2 s / 182(78) / 2542.6 / 3147.5 | 5654.6 s / 192(78) / 2512.2 / 3037.1 |

Prefill is practically all fitting (98.7 % / 99.1 % of its wall). The decode phase is the outlier: 44 % fitting, 55 % MoE-CSV re-read gaps.

## What the decode gaps are (source-labeled)

`moe_routing_distribution_type=position_cyclic` makes the FFN trainer fan out once per bound MoE position group and **re-read the whole MoE CSV in each recursion**:

- `frontier/execution_time_predictor/prediction_family_trainers.py:138-144` — `for facts in position_moe_operator_facts(pd.read_csv(moe_file), replica_config): ... self._train_ffn_models_for_cluster(..., operator_facts=facts)`.
- `.../prediction_family_trainers.py:211` — the `Loading MoE data for {cluster_type}` line that starts every group (it is the last line of both logs).
- `.../profiling_dataframe_loaders.py:624,697,699` — `_load_moe_df` does a full `pd.read_csv(file_path, float_precision="round_trip")` and logs `Original MoE data: N rows, M columns`.
- `.../moe_dataset_training.py:53-115` — `position_moe_operator_facts` partitions rows by `moe_layer_ids` + `native_binding` (+ coverage/gathered rows), i.e. one recursion per partition.

Measured corroboration: 53 `Original MoE data` reads per case (39/41 inside the decode phase, ≈3.5 per decode group), all on the same file; each read is ~60-70 s. Qualified-input receipts give its size: `h200_32` decode `moe_kernel_only.csv.gz` = 1,256,095,392 B with 12,456 rows (prefill: 3.6 MB / 36 rows); `h200_64` = 1,190,444,946 B with 11,808 rows (prefill: 7.3 MB / 72 rows). The 4 measured gaps per decode group (one ~120 s plus three ~60 s, occasionally ~180 s) are exactly the positions of those reads.

The per-layer contract also enters the cache key (`prediction_model_registry.py:128-170`: config + model name + DataFrame hash + precision + measurement type + resolved layer contract), so each position group produces genuinely new keys: 143 creation calls are 143 distinct `(model, hash)` pairs, with zero duplicate keys. This is not a cache-key defect and not re-fitting identical work.

## Why 7200 s was far too small (position fan-out size)

`position_moe_operator_facts` yields one recursion per `(moe_layer_ids, native_binding)` partition. Calibration: prefill receipts give 2 partitions, and the log shows exactly 2 `Loading MoE data` messages per prefill family. Applying the same derivation to the decode receipts (row/partition counts only, no CSV load):

| Case | decode partitions (receipt-derived) | groups started | fraction started | mean decode group wall | observed |
| --- | --- | --- | --- | --- | --- |
| h200_32 | 692 | 11 (10 finished + 1 entered) | 1.6 % | 522 s | 5744 s |
| h200_64 | 328 | 12 (11 finished + 1 entered) | 3.7 % | 471 s | 5655 s |

Even the most conservative reading (all 692/328 groups distinct) means the decode stage alone needed roughly `692 × 522 s ≈ 361,000 s ≈ 100 h` / `328 × 471 s ≈ 155,000 s ≈ 43 h` at the observed rate, against a 7200 s cap. Group counts are derived from qualified-input receipts and are stated as an upper bound on remaining work; see limits below.

## Hypothesis verdicts

1. **Out-of-`_fit` work dominates and should appear as gaps/timed stages — partly true.** Gaps are 43.9 %/42.4 % of wall and 99 % of that is the per-group full-file MoE re-read; but fitting is still slightly larger (55.3 %/56.1 %). It is a two-term cost, not gap-only.
2. **Actual estimator CV fitting dominates — also partly true.** 143 estimator-bearing calls, ~28-30 s each, 99.9 % of all fit time. Both fits and reads scale with the same hidden multiplier: the number of decode position groups.
3. **Stall/error/wait unrelated to fit — not supported.** No `exception.txt`, no main-program traceback, no error status; all gaps ≥2 s contain a logged completed read, and every other gap is <1 s. The process was making steady, uniform progress until SIGTERM.

Root cause is the interaction: position-cyclic decode fan-out (hundreds of groups) × (full 1.2 GB CSV re-read + ~8 new per-contract fits per group).

## Exact final known stage and evidence limits

- h200_32: last completed call `step5_ffn_merge_kernel_count` (`e7075497`, decode, `KERNEL_ONLY`) at **12:33:43.380 Z**; last log line `INFO 20:33:43 prediction_family_trainers.py:211] Loading MoE data for decode from: .../h200_32/inputs02/decode/moe_kernel_only.csv.gz` (log local time = UTC+8); then **53.8 s** with no further log event until the kill at 12:34:37 Z.
- h200_64: last completed call `step5_ffn_merge_kernel_count` (`582e486b`, decode, `KERNEL_ONLY`) at **12:32:52.486 Z**; last log line the same `Loading MoE data for decode` at 20:32:52 local; then **105.1 s** of silence until the kill.
- Both states: `status=RUNNING`, `normal_initialization_complete=false`, **no `active_fit` key** (37 keys), `completed_fit_calls` 258/268, `estimator_fits_started=missing_key_fit_calls=143`, `completed_original_calls` 256/271. Cache: 143 `.pkl` + 143 `*_model_lock.file` per case, and every `.pkl` basename matches a completed row (`missing_files=0`, `unpaired_files=0`) — no orphaned/partial pickle from this run.
- Reading of "no `active_fit`": `run_recovery_init01.py:117-139` sets `state['active_fit']` immediately before `_fit_single_model` and pops it after the row is flushed. Its absence therefore places the kill **between a completed call and the next call's start**, i.e. inside the next group's MoE CSV read — not inside a fit and not in an exception handler.

Limits of this evidence:

- No stack sample at SIGTERM: the "inside `pd.read_csv`" statement is inferred from state timing, the last log line, the source order, and the fact that the expected `Original MoE data` line for that group never appears. It is not a captured traceback.
- Group counts (692/328) come from qualified-input receipts, not from the runtime grouping; the runtime could collapse some partitions if their contracts are identical, which would lower the remaining work. No runtime inventory of remaining groups exists.
- No per-thread CPU/IO sampling, so read cost is attributed from gap timing and log events, not from a profiler.

## `resource_tracker` tail warnings are teardown, not cause

Both logs end with 554 lines (278 traceback + 276 `UserWarning`) of `joblib/externals/loky/backend/resource_tracker.py:468: ... FileNotFoundError(2, 'No such file or directory')` naming `normal_init02/joblib/joblib_memmapping_folder_<pid>_*` directories.

- They begin at log line 5920 (h200_32) / 5963 (h200_64) — immediately **after** the last real line (5919 / 5962 of 6475 / 6518), reference the initializer's own pid, and describe temp memmapping folders that no longer exist.
- They carry no timestamps, so their wall-clock emission cannot be proven from the log. Their content (missing temp dirs) and placement are consistent with resource-tracker cleanup after the processes were terminated, not with a 30-minute fit failure; there is no main-program exception anywhere in either log.

## Prior cold/recovery receipts (recurrence check only)

`terminal01/receipt01.json` (prior generation, source `cabcff41`, root `d31_input_integration_20261031_01`) records the same outcome and the same phase:

- h200_32: `TIMED_OUT`, exit 124, 256 calls, 142 creations, 141 pickles, `active_fit` = `moe_gating_routing_topk` (decode, KERNEL_ONLY).
- h200_64: `TIMED_OUT`, exit 124, 271 calls, 147 creations, 146 pickles, `active_fit` = `moe_gating_routing_topk_kernel_count` (decode, KERNEL_ONLY).

Two generations, four independently launched cases, all ending in the decode position-cyclic MoE fan-out at ~140 creations. This is a recurring structural cost of the current configuration, not a one-off host event. (As the parent already noted, `original_completed_calls` 256/271 in the current state files are these prior receipts, not this run's counts.)

## Recommendation (recovery economics)

1. Do **not** re-launch the same initializer with the same 7200 s cap expecting completion. At the measured rate the decode stage needs 20-50× the cap (extrapolation ≈100 h / ≈43 h for h200_32 / h200_64, assuming constant per-group cost). Re-running simply repeats ~140 fits and ≈49 GB of redundant decode gzip parses per case (39 × 1.26 GB; 41 × 1.19 GB for h200_64) before hitting the same wall.
2. Treat the two timeout costs as one decision: per decode group ≈471-522 s, of which ≈238 s is unavoidable new fitting and ≈294 s is re-reading the same MoE file 3-4 times. Any plan that keeps `position_cyclic` fan-out and per-group `pd.read_csv` will pay both terms for every remaining group; a larger timeout alone is not an economic fix.
3. The 143 cached models are genuine, complete, and paired (143/143), but they cover prefill plus only ~2-4 % of the decode groups, so they cannot support a decode initialization. A warm-cache resume would save at most the ~66 min already spent fitting and none of the ~50 h+ of reload overhead.
4. If a bounded qualification is still required, the cheaper lever is functional, not temporal: load the decode MoE frame once and pass it into the position recursion instead of `pd.read_csv` per group (source point: `prediction_family_trainers.py:138-144`, with `_load_moe_df` at `profiling_dataframe_loaders.py:624`). That is a code change and needs separate authorization; it is named here only because it is the only term large enough to change the outcome.
5. Until then, classify both cases as `TIMED_OUT` (exit 124) with no completion claim and no ETA guarantee: unmeasured inputs include the true runtime group count, whether later groups collapse onto identical contracts (skipping fits), and host I/O variance.

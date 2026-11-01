# D31.11b KERNEL_ONLY data rebuild

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record verified inputs, completed PREFILL exports/consumers/fits and width64 analysis; two DECODE analyses and final acceptance remain in progress. |
| 2026-11-01 | Preserve server-restart FAILED01, verify five complete original analyses, prove exact stdout-pipe red/green, and launch missing DECODE postprocessing with regular-file output and independent execution02. |
| 2026-11-01 | Complete execution02, exact split/scope statistics, four-family identity/cache/heldout checks, unchanged-input verification and selected evidence archive; mark runtime/global coverage and cause-A native gates UNVERIFIED. |

## Scope and current result

COMPLETE for the CPU-only KERNEL_ONLY rebuild and its stated data/model acceptance checks. Recovery execution02 finished at `2026-11-01T09:13:11.336559Z`, all 11 recorded commands exit 0. Five generations only, from clean detached `fb55acce1f0ae735493ceff82967d435dd88baf9`; no repository source edit, commit, GPU/platform/cloud/SSH operation, or raw-file modification. The two PREFILL CUDA_EVENT generations and their 10 cause-A keys are excluded. Task ID: `D31.11b-postprocess-recovery01`; parent `progress.md` is untouched. This is evidence production, not numerical-admission approval.

- Scratch root: `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/` (`NEW`).
- Evidence: `evidence/d31_11b_rebuild_20261101_01/` beside this task report.
- Source/PYTHONPATH: `/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild/` (`CLEAN`).
- Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 3.10.6; numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.7.2. Concrete `frontier.config` import resolves inside CLEAN.
- Every child: `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, address-space limit `31457280 * 1024` bytes (equivalent to `ulimit -v 31457280`).
- Host preflight: `free -g` reports 99 GiB available; `df -h /data/ycfeng/tmp` reports 146 GiB free. Five analyses run concurrently; no restored/original files are copied or rewritten, only symlinked into `NEW/artifacts/<generation>/<split>/moe/compute/h200/stepfun-ai/Step-5-Preview/`.

## Expected versus observed

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Clean source | HEAD fb55acce; no changes | Exact HEAD; empty `git status --porcelain` | PASS |
| Input integrity | 10 CSV SHA/bytes/rows match original collection | 10/10; 14,948,240,228 bytes; original argv and frozen JSON paths verified | PASS |
| H20032 PREFILL analysis | exit 0; policy 0.05 / 0.010 ms / 0.001 ms | exit 0; 194.947 s; exact policy | PASS |
| H20064 PREFILL analysis | exit 0; same policy | exit 0; 259.314 s; exact policy | PASS |
| H20064 DECODE width64 analysis | exit 0; same policy | exit 0; 616.844 s; all 3,024 train/heldout observations admitted; exact policy | PASS |
| H20032 DECODE analysis | exit 0; same policy | exit 0; 4,677.011 s; 15,288/15,288 observations admitted; 63 fitted partitions; duration/count cache 126 files | PASS |
| H20064 DECODE analysis | exit 0; same policy | exit 0; 3,671.778 s; 14,616/14,616 observations admitted; 49 fitted partitions; duration/count cache 98 files | PASS |
| Original analysis/postprocess processes | No unfinished or conflicting original jobs before recovery | All eleven captured original PIDs absent; all summary/observation/prediction/cache inventories complete | PASS |
| Original postprocess execution01 | Complete postprocess | FAILED at first status print after analysis wait: `BrokenPipeError(32, 'Broken pipe')`, `commands=[]`; original receipt preserved byte-for-byte | FAIL, PRESERVED |
| Cheap exact pipe-seam regression | Reproduce exact bug, then regular-file fix | 3/3 RED exit 1 at actual line 71; 3/3 GREEN exit 0, exact retained status text, no workload rerun | PASS |
| Recovery invocation | Regular stdout/stderr before detached spawn; independent receipt | Supervisor 449451, launcher 449433; fd 0 `/dev/null`, fds 1/2 regular execution02 log; actual first status output retained | PASS |
| H20032 PREFILL whole-cell export | restore qualified cells, preserve fields | 33 → 36 cells; consumer PASS; 42 applicable observations; 3 single-kernel training admissions | PASS |
| H20064 PREFILL whole-cell export | restore qualified cells, preserve fields | 69 → 72 cells; consumer PASS; 84 applicable observations; 3 single-kernel training admissions | PASS |
| H20032 PREFILL fit | COMPLETE; heldout not trained | 7/7 fitted; 42/42 qualified/supported; max relative error 1.515823% → 1.515823% | PASS |
| H20064 PREFILL fit | COMPLETE; heldout not trained | 7/7 fitted; 84/84 qualified/supported; max relative error 3.109265% → 2.596544% | PASS |
| Exact single-kernel population | Every branch row: 1 kernel, median < 0.010 ms, exact std ≤ 0.001 ms | 712 train + 69 heldout operator rows, all source_local; every exact mean/std/median/count matched raw CSV | PASS |
| Cause-B keys | H20032 14/14 + H20064 5/5 whole cells retained | 19/19 named keys, every excluded cell restored; old cells preserved | PASS |
| Cause-A exclusion | No CUDA_EVENT rebuild or new cause-A recovery | 0/10 cause-A keys rebuilt; 10/10 remain out of scope; prior CUDA_EVENT receipt hashes unchanged | PASS for exclusion; native gates UNVERIFIED |
| H20064 DECODE assembly | Re-derived counts and unchanged width64 substitution | Cells 11,431 → 11,808; applicable observations 12,819 → 13,776; rejected cells 377 → 0; 49 selected/7 replaced partitions and 1,176 heldout rows unchanged | PASS |
| DECODE exports/consumer/fits | Two exports, consumer PASS, fits COMPLETE | H20032 12,278 → 12,456 cells; H20064 11,431 → 11,808; both consumer PASS and fits COMPLETE | PASS |
| Train/heldout separation | No shared IDs or promoted rows | Four selected families have ID overlaps 0; heldout promotion/unpaired/count mismatches all 0 | PASS |
| Whole-cell/native geometry | No source-field, binding or full gathered-width reinterpretation | Old cells retained, original row fields unchanged, frozen source-frame sums and paired native metadata match every selected width | PASS for measured inputs |
| Duration/count identity | Same method/native binding/width/selected-layer/feature schema | 126/126 model pairs and persisted count companions match | PASS |
| Cache preservation/refits | Exact-hash reuse; never mutate seed origins | 93/126 duration and count hash hits; 33/126 misses for both, all H20064 DECODE; 674 recorded seed-file SHA values unchanged | PASS |
| Final preservation | Completed work and raw files unchanged | 126 protected analysis/PREFILL files unchanged; 10/10 symlinked raw CSV SHA/bytes reverified, 14,948,240,228 bytes; FAILED01 unchanged | PASS |

## Exact admission populations and statistics

These are **operator-observation rows in source_local scope**, not physical-cell counts or all profiling rows. Raw five-generation train/source_local denominator is 7,370 rows, with 712 newly admitted; heldout/source_local is 530 rows, with 69 newly admitted. All-scope raw train rows are 30,954 and are not the cause-B denominator. All 781 branch rows have 20 samples, kernel_count 1, CV > 0.05, median < 0.010 ms and exact std ≤ 0.001 ms.

| Raw generation | New train rows | New heldout rows | Maximum exact std (ms; train+heldout) | Maximum median (ms) |
| --- | ---: | ---: | ---: | ---: |
| H20032 PREFILL KO | 3 | 3 | 0.00040194794128095747 | 0.003104 |
| H20032 DECODE KO | 178 | 18 | 0.0004926534278780571 | 0.009120 |
| H20064 PREFILL KO | 3 | 3 | 0.00039181971300586703 | 0.0031195 |
| H20064 DECODE original KO | 449 | 40 | 0.0005485747237159221 | 0.009088 |
| H20064 DECODE width64 KO | 79 | 5 | 0.0004813259680299829 | 0.005872 |
| Total | 712 | 69 | 0.0005485747237159221 | 0.009120 |

Actual **train-only** std statistics for 712 rows, displayed in microseconds: min 0.102863, Q1 0.233356, median 0.303733, Q3 0.354425, p95 0.440501, p99 0.479997, max 0.548575. The 69 heldout rows have min 0.111918 and max 0.515656 µs. All-branch medians range 1.9355–9.120 µs. Quantiles use linear interpolation at `(n−1)p`; unrounded per-case/role/operator/split statistics are in `recovery01/admission_stats05.json`, and every newly admitted row is in `recovery01/newly_admitted_rows05.csv`.

The original `d31_causeb_options_20261101_01/report01.md:43` gave R1 704 guaranteed / 710 proxy / 712 possible and R2 712. Actual R2 restores all 712 raw train/source_local failures, matching the requested 704–712 comparison band's upper bound. No proxy std is presented as an observation.

Width64 substitution selects four export families from the five raw generations: **567 new training operator rows in 561 newly retained physical cells**, and 55 newly admitted selected heldout operator rows. The remaining 145 raw training and 14 raw heldout admissions belong to replaced/unselected generation slices; they are not extra exported training data. Selected source_local denominators are 6,770 train and 490 heldout rows. H20064 DECODE raw totals are 528 train/45 heldout; its selected totals are 383/31. Its selected training admissions are 349 gating + 34 quantize rows. Heldout rows are never promoted.

## Four-family heldout, IDs and paired caches

All values below are KERNEL_ONLY. Old qualified populations can be smaller than the new population; native measured actual fields and heldout identities are unchanged.

| Family | Train / heldout input IDs (overlap) | Qualified heldout old→new | Supported heldout old→new | Max relative error old→new | Fitted pairs | Duration/count hash hits / refits |
| --- | --- | --- | --- | --- | --- | --- |
| H20032 PREFILL | 1 / 1 (0) | 39→42 | 37→42 | 1.515823%→1.515823% | 7/7 | 7 / 0 |
| H20032 DECODE | 346 / 18 (0) | 738→756 | 738→756 | 4.543968%→4.470881% | 63/63 | 63 / 0 |
| H20064 PREFILL | 1 / 1 (0) | 81→84 | 81→84 | 3.109265%→2.596544% | 7/7 | 7 / 0 |
| H20064 DECODE | 164 / 14 (0) | 1,145→1,176 | 1,138→1,176 | 7.347796%→9.090909% | 49/49 | 16 / 33 |

All 2,058 selected native heldout observations are supported. No rejected/unavailable/unpaired rows or kernel-count mismatches remain. Actual duration is nonzero in all 2,058 rows; relative error would be undefined when actual is zero, not substituted with zero.

Worst-relative-error witnesses, in milliseconds (`actual`, `prediction`, `absolute error`): H20032 PREFILL `(0.0108625, 0.01102715625, 0.00016465625)`; H20032 DECODE `(0.014928, 0.01426058695652174, 0.0006674130434782596)`; H20064 PREFILL `(0.0149285, 0.014540875, 0.000387625)`; H20064 DECODE `(0.002112, 0.002304, 0.000192)`. The last is width64 source_local quantize on `h200_64_decode_02319_heldout_source_order`, group `3-87`. Exact strings/identities are retained in `recovery01/final_acceptance02.json`.

Cache distinction: both duration and count have 93 exact model-hash cache hits and 33 misses/refits; no refit occurs during final evidence checks. All reused hits select rebuilt-analysis seeds under the existing analysis-first seeding mechanism. 63 selected hash pairs also exist in the prior qualified cache (5/45/5/8 by family); `--seed-cache` remains used. All 674 seed origin hashes are unchanged. All 93 reused standalone count files remain byte-identical to their seeds, whereas reused duration files are reserialized after pairing/support annotation and are not byte-identical. This is not reported as byte preservation of duration copies: `_fit_single_model` returns the cached estimator at `prediction_family_trainers.py:1791–1821`; `_train_single_model` attaches physical/support receipts and stores the duration cache at `1688–1703`. Paired native/selected-layer/feature identities remain 126/126 valid. Evidence: `recovery01/cache_verification03.json`.

## Commands and retained execution evidence

1. `timeout 300s $PY -B <evidence>/preflight01.py` (exit 0). `preflight01.json` records all original and new argv, frozen input/options hashes, raw source hashes, counts and symlinks.
2. Five independent `$PY -B <evidence>/run_analysis01.py <generation>` background jobs. Each executes `timeout 7200s $PY -u -B $CLEAN/tests/integration/step5_pd/moe_curve_analysis.py --artifacts-root $NEW/artifacts/<generation> --train-inputs <verified train JSON> --heldout-inputs <verified heldout JSON> --predictor-options <verified options> --output-dir $NEW/results/<generation>/analysis01 --device h200 --attention-tp 8 --dp-size 2|4 --role PREFILL|DECODE --expected-samples 20 --max-cv 0.05 --single-kernel-median-ms 0.010 --single-kernel-max-std-ms 0.001 --training-jobs 4 --methods KERNEL_ONLY`. Exact commands and exit/wall times are in each `NEW/results/<generation>/collection.json`; logs are `analysis01.log` there.
3. `$PY -B <evidence>/run_single_export01.py <PREFILL generation>` for each completed PREFILL case (both exit 0). Per-case checker, consumer and fit commands/logs are in `NEW/case_runs01/<case>/prefill/`; the consumer script is exclusively the task-memory copy in CLEAN.
4. Every fit uses `timeout 7200s $PY -u -B $CLEAN/tests/integration/step5_pd/moe_qualified_models.py --input-receipt <new receipt> --output-dir $NEW/models01/<case>/<role>/KERNEL_ONLY --training-jobs 4 --seed-cache /data/ycfeng/tmp/d31_gate_physical_20261031_01/models01/<case>/<role>/KERNEL_ONLY/KERNEL_ONLY/cache`. Completed baseline paths/hashes and old errors are recorded in `baseline01.json`.
5. Original `$PY -B <evidence>/run_postprocess01.py` ended FAILED before any downstream command. Original `NEW/postprocess_execution01.json` and available launcher output are preserved under `<evidence>/recovery01/`; the original script snapshot is `run_postprocess01_original.py`. Original launcher outputs are empty; no original traceback is available.
6. Cheap reproduction: `timeout 30s $PY -B <evidence>/recovery01/pipe_seam_repro01.py red` (expected exit 1, actual 3/3 exact BrokenPipeError), then the same command with `green` (exit 0, 3/3 pass). Only stdout destination changes; no analysis or fit executes. Details and actual reproduction traceback: `recovery01/diagnosis01.md` and `red[1-3].stderr.log`.
7. Recovery command: `$PY -B <evidence>/recovery01/launch_recovery02.py` launches `$PY -u -B <evidence>/run_postprocess01.py` with `cwd=CLEAN`, fixed `PYTHONPATH=CLEAN`, stdin DEVNULL, retained stdout opened before `Popen`, stderr STDOUT, and `start_new_session=True`. The launcher itself also uses a retained regular output file. It waits for the actual child exit, not status polling. Recovery receipt: `NEW/recovery01/postprocess_execution02.json`; output: `NEW/recovery01/postprocess_execution02.log`; launcher receipt/log: `NEW/recovery01/launch02.json`, `launcher02.log`. Exact downstream argv/PIDs/exits remain in execution02.
8. Read-only gap check: `timeout 180s env PYTHONPATH=$CLEAN TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u -B <evidence>/recovery01/final_acceptance01.py`. Successful corrected check exits 0 in 5.837 s, peak RSS 192,140 KiB, address-space cap 30 GiB; new output `final_acceptance02.json`. It reads saved observations/frozen JSON/receipts/caches only: no analysis/export/consumer/fit/runtime rerun.
9. Additional bounded read-only commands are retained in `recovery01/final_commands01.json`: raw/protected-file SHA final check (timeout 300s, streaming 8 MiB blocks), per-kind cache hit/byte check (timeout 60s), source-scope population and train/heldout std tables (timeout 30s each). Their new outputs are `final_preservation01.json`, `cache_verification03.json`, `scope_populations04.json`, `admission_stats05.json`, `newly_admitted_rows05.csv`; each records its reason and actual results. No repository code is edited.
10. `timeout 60s $PY -B <evidence>/archive_evidence01.py` exits 0: 67 selected files, 35,400,877 bytes, no raw CSV or model-cache copies. `retained_index01.json` lists exact sources/evidence/SHA/bytes. Final records are also copied to ignored task files beneath `CLEAN/task_memory/task_2026-10-15_step5_preview_h800/`; `recovery01/b_archive_index01.json` records the mirror. Full raw CSVs and weights remain referenced under NEW, not duplicated into task records.

Recovered DECODE fit process times: H20032 396.169 s; H20064 2,540.466 s, launched concurrently. Total recovery supervisor wall time is 3,909.805 s, including verification/export/consumer work. All original and recovered process PIDs are terminal; no original analysis or PREFILL work was restarted.

## Scripts and assertions

The five requested script copies exist in `NEW/scripts/` and the evidence directory. `script_diffs01.json` and `*.py.diff` record minimal changes from originals: new paths, per-generation selection for parallel completed cases, receipt `quality_policy` stamping, and external independently derived assembly counts. None of the original assertions are removed. `prepare_assembly.py` reads independently derived `NEW/assembly_expected01.json`, preserving both old/new counts and the unchanged selected/replaced partition and heldout assertions. Both export scripts stamp the analysis summary policy; the assembly verifies both generations have the same policy.

Recovery changes the existing supervisor only at its execution receipt path, recovery metadata and final evidence copy (`recovery01/run_postprocess01_recovery.diff`). No generic exception suppression, fallback, retry, or alternate orchestration is added. `recovery01/artifact_preflight01.json` protects 126 files covering all completed analysis tables/summaries plus completed PREFILL exports/consumers/fits/caches. `live_fd_check01.json` proves the real recovered supervisor owns regular stdout/stderr and the first formerly failing print passed. FAILED01 SHA256 remains `ee4d1a836106086b35a7e5b5969099b9886b5ba71bed8623901b8920866711ca`.

## Resolved auxiliary failures and verification limits

Resolved auxiliary probe failure: a first environment-only check attempted `Path(frontier.__file__)` and raised `TypeError` because `frontier` is a namespace package (`__file__ is None`). The concrete `frontier.config.__file__` recheck passed, with all 13 staged/evidence script copies byte-identical and AST-valid. No analysis, input, export or fit changed or reran. Evidence: `environment_scripts01.json`.

The final read-only gap check first failed because its own assertion guessed `expert_group` instead of the actual `dp_gathered` scope. A cheap receipt-only red/green confirmed the exact label error; the old source/failure and minimal strict-assertion correction are retained in `recovery01/final_check_scope_failure01.md`, `scope_probe01.json`, `scope_probe02.json`, and `final_acceptance_scope_fix01.diff`. Only that assertion/output path changed; no assertion was removed and no workload reran. The corrected full saved-artifact check passes.

**UNVERIFIED:** global actual-position coverage, runtime routing, clean G/E/E2E fidelity, and cause-A native gates. The separately passed parent CPU source gate does not substitute for these, and its main/clean revisions were not imported into this fixed B rebuild. No runtime price publication, operational/GPU action or numerical-admission approval is claimed. Per-family measured operator fits and restored missing keys are not proof of global runtime coverage. Self-check records: D1–D7 CLEAR, no S1–S6 defect; completion checkpoint is `recovery01/checkpoint02.md`.

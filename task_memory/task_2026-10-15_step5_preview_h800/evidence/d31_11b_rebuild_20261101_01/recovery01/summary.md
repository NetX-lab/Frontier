# D31.11b-postprocess-recovery01 completion archive

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Archive CPU-only recovery and saved-artifact acceptance, with explicit deferred runtime/native gates. |

## Outcome

The original supervisor failed at its first post-analysis stdout print after the launcher pipe reader disappeared. FAILED01 is unchanged. The real print was reproduced 3/3 with a dead pipe and passed 3/3 with preopened regular stdout. The existing supervisor was resumed with a distinct execution02 receipt, regular stdout/stderr before detached spawn, unchanged guards and fixed clean source `fb55acce1f0ae735493ceff82967d435dd88baf9`.

Execution02 completed at `2026-11-01T09:13:11.336559Z`, all 11 recorded commands exit 0. Five original analyses and both PREFILL packages were reused, never restarted. Missing DECODE exports/consumers/fits completed; original CSVs, analyses and prior caches are unchanged.

## Observed acceptance

- R2 exact policy 0.05 / 0.010 ms / 0.001 ms in all five analysis summaries and four receipts/consumers/fits.
- Newly admitted raw train/source_local operator rows: H20032 PREFILL 3, DECODE 178; H20064 PREFILL 3, DECODE original 449 plus width64 79. Total 712, matching the 704–712 band's upper bound and the original R2 712 estimate. Raw heldout total 69; all branch rows kernel_count 1 with exact qualifying std/median.
- Actual train std min/median/p95/max: 0.102863 / 0.303733 / 0.440501 / 0.548575 µs. Exact per-split/operator values and every admitted row are retained.
- Four selected exports: 567 new training operator rows in 561 added cells; 55 new selected heldout rows. Cells H20032 PREFILL 33→36, DECODE 12,278→12,456; H20064 PREFILL 69→72, DECODE 11,431→11,808. The H20064 width64 replacement rule and complete measured native widths/bindings are unchanged.
- Cause-B 19/19 keys restored (H20032 14, H20064 5). Cause-A 0/10 rebuilt, previous CUDA_EVENT receipt hashes unchanged.
- Selected train/heldout input IDs by family: 1/1, 346/18, 1/1, 164/14; overlaps and heldout promotions all 0.
- Consumer 4/4 PASS; 126/126 fitted paired duration/count identities. Exact duration/count cache hits 93 each, refits 33 each (H20064 DECODE only); 674 seed source SHA values unchanged. Reused count copies 93/93 byte-preserved. Duration copies are reserialized after native support pairing, so no byte-preservation claim is made for those copies.
- Native heldout support 42/42, 756/756, 84/84, 1,176/1,176; total 2,058/2,058. New maximum relative errors 1.515823%, 4.470881%, 2.596544%, 9.090909%; prior values 1.515823%, 4.543968%, 3.109265%, 7.347796%. Count mismatches/unpaired/unavailable rows 0. Zero-actual duration rows 0.
- Final protection: 126 completed analysis/PREFILL files unchanged; 10 raw CSV SHA/bytes reverified, 14,948,240,228 bytes. Fixed B code/worktree remains unchanged, all original/recovery PIDs terminal.

## Exact deliverable paths

Primary task: `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/`.

- Report: `test_report_2026-11-01_d31_11b_rebuild.md`.
- Evidence root: `evidence/d31_11b_rebuild_20261101_01/`.
- Complete execution/log: `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/recovery01/postprocess_execution02.json` and `postprocess_execution02.log`.
- Final targeted checks: evidence `recovery01/final_acceptance02.json`, `cache_verification03.json`, `scope_populations04.json`, `admission_stats05.json`, `newly_admitted_rows05.csv`, `final_preservation01.json`, `final_commands01.json`.
- Original full verdict/cell/fit checks: evidence `analysis_verification01.json`, `assembly_expected01.json`, `export_verification01.json`, `fit_verification01.json`.
- Selected archive: `retained/` and `retained_index01.json` (67 files, 35,400,877 bytes; no full raw CSV or model-cache copies).
- B ignored-file mirror: `/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild/task_memory/task_2026-10-15_step5_preview_h800/`, indexed by evidence `recovery01/b_archive_index01.json`.
- Qualified inputs/models: `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/{h200_32,h200_64}/{prefill,decode}/` and corresponding `models01/` directories.

## Limits and resolved failures

Original traceback/historical pipe fd snapshot is unavailable; preserved FAILED01 plus real-print red/green and actual recovered fd evidence establish the bounded diagnosis. The final auxiliary check initially guessed `expert_group`; a receipt-only red/green corrected that to real `dp_gathered` without relaxing assertions or rerunning work. Both failures and original scripts/diffs remain archived.

UNVERIFIED outside scope: global actual-position coverage, runtime routing, clean G/E/E2E fidelity and cause-A native gates. The separate parent CPU source gate is not substituted for them. This archive is evidence production, not the primary numerical-admission decision. No parent progress edit, simulator/runtime edit, commit, GPU/platform/cloud/SSH operation or further delegation occurred.

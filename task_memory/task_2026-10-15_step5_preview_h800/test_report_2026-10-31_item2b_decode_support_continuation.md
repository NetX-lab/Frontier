# D31 Item 2b original decode collection and subsequent source support — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify the sole CPU continuation for the original decode results, preserving clean core imports and whole profile generations; actual native results remain pending. |

## Result and acceptance boundary

The two original decode jobs remain Running in the local personal StepMind snapshot at 2026-10-31T05:09:13Z. H20032 `exp-1031-120144-070196` has a collected training prefix of 6943/12456; H20064 `exp-1031-120144-176857` has 7511/11520. These are progress observations, not accepted CSV counts or timing results. Their original supervisor PID1352257 and sole collector PID1468449 remain alive. No GPU job is submitted, stopped, duplicated or replaced.

The sole subsequent CPU consumer is session15393. Its exact PID and live waiting state are retained in `evidence/d31_item2b_decode_support_20261031/launch_receipt02.json`. It waits for the original per-package `collection.json` to show ANALYSIS_COMPLETE, exit0, Succeeded and creator i-fengyicheng. It performs no collection, download, fit or GPU control. Its current status is WAITING_FOR_ORIGINAL_COLLECTOR; there is no new numerical admission, support PASS, position schedule coverage or G/E result.

Once an original decode analysis completes, it selects complete existing fitted model generations: H20064 PREFILL CUDA_EVENT uses the whole reviewed follow-up; PREFILL KERNEL_ONLY uses the original collection; DECODE KERNEL_ONLY uses the corresponding original decode collection. H20032 uses its original collections throughout. The temporary index references fitted model files with symlinks, without modifying their bytes. It never merges best rows across generations or promotes held-out rows. The existing `moe_curve_coverage.py` checks both roles; the resulting receipt reports PREFILL and DECODE counts separately. Existing PREFILL failures are retained as their original issues, not interpreted as new decode failures. All results remain diagnostic support evidence pending review.

## Commands and environment

Local temporary root: `/data/ycfeng/tmp/d31_decode_support_20261031_01`. The consumer and coverage entry are retained byte-for-byte in the matching evidence directory. The unchanged coverage entry has SHA256 `af0138d3923ab28a35e3741c694c6a56733a9aad2f20739ca9775d9dec343b49`. Native fits remain the responsibility of the original collector.

The actual clean core checkout and coverage subprocess CWD are `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`. Runtime Python is `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, version3.10.6. The supervisor consumer uses `python3`, also3.10.6. Both use virtual-memory limit31457280KiB and temporary storage under `/data/ycfeng/tmp`; coverage has one BLAS/OMP thread and a7200-second timeout. The CPU wait has a21600-second internal limit and a22000-second external timeout. Auxiliary errors never call a GPU or collector control path.

Launch from the main worktree:

```bash
ulimit -v 31457280
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 22000s python3 -u -B /data/ycfeng/tmp/d31_decode_support_20261031_01/continue_support02.py > /data/ycfeng/tmp/d31_decode_support_20261031_01/continuation02.log 2>&1
```

Each future coverage command and actual start/end/exit result will be written to `<root>/<case>/command_receipt.json`. Its command is the existing CLI with `--inventory-dir <original_source02> --analysis-dir <temporary_model_index> --cache-root <temporary_model_index> --output-dir <case>/support01`. The consumer invokes no model-training function. `state01.json` is the live consumer state; the original collector's submission/collection state remains independent.

## Verification and retained failure

Expected/current checks: syntax and actual runtime import PASS for both task scripts; unchanged coverage bytes PASS; actual clean CWD/import matches PASS; both current analyses correctly return WAITING rather than start support PASS; exactly one consumer PID alive PASS; original collector/supervisor alive PASS; repeated fits0 and GPU control operations0 PASS. Actual support and native numerical results are PENDING, so no passing accuracy claim is made. Source core is unchanged and completed77/77 fidelity plus519/519 cache equality are reused.

Preflight found that the clean16d83e79 checkout does not contain the later-added task coverage entry. The first idle CPU consumer was stopped before any support action, and its original script/waiting state are retained. The correction copies the unchanged current entry to task tmp and keeps core imports/CWD on16d83e79. A stdin import probe initially ran from the main worktree and failed its clean-CWD assertion; the exact AssertionError is retained. The probe was rerun from the actual coverage CWD and passes. No model, GPU, original collector or raw evidence is changed by this correction.

This preflight establishes a ready, bounded CPU continuation only. Native CV/count/held-out findings, review of actual support, remaining L2/PREFILL gaps, compatible production inputs, actual position-priced scheduling, routing review and clean G/E remain unfinished. D31.5 and D31.10 are unchanged; queue2, cadence off, collective B unchanged and deferred topics remain.

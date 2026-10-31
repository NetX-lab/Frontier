# D31 Item 2b native collection — 2026-10-31

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Preserve terminal identities, actual native observations and CSV reader recovery. |

The local personal StepMind API snapshot at2026-10-31T04:12:10Z verifies six Succeeded packages and two Running decode packages. All eight creator, pinned image, H200, step_main, non-preemptible and frozen NFS identities pass. Two decode launchers remain alive; no GPU stop or resubmission occurred. Submission details remain in test_report_2026-10-31_item2b_direct_submission.md.

The old CPU collector failed while reading provenance fields larger than Python's default131072-byte CSV limit. Retained original files reproduce the cause. Recovery sets csv.field_size_limit(sys.maxsize), retains the original failure state, replaces only the idle CPU collector and reuses existing downloads. Current sole collector: tool7958/PID1468449; supervisor: tool58068/PID1352257. The committed earlier collector remains historical; the recovered script is retained in evidence/d31_item2b_collection_20261031/collect_completed01.py. No native CSV bytes changed.

| Observation/check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| L2 native physical rows | P4+4,D18+18 |44/44 | PASS |
| L2 cloud/local SHA256 | Four equal hashes |4/4 | PASS |
| L2 valid positive duration statistics | All observations |264/264 | PASS |
| L2 repeated sample counts | Target20; producer semantics verified before admission |>=20 all; embedding40/21 | Admission pending |
| L2 coefficient of variation |<=0.05 per operator observation |170/264 pass;94 fail | Partial; no table admission |
| L2 KERNEL_ONLY kernel count | Positive integer |132/132 | PASS |
| L2 CUDA_EVENT kernel count | Report actual evidence only |Not exported by existing timer | UNVERIFIED |
| H20032 P CUDA_EVENT physical cells | Frozen train/held-out inventory |108 | PASS |
| H20032 P CUDA_EVENT analysis | Sample20,CV<=0.05,valid statistics/count |113/126 admitted observations | Partial |
| H20032 P CUDA_EVENT held-out support | Explicit unsupported queries remain rejected |76/84 inside;8 exact source-local keys rejected | Partial |
| Estimated active/non-exact ordered-count held-out evidence | Needed for corresponding prediction claim |0/0 | UNVERIFIED |

Six completed packages: both L2 and four PREFILL MoE. Running packages: H20032 decode exp-1031-120144-070196 and H20064 decode exp-1031-120144-176857. Source/device evidence shows host driver570.124.06, NVIDIA H200 and torch2.13.0+cu130; original snapshot and private worker logs identify exact jobs. Observations are operator measurements, not whole-step prices.

Commands/environments: the original collector/analysis command is preserved verbatim per result collection_checkpoint01.json. It uses /data/ycfeng/tmp/stepmind-env/bin/python (Python3.10.6,brainpp2.8.6), sequential timeout7200s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python, clean16d83e79, original options05, expected-samples20,max-cv0.05,training-jobs4 and OMP/BLAS threads1. Collector soft virtual-memory limit31457280KiB. The fresh inspection loaded personal credentials without printing them and ran:

```bash
ulimit -Sv 31457280
export STEPMIND_BACKEND=rjob PYTHONPATH=/data/ycfeng/steptron PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp
timeout 90s /data/ycfeng/tmp/stepmind-env/bin/python -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/inspect_snapshot01.py
```

Expected exact identity and truthful terminal state, actual8/8 PASS. A targeted quality reader uses csv.field_size_limit and retains every rejected observation with its reason; all13 H20032 P CUDA_EVENT failures are CV failures. Support rejects are the same source-local physical/live key requirement from the runtime. No scaled/fabricated timing, input publication, routing switch or new G/E result. Keep original finite BF16 active error12.6176%, queue2, cadence off and B unchanged. Default77/77 fidelity and519/519 cache equality remain from the last code change and were not rerun.

Retained evidence: evidence/d31_item2b_collection_20261031/retained_files01.json. Large raw CSVs remain at the exact personal cloud paths in each collection receipt, with matching local copies while analysis is active. L2 numerical admission is under independent Codex review. Next: collect the original remaining analyses, decide only qualified operator inputs, establish measured support and the actual position-priced schedule before routing review and clean G/E.

# Item 2b H20064 supplement collection — 2026-10-31

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Collect completed original H20064 stages and preserve direct eight-package submission plan. |

Original coverage and CPU continuation completed on October 30. This report collects those existing results; it does not repeat their execution. Source is clean `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`.

| Package | Training inputs | Held-out inputs | Training cells | Held-out cells | Original dry runs |
| --- | ---: | ---: | ---: | ---: | --- |
| prefill_cuda_event | 1 | 2 | 72 | 144 | 2/2 PASS |
| prefill_kernel_only | 1 | 1 | 72 | 72 | 2/2 PASS |
| decode_kernel_only | 160 | 14 | 11,520 | 1,008 | 2/2 PASS |

Totals: 162 training inputs, 17 held-out inputs, 12,888 planned cells. Coverage: 275,640 queries, 101,624 supported, 6,064 unique missing queries. All three original selection/build/verify sequences exited0; commands, cwd, environment, timestamps and logs are copied verbatim into `evidence/d31_item2b_h20064_supplement_20261031/original_receipts/`. The original verifier used runtime Python3.10.6; offline_site targets the Python3.12 worker.

Collection command, from step5-preview:

```bash
ulimit -v 8388608
timeout 60s python3 /data/ycfeng/tmp/d31_direct_profiling_20261031_01/prepare_archive01.py
```

Collection acceptance: original STAGES_VERIFIED; 3/3 passing verification receipts; 6/6 passing original dry runs; cell counts match; selected input JSON equals each frozen train/held-out input; eight manifest hashes/resources match the ready list; eight local submission receipts absent. All pass. File hashes and exact archive paths are in collection_receipt01.json. No inventory, coverage, stage build, dry run, fit or 77/77 matrix was repeated.

The user explicitly replaces Pi with direct current-session execution. `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/ready_packages01.json` preserves eight existing packages, each1H200/8CPU/32GB/step_main/non-preemptible, total8 GPUs within64 authorization. No platform operation is claimed by this collection. Exact platform duplicate inspection precedes once-only submission.

Limits: no new native timing or G/E result; count/sample/CV <=5% and native held-out support are pending. P CUDA_EVENT and D KERNEL_ONLY lack non-exact active candidates; estimated accuracy remains unverified. Finite BF16 active error12.6176% stays visible. Cadence off, collective B unchanged, queue2 and D31.10 remain mandatory.

Personal Python API preflight at 2026-10-31T04:00:37.397076Z, from kun-workspace-vgen2: 284 creator-filtered records examined, zero matching package EXP_ID values, zero local submission receipts, zero observed active personal/task H200 GPUs; eight requested GPUs fit the64 limit. Receipt: platform_preflight01.json. This read does not reserve resources or prove execution.

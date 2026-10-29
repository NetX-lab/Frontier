# D31 Item2b stage04 submission and collection

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Confirm the existing stage04 submission and resume collection. |

## Observed result

Submission/identity PASS; measurement acceptance TODO. Stage04 has one exact job,
`exp-1030-042456-955638`, created October29 at20:24:57UTC (October30,04:24:57HKT).
It follows verified environment commit c0523add and uses clean source16d83e79.
The four producers target2304 cells in separate train/held-out CSVs.
Prior7733-file verification and four actual CLI dry runs are reused, not repeated.

Creator is i-fengyicheng;1 replica x1 H200,8 CPU,32000Mi,step_main,non-preemptible.
NFS source100.96.128.195 points to
`/data/ycfeng/tmp/step5_item2b_curves_20261029_04/stage`.
Cloud output is
`/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_04`.
The image digest remains f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee.

Original Pi56087 (`d31-item2b-curves-submit-1029d`) and launcher3425084 remain active.
The retained snapshot at 2026-10-29T20:28:34.695387+00:00 reports Pending/insufficient H200 quota, no replicas,
launcher_alive=true and no read errors. This is a dated observation, not a terminal
result. Read the original ops/status_latest.json and result.json before continuing.
No duplicate submit, stop, simulator edit or fidelity rerun occurred.

## Evidence and next check

Selected receipts: `evidence/d31_item2b_curves_stage04_20261029/`.
Exact launcher command is recorded in submission.json; the original Pi prompt and
four producer commands remain under the stage04 root. Environment/import/CLI
validation is in test_report_2026-10-29_item2b_env.md.

Continue the original Pi and preserve launcher lifetime. Verify worker/native
identity, terminal success, all four CSVs, repeated samples/CV<=5%, paired integral
counts and empty-local/all-dummy partitions. Train only on admitted training rows;
report held-out values/errors/domain membership independently. Limited DECODE DP4
inputs cannot establish canonical coverage. D31.10 and rejected cadence remain.

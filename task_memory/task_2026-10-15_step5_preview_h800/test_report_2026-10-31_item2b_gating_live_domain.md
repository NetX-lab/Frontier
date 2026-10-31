# D31 Item 2b finite gating live-domain diagnostic

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify the exact 34-call diagnostic stage after independent design review; native execution remains pending. |

## Purpose and existing evidence

The eight newly observed active gating keys affect 426 source-operator uses across 258 balanced-schedule forwards. This experiment tests the native live-count dependency at fixed physical shape. It does not modify original fits, admit failed rows or publish prices. The 14-row binding audit matches all 18 selected native identity fields within five partitions (`binding_audit.json`).

## Stage verification

PASS at 2026-10-31T07:16:59.906320+00:00. Command:

```bash
cd /data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7
ulimit -Sv 31457280
timeout 180s env PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_gating_live_domain_20261031_01/build_stage01.py
```

Python 3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]. Clean source16d83e79. Stage `/data/ycfeng/tmp/d31_gating_live_domain_20261031_01/stage` contains 7732 hash-verified payload files; its manifest SHA256 is `f89775071126b075b4de412b5ddd5a923dec0ff6f0766ba26e03c2a01cc60946`. All shell syntax checks pass. The actual staged planning CLI validates 34 calls:13 controlled variants in forward and reverse orders, then eight preselected original evaluation cells. The ambiguous live7 input is fixed before measurement and its second context is explicitly excluded. Complete command and planned frames: `/data/ycfeng/tmp/d31_gating_live_domain_20261031_01/verification.json`; stdout/stderr: `build_stage01.log` and `dry_run.log`.

Expected native configuration: one non-preemptible H200/step_main, pinned position-cyclic image, DECODE/TP8/DP2/EP16, KERNEL_ONLY, warmup2/active20, CV<=5%. Large completed traces use the personal cloud; active tracing uses worker scratch. No source/core change or repeated 77/77 run is needed for this diagnostic harness.

## Pending checks

Independent implementation review is PASS(Standards0/Spec0 findings). Personal platform preflight is PASS:0 active personal/task H200 GPUs and0 duplicate/local submissions. CPU checks confirm all13 reversed cells, exact eight original eval inputs and unchanged control peer frames. Sole submission, native output/identity/count checks and paired timing analysis remain pending. No predicted-vs-actual claim or formal G/E result exists at this preparation stage.

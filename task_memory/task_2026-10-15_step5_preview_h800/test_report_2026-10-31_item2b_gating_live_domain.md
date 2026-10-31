# D31 Item 2b finite gating live-domain diagnostic

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete34 native trace reconciliations, retain28/34 quality passes and withhold the full source-domain change. |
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

## Native result and disposition

Job `exp-1031-152314-517625` was submitted once from this session at07:23:10UTC, ran on1 non-preemptible H200/step_main, and reached Succeeded with launcher exit0. Personal creator, pinned image, local stage mount and worker device all pass. Worker: NVIDIA H200, torch2.13.0+cu130. Original collector3634682 and supportconsumer2504783 remain unchanged.

All34 original traces (34,702,687 bytes) reconcile to all680 gating samples and the six recorded summary fields. Kernel identity, launch geometry/count, normalized native binding, fixed hidden/weights and all26 controlled output equalities pass. The available17 original identity fields plus actual `runtime_versions` are constant within each partition. The original CSV is missing `runtime_stack_signature` and `evidence_kind`; no values were synthesized. This diagnostic is not a production-compatible profile generation.

Quality:28/34 observations pass CV<=5%; controlled22/26 and fresh eval6/8. There are16 target/control comparisons,11 with both sides qualified; maximum absolute median difference is1.9272%. Ten of13 forward/reverse comparisons have both sides qualified; maximum absolute difference is2.1834%. These are finite diagnostics, not proof of general latency invariance or an explanation of old CV failures.

Evaluation reference: unchanged exact-lookup arithmetic mean of the original qualified active training medians, conditioned on group/gathered/physical/context. Its rule and370 contributing training rows are retained in `physical_row_reference01.json`; no diagnostic or held-out row enters the reference. It was fixed before reading the diagnostic timing results, after the native run had completed. The following errors compare that diagnostic reference with fresh native operator medians; they are not G/E request metrics.

| Group | Gathered/physical | Live | Reference us | Native us | Absolute error us | Signed relative error | Native CV | Quality |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3-87 | 16/8 | 4 | 4.100087 | 4.160000 | 0.059913 | -1.4402% | 1.5367% | PASS |
| 3-87 | 16/8 | 5 | 4.100087 | 4.192000 | 0.091913 | -2.1926% | 10.2781% | FAIL |
| 3-87 | 32/16 | 1 | 5.796878 | 5.728000 | 0.068878 | +1.2025% | 1.2733% | PASS |
| 3-87 | 48/24 | 2 | 7.400470 | 7.424000 | 0.023530 | -0.3170% | 4.9018% | PASS |
| 88-90 | 16/8 | 4 | 4.047971 | 4.160000 | 0.112029 | -2.6930% | 6.4759% | FAIL |
| 88-90 | 16/8 | 7 | 4.047971 | 4.144000 | 0.096029 | -2.3173% | 1.9282% | PASS |
| 88-90 | 48/24 | 4 | 7.465564 | 7.424000 | 0.041564 | +0.5599% | 3.7266% | PASS |
| 88-90 | 48/24 | 9 | 7.465564 | 7.504000 | 0.038436 | -0.5122% | 3.5569% | PASS |

Maximum absolute error among the six qualified eval points is2.3173%; all8 predicted kernel counts match native count1. The two CV-rejected points cannot support timing-accuracy claims. Original BF16 live7 context00374/lane1 remains untested, as declared before launch.

**Decision: keep the existing exact physical/live source contract.** This experiment does not release the full eight-key change. No curve, price, routing policy or model is published; no retry is queued. Existing all-dummy/L2 limitations and clean G/E prerequisites remain. Independent Codex/Bernoulli outcome review is complete with no new findings; it accepts the diagnostic disposition and preserved limits.

## Collection failure, correction and verification limits

Collection01 failed on the genuinely missing `runtime_stack_signature` column. The diagnostic driver had used `_attach_runtime_identity` but omitted the separate `step5_measurement_columns` call from the original main entry. The future driver now invokes that existing helper before attaching runtime identity. It does not change timing. The sealed stage and native CSV remain unchanged. Existing `test_moe_profiling_output_metadata.py` passes14/14 in17.38s; the actual post-correction dry-run preserves the same34 planned calls. This is CPU/source verification of the metadata fix, not a second native measurement.

Collections02/03 reached the remote60-second limit. Before collection04, the hypothesis was recorded that34 per-trace `resolve/stat` traversals exceeded the summary deadline. After moving all trace-path checks into disjoint batches, the identical raw summary read/parse completed in1.655s (observations0.430s; CSV cumulative1.237s). Six batches of at most6 trace files, three concurrent SSH readers, all pass under55-second remote limits. Every requested trace is checked; no failed prefix is counted. Original failures and command receipts are retained. No other cloud paths were read or modified.

Exact commands after native completion:

```bash
ulimit -Sv 31457280
timeout 90s python3 -B /data/ycfeng/tmp/d31_gating_live_domain_20261031_01/collect_summary04.py
timeout 180s python3 -u -B /data/ycfeng/tmp/d31_gating_live_domain_20261031_01/check_trace_batches03.py
timeout 60s python3 -B /data/ycfeng/tmp/d31_gating_live_domain_20261031_01/analyze_results03.py
```

Metadata checks use `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_moe_profiling_output_metadata.py --basetemp /data/ycfeng/tmp/d31_pytest/gating_metadata_20261031_01 -p no:cacheprovider -p no:logging -q`, `PYTHONPATH=$PWD`, one BLAS/OpenMP thread and timeout120s. Source/CLI commands and stdout/stderr are under the same task tmp directory. No core behavior changed, so completed77/77 fidelity and519/519 cache equality are retained.

Cloud root: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_gating_live_domain_20261031_01/diagnostic`. Original observations:16,476,452 bytes, SHA256 `70e92d7c9850dfdcabc6f143460affe51f5521094a0c457166d20bab25638289`. Original CSV:17,878,758 bytes, SHA256 `dc625b43d8affbf3f5e56f173cfc4944781ff72cbd0d59d96c8cf2f5127e5fc2`. Exact trace paths/hashes, samples, errors and reference membership remain in the durable evidence below.

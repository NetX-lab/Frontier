# Item 2b retained source timing and event diagnostic preparation — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Resolve missing inference context, verify fresh stage02, close Codex finding and submit one local personal diagnostic. |
| 2026-10-31 | Reproduce source CV failures, inspect original per-call kernel traces, and verify one native diagnostic stage without price admission. |

## Retained native findings

The exact native source-local CV failures are reproduced against CV<=5%, preserving all20 samples and both timer methods. The reproducible feedback loop exits1 with `Native source-local observations exceed unchanged CV<=5% gate`; this is the expected failing verdict, not a test-run acceptance. Original raw CUDA-event samples were not persisted. The paired record-function traces remain readable from personal cloud storage.

Sixteen original training source traces were selected without downloading large trace sets. Single-GPU sequential row order, unique trace mtimes, scope inventories and kernel counts support row association. Thirty-two operator sample groups are retained. For the eight KERNEL_ONLY groups, all native CSV duration summaries reproduce from raw kernel correlation sums to1e-12. Each source trace, its cloud path and SHA256, all20 per-call kernel times/counts, CPU scope durations and device gaps are preserved in `source_timing01.json`.

| Actual source and operator | Original duration CV | Paired trace kernel CV | Observation |
| --- | ---: | ---: | --- |
| H20032 active dummy FP8 gating-linear | 130.3074% | 2.96% | CUDA-event scope variability exceeds paired kernel variability |
| H20032 active dummy FP8 routing-topk | 22.4810% | 3.12% | Mean gap between12 kernels234.798us |
| H20064 active BF16 routing-topk | 108.5938% | 1.19% | Mean kernel gap14.867us; original event outlier cannot be localized |
| H20032 all-dummy BF16 gating-linear, source0 | 12.3261% | 12.3261% | Remaining19 kernel samples still CV12.41% |
| H20032 all-dummy BF16 gating-linear, source1 | 9.0872% | 9.0872% | Remaining19 kernel samples still CV9.22% |

This confirms two distinct observed forms of variability and rejects a first-profiler-call-only explanation for the all-dummy GEMM. A host contribution to event variability is an inference supported by paired kernel stability and measured kernel gaps. The original event pass was not traced, so the initiating cause of an individual event outlier remains unverified. No samples are clipped, dropped or borrowed from a different family.

## Commands and exact evidence

```bash
ulimit -Sv 31457280
timeout 30s python3 -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/reproduce_source_cv01.py
timeout 85s python3 -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/collect_source_timing01.py
```

The SSH wrapper uses argument arrays, connects as `shai-ycfeng`, runs a60-second bounded Python reader with a30GiB address-space limit, and confines reads to the three original `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_*prefill*` directories. It preserves command start/end, exit0 and stderr. No credential, environment dump or remote platform action is recorded. Python3.10.6 on the CPU host; standard-library analysis only. The exact remote script and selected cloud trace hashes are retained locally.

## One-variable diagnostic preparation

`design_2026-10-31_item2b_source_timing.md` specifies one1-H200 source experiment with actual BF16 native gating, original source frames and runtime context, two warmups,20 calls and per-repeat L2 eviction. CUDA_EVENT baseline/prepared/prepared/baseline differs only in providing unique previously initialized real CUDA events. Eighty-eight events are required per prepared variant; no event is reused between samples. KERNEL_ONLY has two unchanged baseline traces. All outputs remain diagnostic-only and cannot enter predictor inputs.

The historical stage01 at `/data/ycfeng/tmp/d31_source_event_probe_20261031_01/stage` passed all7,733 payload hashes, committed source16d83e79 identity, shell syntax, script compilation and exact3-case dry run. CPU Python is `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python3.10.6; environment pins clean source, one BLAS/OMP thread, `/data/ycfeng/tmp`, the original offline dependency site and pinned position-cyclic CUDA13 image. The CPU builder uses `timeout 240s` and30GiB virtual-memory cap. Exact dry-run argv and manifest SHA256 are in `event_probe_verification.json`.

Local personal StepMind preflight at2026-10-31T04:33:33Z verifies no duplicate EXP_ID/suffix or local submission,2 active task H200 GPUs, and1 requested additional non-preemptible H200 onstep_main within64. This is readiness evidence only. Codex design/script review and actual GPU timing are still pending at this report version; no diagnostic job has been submitted. The two original decode jobs and unique original collector continue unchanged. Three separate source follow-up stages are prepared but remain unsubmitted until the diagnosis supports their next measurement.

## Corrected stage02 and reviewed submission

The initial Codex review found that the task probe bypassed the original producer's torch.inference_mode(). The corrected scratch script wraps source tensor materialization, binding and every variant in the original context, leaving wrapper construction and all timing/call logic unchanged. The old stage01 remains frozen and unsubmitted. Existing stage01 CPU checks did not verify the missing execution context and cannot clear it.

Fresh /data/ycfeng/tmp/d31_source_event_probe_20261031_02/stage passes7,733 payload hashes, shell syntax, actual script compilation and the exact existing three-case dry run. The CPU command is timeout60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/build_event_probe02.py, with ulimit-Sv31457280 and the same clean16d83e79/Python3.10.6/thread/environment. Manifest SHA256 is e0d8f2f0f52e2eb1fbd03b847205ca24d874bd83c2dd760df525f5c2d2f9e498. The focused Codex closure confirms an inference-context-only AST change and exact scratch/frozen/readiness binding, with no remaining finding. See review_2026-10-31_item2b_source_timing.md.

The adapted personal preflight01 incorrectly counted zero H200 because it inspected only pod affinity/selectors. Actual task positiveTags is the authoritative H200 field. Preflight02 reads that existing field and records2026-10-31T04:40:01.739408Z: two original task H200 active, one requested, zero package/suffix duplicates and zero prior local submissions; PASS within64. Preserve both receipts; no original job is controlled or stopped.

Direct local launch command: python3-u-B /data/ycfeng/tmp/d31_source_event_probe_20261031_02/launch_packages01.py from the main worktree; the script invokes the existing frozen submit_with_env.sh -> personal StepMind Python RJobBackend. Supervisor session47220 and child launcherPID1965603 must remain alive. Job exp-1031-124021-199056 was created once. Personal API snapshot2026-10-31T04:42:01Z verifies Succeeded, creator i-fengyicheng, non-preemptible step_main, one H200, exact current-host source NFS, pinned image and worker NVIDIA H200/torch2.13.0+cu130; launcher exits0. Native observations are being collected through the exact personal-cloud directory. No duplicate/stop occurred. The source-followup stages remain unsubmitted until this diagnostic's result is assessed. Retained corrected script, verification, plan, preflight, launcher and selected manifest bindings are in evidence/d31_item2b_source_timing_20261031/corrected_stage02/.

## Actual diagnostic result and disposition

Native collection PASS: ten variants, ten paired traces,320 raw event duration samples and400 paired operator samples are retained. All four prepared variants consume exactly88 unique events; all per-call kernel counts match exported counts. Twenty native operator summaries reproduce from raw events or correlated kernels to1e-12. The source gates remain unchanged:11/20 duration observations and18/20 paired kernel observations passCV<=5%. The experiment establishes its own execution and sample evidence, not any predictor input.

| Exact BF16 selected source/operator | Baseline CV, first/last | Prepared CV, first/second | Result |
| --- | --- | --- | --- |
| H20032 active dummy gating linear | 7.744% / 42.491% | 103.413% / 118.386% | Both prepared variants fail; intervention not supported |
| H20032 active dummy routing topk | 4.890% / 18.629% | 21.416% / 23.058% | No consistent improvement |
| H20064 active gating linear | 2.604% / 0.251% | 0.329% / 0.351% | All variants qualify; no improvement beyond both baselines |
| H20064 active routing topk | 2.023% / 2.056% | 2.112% / 1.668% | Both original baselines qualify; intervention unconfirmed |
| H20032 all-dummy gating linear, KERNEL_ONLY | 9.485% / 11.866% | Not executed | Sustained kernel variation reproduced |
| H20032 all-dummy routing topk, KERNEL_ONLY | 1.449% / 1.596% | Not executed | Both original kernels qualify |

The event-allocation hypothesis fails the design's consistent-improvement condition. No timer behavior repair or diagnostic-price admission is justified. H20032 first/last baseline gating medians differ120.432us versus6.976us, while paired kernel CV stays below2.45%; ordering or host behavior matters, but this experiment does not isolate its cause. H20064 original source CV failures do not reproduce in these two baselines. That supports one planned unchanged full-source H20064 follow-up for real train/held-out/operator admission; it does not admit the diagnostic readings. The two H20032 source-followup stages remain withheld pending a cause-based next decision; no identical retry is launched.

Collection command: timeout85s python3-u-B /data/ycfeng/tmp/d31_source_event_probe_20261031_02/collect_event_results01.py with ulimit-Sv31457280. Its exact SSH reader is bounded60s/30GiB and accesses only /mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02. Exit0; observations/COMPLETE/worker-log cloud hashes and every selected trace hash remain local. Raw traces remain on personal cloud storage; only selected all-sample evidence is retained locally. The original two decode jobs and their collector continue independently.

## Limits

No core repair, new profiling input publication, routing switch, actual position-priced schedule, new clean G/E or formal accuracy acceptance is established. Earlier finite BF16 active error12.6176%, cadence off, collective B unchanged, PREFILL queue2 and D31.10 remain. Completed77/77 fidelity and519/519 cache equality were not repeated. Native diagnostic variants must all be retained, and a proposed timer repair requires its own reviewed cause, scope and affected verification.

# D31 Item 2b original linear source-variance evidence — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Recover exactly three original linear traces, bind the frozen rejected observations, reproduce their samples and record bounded timing attribution and the measurement decision for Mill F001. |

**Disposition: the original CV failures are reproduced in actual recorded CUDA kernel durations; the underlying cause remains UNKNOWN. No timer, L2 eviction or producer intervention is supported. All three previously designed L2 invocations remain withheld.** Recovery and the assigned CPU attribution/report are complete. A single-case, observation-only diagnostic is specified below as a proposal; it is neither staged nor executed and does not release the retry queue.

This report continues the existing raw-linear assignment and reuses the completed trainer, missing-width design and Mill review. It does not remap the 28 gaps or repeat producer execution, training, queries, fidelity, cache or stage verification. The completed missing-width design and its evidence remain unchanged. All prose and retained raw evidence are in English; original machine errors and statistics retain their values.

## Exact recovery and original row binding

Only the two original personal-cloud trace directories were listed over `ssh shai-ycfeng`. PREFILL contains four traces and DECODE eighteen, with unique modification times within each directory. The frozen producer uses one visible GPU, TP plans `[1,8]` in that order and descending exact-token order: PREFILL `[6128,1]`; DECODE `[48,40,32,24,16,8,4,2,1]`. TP1 scope deduplication retains the first existing statistics. These facts identify the selected first-TP-plan traces; all five original TP1 scope/count/statistic summaries then validate each proposed binding. Modification-time order alone is not the binding proof.

The original stage manifests identify source commit `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`. `producer_order_binding.json` retains the manifests and seven selected original source-file excerpts with matching manifest entries. That was a targeted order/timer/L2 read, not a new full verifier.

All row, ledger, trace-order and call indices below are zero-based; CSV row index excludes the header.

| Frozen target | CSV row | Ledger index | Trace order | File | Bytes |
| --- | ---: | ---: | ---: | --- | ---: |
| DECODE / KO / TP1 / width 2 / `final_residual` | 7 | 199 | 7 | `profiler_trace_f27be4e9.json` | 460,980 |
| DECODE / KO / TP1 / width 4 / `post_attention_layernorm` | 6 | 196 | 6 | `profiler_trace_ca232908.json` | 461,005 |
| PREFILL / KO / TP1 / width 1 / `input_layernorm` | 1 | 33 | 1 | `profiler_trace_fbb99f4c.json` | 460,342 |

Exactly three files, **1,382,327 bytes**, were downloaded to `/data/ycfeng/tmp/d31_l2_source_variance_20261031_01/`. Remote SHA-256 and local SHA-256 match for every file. Remote size and modification time were unchanged across the remote hash read. No trace bulk download, cloud write or unrelated directory access occurred.

**D2 residual:**

- SHA-256, local = remote: `0e460abfe06891368b121e9906c0c414ad24d63b6601f7ff9c9ea48baf431d89`.
- Local raw file: `/data/ycfeng/tmp/d31_l2_source_variance_20261031_01/profiler_trace_f27be4e9.json`.
- Exact SSH restoration source: `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_f27be4e9.json`.
- Worker/cloud equivalent: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_f27be4e9.json`.

**D4 post-attention norm:**

- SHA-256, local = remote: `86316568d119519e9c505f89c558f14fe145d120ae5fc9af9bfe46e54b0df583`.
- Local raw file: `/data/ycfeng/tmp/d31_l2_source_variance_20261031_01/profiler_trace_ca232908.json`.
- Exact SSH restoration source: `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_ca232908.json`.
- Worker/cloud equivalent: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_ca232908.json`.

**P1 input norm:**

- SHA-256, local = remote: `0c6bf33edb167cc338989026e6c901f7c92e342f4a246d0f0f32c4e1ce23902d`.
- Local raw file: `/data/ycfeng/tmp/d31_l2_source_variance_20261031_01/profiler_trace_fbb99f4c.json`.
- Exact SSH restoration source: `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_fbb99f4c.json`.
- Worker/cloud equivalent: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01/linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces/profiler_trace_fbb99f4c.json`.

`recovered_trace_index.json` records full paths, nanosecond modification times, byte counts, hashes and exact per-file SSH command arrays. `original_failures.json` preserves the original ledger objects, ledger indices, source CSV receipts and rejection reasons. The D4 norm locator is ledger index **196**; ledger 199 is D2 residual and ledger 33 is P1 input norm.

## Reproduction of all target samples

The offline projection follows the original `RecordFunctionTracer` rules: a `vidur_*` user annotation contains the CUDA runtime/driver launch strictly inside its CPU interval; the launch correlation identifies the first matching CUDA kernel; only that kernel's recorded `dur` is added. CPU scope time, launch time, preceding eviction work and launch-to-kernel-start queue waiting are not included. No zero-time fallback is used.

**PASS:** fifteen original TP1 scope summaries and all 105 statistic fields match their original CSVs within `1e-12`; the maximum absolute numerical difference is `4.336808689942018e-19`. Each trace has twenty samples for `input_cast`, both layer norms and `final_residual`, plus twenty-one embeddings, exactly as the original summaries record. The complete 303 scope samples are retained in `all_tp1_scope_samples.json`; the sixty requested target kernel samples are retained in `target_kernel_samples.csv` and `original_trace_samples.json` with original scope/launch/kernel events and indices.

| Target | Original/reproduced CV | Median (us) | Maximum (us) | Maximum call | Max / median | Maximum share of squared deviations | Original admission |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D2 residual | 18.178474% | 1.184 | 2.208 | 4 | 1.8649 | 90.0262% | FAIL (`CV > 5%`) |
| D4 post-attention norm | 15.556428% | 1.744 | 2.880 | 16 | 1.6514 | 78.7295% | FAIL (`CV > 5%`) |
| P1 input norm | 11.814695% | 2.016 | 2.944 | 1 | 1.4603 | 71.0728% | FAIL (`CV > 5%`) |

The twenty actual per-kernel durations for each target are below, in original call order. Units are microseconds. These are direct projections of the original trace records, not synthetic samples.

| Call | D2 residual | D4 post-attention norm | P1 input norm |
| ---: | ---: | ---: | ---: |
| 0 | 1.184 | 1.600 | 2.016 |
| 1 | 1.183 | 1.600 | 2.944 |
| 2 | 1.184 | 1.824 | 1.919 |
| 3 | 1.152 | 1.824 | 2.048 |
| 4 | 2.208 | 1.792 | 1.984 |
| 5 | 1.184 | 1.760 | 2.048 |
| 6 | 1.184 | 1.760 | 2.240 |
| 7 | 1.216 | 1.600 | 2.080 |
| 8 | 1.152 | 1.631 | 1.921 |
| 9 | 1.248 | 1.984 | 1.856 |
| 10 | 1.153 | 1.888 | 2.016 |
| 11 | 1.216 | 1.728 | 2.080 |
| 12 | 1.152 | 1.664 | 1.823 |
| 13 | 1.184 | 1.600 | 2.016 |
| 14 | 1.344 | 1.632 | 1.760 |
| 15 | 1.216 | 1.600 | 1.792 |
| 16 | 1.152 | 2.880 | 2.080 |
| 17 | 1.313 | 1.760 | 1.888 |
| 18 | 1.152 | 1.888 | 2.048 |
| 19 | 1.153 | 1.600 | 2.176 |

The original rejection is preserved: every selected observation has `candidate=false`, `reasons=cv`, twenty samples and kernel count one. No value is clipped, removed or admitted. Original CUDA_EVENT linear sample arrays were **not persisted**. This report cannot reconstruct their outliers, attribute their event endpoints or use unrelated MoE samples as equivalent evidence.

## Bounded timing attribution and outlier neighborhoods

Within each target's twenty samples, kernel name, count, grid, block, registers, shared memory, device, context and stream are unchanged. D2 launches `_add_fp32` with grid `[8,1,1]`, block `[128,1,1]`, 31 registers/thread and 4096 shared-memory bytes. D4 BF16-input RMSNorm uses grid `[4,1,1]`, block `[128,1,1]`, 78 registers/thread and 16 shared-memory bytes. P1 FP32-input RMSNorm uses grid `[1,1,1]`, block `[128,1,1]`, 80 registers/thread and 16 shared-memory bytes. The full native kernel names and actual event arguments are retained. All three traces identify NVIDIA H200, 132 SMs, device 0, context 1 and stream 13; this is recorded metadata, not a new platform inspection.

The maxima occur at calls 4, 16 and 1, rather than call 0. Excluding only the first call as a diagnostic calculation leaves CV at 18.564353%, 15.696878% and 12.112754%. This rules out a first-traced-call-only explanation. It is not an admission calculation and no sample is dropped.

The original eviction callback sums a uint8 buffer sized at twice the actual L2 size. Each trace contains forty nested CPU `aten::sum` records, giving twenty outer eviction calls. Each repeat's preceding GPU neighborhood is conversion/copy, a four-byte memset and a long reduction, outside the operator scopes on stream 13. The full GPU span is approximately 0.52 ms. The observed launch-to-kernel-start interval increases across the traced forward to 3.424, 3.473 and 3.531 ms respectively. That waiting is excluded from KO duration; its growth is not evidence that it causes the microsecond kernel outlier.

| Target at its maximum | CPU scope max / median (us) | CUDA launch max-call / median (us) | Preceding L2 span max-call / median (us) | Target start minus launch start (us) |
| --- | ---: | ---: | ---: | ---: |
| D2 residual | 50.802 / 48.0415 | 3.774 / 3.5555 | 526.6567 / 519.7925 | 660.5151 |
| D4 post-attention norm | 68.520 / 68.5535 | 4.540 / 4.4135 | 517.4414 / 517.4570 | 2929.4863 |
| P1 input norm | 94.176 / 74.1350 | 5.675 / 4.7905 | 517.2778 / 521.1665 | 332.5288 |

The D2 residual maximum coincides with that trace's longest L2 span, about 1.32% above its median, while residual duration is 86.49% above its median. D4 and P1 maxima do not coincide with their longest L2 spans; D4 host scope and L2 span are essentially median. The maximum CUDA launch duration is at call 0 for all three traces. These observations do not support a consistent L2-duration or host-launch-duration cause.

The adjacent non-embedding scope durations in each maximum repeat provide a second local discriminator. Ratios below use each scope's own twenty-sample median, not another operator's price.

| Maximum repeat | input_cast / median | input_layernorm / median | post_attention_layernorm / median | final_residual / median |
| --- | ---: | ---: | ---: | ---: |
| D2 residual, call 4 | 0.9822 | 1.1405 | 1.0087 | 1.8649 |
| D4 post-attention norm, call 16 | 1.0000 | 1.0667 | 1.6514 | 1.0000 |
| P1 input norm, call 1 | 0.9871 | 1.4603 | 0.9174 | 1.0000 |

A uniform whole-repeat slowdown does not explain these maxima: D4 cast and residual remain exactly at median; P1 cast is near median and the later norm is below median. A transient device-state change during only one kernel remains possible. Sparse launch grids are observed geometry, not proof of contention, a clock transition or a kernel defect. Original traces provide neither dynamic clocks/hardware counters nor complete other-context activity; recorded CUPTI durations alone do not prove whether their variability is entirely physical.

`outlier_neighborhoods.json` retains nine exact neighborhoods: maximum +/- one call for each target, including preceding L2 GPU events, launch correlations, scope events, same-repeat native calls and nearby following GPU events. `l2_launch_discriminators.json` retains all twenty L2 neighborhoods per trace and summary comparisons. `same_repeat_discriminators.json` records the additional local ratios from the already extracted scope samples; no trace or producer is rerun for them.

**Confirmed discriminator:** variance is in one recorded CUDA kernel duration, with constant count and geometry, rather than CPU/queue time accidentally entering KO statistics. **Underlying cause: UNKNOWN.** Attribution to L2 eviction, clock policy, external contention, event initialization or a source implementation bug would go beyond this evidence.

## Measurement decision and smallest subsequent diagnostic

Mill F001 is answered here by the requested chain: exact raw linear evidence -> bounded timing attribution -> an explicit discriminator and measurement decision. This report supplies the prerequisite record; it does not declare the review finding closed on the reviewer's behalf or authorize L2 execution. F002 and the completed design remain untouched for main integration.

The intervention justified now is **none**. Preserve the original timer, model callables, L2 buffer/reduction, inference context, all samples and the <=5% within-run admission gate. Do not trim maxima, alter the threshold, add synchronization, substitute CUDA_EVENT prices, introduce an event-preparation fix or publish diagnostic prices. The three designed PREFILL CE `[1]`, PREFILL KO `[1]` and DECODE KO `[1,2,4,8,40,48]` invocations remain withheld. Stable independently collected gating observations cannot release linear rows. The reviewed PREFILL source-timing diagnostic measures gating linear/top-k only; its event intervention did not consistently improve both repeats. Its retained result is reused, not rerun or relabeled as linear evidence.

If main elects a separately reviewed follow-up, the smallest new diagnostic is **one DECODE / TP1 / width2 / `record_function` case**, testing a specific unresolved hypothesis: the exceptional residual interval overlaps GPU execution from another context. Choose this case because its target maximum is 1.865 times median and accounts for 90.03% of squared deviations, while the adjacent scopes do not share that excursion.

Use the unchanged producer's existing TP and exact-token selections (`TP=[1]`, tokens `[2]`, max tokens 2), original untraced twenty-repeat priming forward, original synchronization, traced twenty-repeat forward, original per-repeat L2 eviction and all five TP1 scopes. Retain native BF16 callables, model/role/method/cache contracts and honest fresh runtime facts. Do not replace the forward with an isolated residual loop. A narrower preceding-width history differs from the full original sweep, so this remains a diagnostic observation, not reproduction or qualification of the old sweep.

The added discriminator must be **read-only, complete all-context GPU activity**, with adequate timestamp resolution to join each approximately 1-3 us residual interval to competing kernel intervals. Keep all twenty target durations, original-style correlation records and preceding L2 neighborhoods. A process-only trace or millisecond utilization/clock polling cannot establish absence of overlap at these intervals. No producer/timer/L2 modification or new production knob is proposed.

| Diagnostic outcome | Permitted interpretation and next decision |
| --- | --- |
| Complete capture shows other-context execution overlapping long residual intervals | Temporal contention becomes a supported candidate. Compare overlap in normal calls too; overlap alone is not causal proof and does not justify repair, scheduling control or admission. Decide any controlled follow-up separately. |
| A long residual call has complete interval coverage and no other-context kernel overlap | Exclude overlapping other-context kernel execution for that captured call. Clock/device state and profiler recording remain UNKNOWN; keep the hold. |
| No long call occurs, coverage is incomplete, or the observer changes the measurement regime | INCONCLUSIVE. Stop this bounded diagnostic; do not retry until a favorable result or treat one quiet observation as attribution. |

**Readiness limit:** this CPU/SSH assignment established no existing capture path that guarantees the required all-context microsecond coverage. The proposal is not execution-ready; first verify such a read-only facility within main's separate diagnostic authorization. If none exists, keep L2 withheld rather than building generalized tooling or submitting a plain retry as a substitute. No diagnostic was implemented, staged or launched here. This is the smallest missing measurement requirement; it is not evidence for a source repair.

## Commands, environment, retained errors and limits

Local offline environment: `/data/ycfeng/envs/frontier-py310/bin/python`, Python 3.10.6, standard-library JSON/CSV/statistics/hashlib/subprocess only. CWD is `/data/ycfeng/Frontier/.worktrees/step5-preview`. All heavy reads/recovery/extraction use a 31,457,280 KiB virtual-memory limit and a 60-second timeout. Raw temporary files stay under `/data/ycfeng/tmp`; no Docker, GPU or platform command is used.

Executed recovery/extraction command forms (script paths are under this report's matching evidence directory; remote code is sent on stdin, and every remote path is in the two authorized original directories):

```sh
ulimit -Sv 31457280
EVIDENCE=/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_source_variance_20261031
PYTHON=/data/ycfeng/envs/frontier-py310/bin/python
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'ulimit -Sv 31457280; timeout 60s python3 -' < "$EVIDENCE/list_original_traces_remote.py" > "$EVIDENCE/remote_trace_inventory.json" 2> "$EVIDENCE/remote_trace_inventory_stderr.txt"
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'ulimit -Sv 31457280; timeout 60s python3 -' < "$EVIDENCE/hash_selected_traces_remote.py" > "$EVIDENCE/remote_selected_trace_hashes.json" 2> "$EVIDENCE/remote_selected_trace_hashes_stderr.txt"
timeout 60s "$PYTHON" -B "$EVIDENCE/recover_three_traces.py" > "$EVIDENCE/recovery_stdout.json" 2> "$EVIDENCE/recovery_stderr.txt"
timeout 60s "$PYTHON" -B "$EVIDENCE/extract_original_samples.py" > "$EVIDENCE/sample_extraction_stdout.json" 2> "$EVIDENCE/sample_extraction_stderr.txt"
timeout 60s "$PYTHON" -B "$EVIDENCE/inspect_outlier_neighborhoods.py" > "$EVIDENCE/neighborhood_stdout.json" 2> "$EVIDENCE/neighborhood_stderr.txt"
timeout 60s "$PYTHON" -B "$EVIDENCE/complete_source_variance_report.py" > "$EVIDENCE/completion_stdout.json" 2> "$EVIDENCE/completion_stderr.txt"
```

Each actual per-file download command, including the exact remote `cat -- <path>` command, is preserved in `recovered_trace_index.json`. Recovery, extraction and neighborhood commands completed with exit zero; corresponding retained stderr files are empty. There was no suppressed SSH/source-extraction error. The first final-report writer invocation failed with a Python SyntaxError caused by unescaped quotes in report text; the full original stderr is retained in `completion_stderr_attempt01.txt` and the exit/correction in `completion_attempt01.json`. Only the report writer was corrected and rerun; no recovery, extraction or measurement was repeated. The original measurement failures remain in `original_failures.json` and `original_variance_reproduction.json`; successful offline extraction is not a qualification PASS.

Expected/actual checks: exactly three recoveries and equal remote/local hashes PASS; all five scope summaries per trace and 105 statistics PASS; sixty target samples plus nine neighborhoods retained PASS; unchanged original within-run CV gate FAIL for all three targets; underlying cause UNKNOWN; all planned L2 execution/price/routing releases withheld. Original CE sample attribution remains unavailable.

The final evidence index lists every retained evidence file's bytes and SHA-256; raw large files remain at the three exact local/cloud paths above. The completion audit checks report/evidence structure from existing records only. The scoped check-progress self-check records completion of this assignment and leaves shared records unchanged. No trainer/fit/query/fidelity/cache/full-verifier, source-stage construction, additional cloud download, raw/candidate/cache mutation, core edit, shared document edit, Git stage or commit occurs during completion.

Persistent writes are confined to this report and `evidence/d31_item2b_l2_source_variance_20261031/`. `prior_design_preservation.json` records the previously completed design SHA-256 `7dadacc84436a0cd4ea98ab77ccc3a214b2ed9252ffcd0c99518d633d640d5ae` and equality to its completed index; this sidecar has made zero writes to that design or its evidence. Main retains independent ownership of native H20064 collection and Parfit of gating-trace attribution.

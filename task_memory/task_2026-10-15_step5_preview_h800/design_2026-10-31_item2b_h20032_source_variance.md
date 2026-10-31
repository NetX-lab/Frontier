# D31 Item 2b H20032 source variance: retained launch-neighborhood assessment

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Inspect the two authorized retained traces, compare the two late GEMM outliers with four neighboring calls, and record the causal limits and disposition. |

**Verdict: the retained launch neighborhoods do not identify a cause that justifies a changed GPU intervention. The measured outliers are in the single GEMM kernel duration. Neither a prolonged preceding L2 operation, a unique launch delay, a visible competing device activity, nor a local synchronization distinguishes both outliers from their normal neighbors. Keep the unchanged H20032 source stages parked.** This assessment completes the read-only attribution step proposed in R003; it provides no timing correction or price admission.

Reviewer: OpenAI Codex, the independent reviewer requested by the user. Component: H20032 all-dummy source, `KERNEL_ONLY`, diagnostic stage02. Date: October 31, 2026. Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`.

## Scope and acceptance criteria

The user authorized reading exactly `profiler_trace_e344dfd2.json` and `profiler_trace_3d55773b.json` through `ssh shai-ycfeng`, exporting selected event slices, and assessing the preceding L2/device launch order for active calls 11 and 8. Calls are one-based. The comparison uses only their immediate normal neighbors: calls 10/12 and 7/9. This is a separate sidecar; the main agent owns H20064 collection and Faraday owns L2 range gaps.

The acceptance criteria are exact file/hash binding, correlated launch/kernel attribution, timestamps and device/stream identity, inclusion of kernel and memory activities when checking overlap, comparison with neighboring calls, and an explicit limit on any causal conclusion. A successful investigation need not identify a repair when the evidence has no discriminator. The current user instruction supplies the narrow sidecar scope; it grants no GPU experiment.

Requirements reread: `requirements.md:182–184` retains the within-run CV threshold of at most 5%; `:188–190` excludes new qualification machinery; `:208–213` keeps whole-step timings diagnostic-only. Parent state was checked at `plan.md:199–207` and `progress.md:286–292`, without editing those records. The latest user message confirms that the main agent has started the original H20064 follow-up. R003 is recorded in `review_2026-10-31_item2b_source_timing.md:60–76`; its previous results and disposition are inherited, not recalculated here.

## Exact inputs and read boundaries

| Authorized cloud file | SHA-256, recomputed remotely in both reads | Bytes | Total trace events |
| --- | --- | ---: | ---: |
| `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02/diagnostic/h20032_all_dummy_source/profiler_traces/profiler_trace_e344dfd2.json` | `355ea2ca366b79851aa9a12a65e1df911790d5ba945b59088719bc569daeb492` | 990,270 | 2,793 |
| `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02/diagnostic/h20032_all_dummy_source/profiler_traces/profiler_trace_3d55773b.json` | `6ccdd7b20dffc50f8233111909dcb05da2352c888a0d1558335b50c24d406514` | 989,452 | 2,789 |

Both original JSON files remained on the remote host. The local evidence consists of selected slices and summaries, not copies of the full traces. The first read exported the six L2/linear/routing neighborhoods, trace category/stream inventories, synchronization counts, process labels, and twenty linear duration scalars per trace. The second read used only those same two files and completed the memory-activity/overlap check: the first selector had included `kernel` events but omitted `gpu_memset` and `gpu_memcpy`.

The selected JSON exports are 382,228 bytes (`trace_slices01.json`) and 39,423 bytes (`memory_slices02.json`). The second export is necessary to distinguish “no other kernel overlaps” from “no recorded memory activity overlaps.” There was no third remote read, cloud directory listing, full-trace download, remote write, GPU command, or platform operation in this sidecar.

The readers retain `user_annotation -> contained CUDA runtime launch -> matching correlation -> GPU kernel` attribution. Their exact path allowlists and limits are at `read_exact_trace_slices01.py:8–12` and `read_exact_memory_slices02.py:5–7`. Linear scope/launch binding is at `read_exact_trace_slices01.py:41–52`; L2 attribution is at `:61–73`; device overlap and the selected host/device intervals are at `:74–106`. The memory completion is at `read_exact_memory_slices02.py:17–40`.

## Bounded commands and environment

The exact command argv for each remote read was:

```sh
ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'timeout 60s python3 -B -'
```

The local collector supplied the following script as stdin and retained stdout/stderr separately. It used a local subprocess timeout of 80 seconds. Each remote script set `resource.RLIMIT_AS` soft/hard limits to `30 * 1024**3 = 32,212,254,720` bytes before opening the traces. This is an address-space limit, not a measured RSS or cgroup-memory receipt. The remote wall-time limit was 60 seconds; both reads completed in under two seconds. No `systemd-run` or additional remote command was used.

| Stdin script | SHA-256 at execution | Recorded UTC interval | Exit |
| --- | --- | --- | ---: |
| `read_exact_trace_slices01.py` | `d825473492ed055a7eaa5b73aca17fb1fa0d1f10b7d21bb2d9b91ff33252774f` | `2026-10-31T04:49:00.550258+00:00` to `2026-10-31T04:49:01.858752+00:00` | 0 |
| `read_exact_memory_slices02.py` | `3b46541caf041e376f6a1df0f7f8f52ddc63c74ae22575a834b691c8af6f1ab7` | `2026-10-31T04:50:49.755147+00:00` to `2026-10-31T04:50:51.317326+00:00` | 0 |

The full argv, absolute stdin paths, limits, local interpreter version, timestamps, and exit values are preserved in `trace_slices01_command.json` and `memory_slices02_command.json`. Both retained stderr files are empty. Local Python was 3.10.6, GCC 11.3.0. The remote command used `python3`; its version was not collected. The readers use standard-library JSON/hash/resource operations and import no GPU libraries.

The offline derivation command, run once unsuccessfully and once after correcting the expected exact symbol, was:

```sh
python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_h20032_source_variance_20261031/summarize_neighborhoods01.py
```

The first local assertion expected an abbreviated kernel symbol and therefore failed before writing derived CSVs. All six slices actually store the same full return-type/template/argument signature. The assertion was corrected to that exact signature; equality validation remains. `comparison_initial_failure01.log` preserves the failure and resolution. The corrected derivation passed and used only the two local selected JSON files. No measurement or trace changed. Subsequent CSV inspection set `csv.field_size_limit(16 * 1024 * 1024)`.

## Source semantics inspected for attribution

Only the relevant source spans were read to interpret the selected trace:

| File and lines | Relevant behavior |
| --- | --- |
| `frontier/profiling/common/l2_cache.py:8–18` | One cached uint8 buffer of twice the device L2 size; eviction is the buffer's `.sum` callable. |
| `frontier/profiling/moe/moe_wrapper.py:327–365` | Existing warmups, synchronization, then twenty active traced calls, each preceded by `_evict_l2()`; `RECORD_FUNCTION` durations come from the tracer's operation statistics. |
| `frontier/profiling/common/device_timer.py:65–105` | `RECORD_FUNCTION` enters/exits the named annotation; CUDA event allocation belongs to the separate event method branches. |
| Frozen `stage/profile_artifacts/event_allocation_probe01.py:52–94` under `/data/ycfeng/tmp/d31_source_event_probe_20261031_02/` | Materializes/binds the source frame and repeats the same callable; the non-event method uses two baseline variants and no event factory patch. |

The frozen probe script SHA-256 is `2524dd4623a3b8a7482996678674734cff8e7558eb9f8438cedc10083c3dcce9`, matching the earlier reviewed stage02 script. This is a targeted semantics check, not a new manifest or stage review. The trace entry point is the original two warmups plus twenty active calls with the unchanged L2/native scopes. The warmup synchronization does not make every active L2 call synchronous.

## Observed order, timestamps and neighbor comparison

All six selected host launch records have PID/TID 114/114. Each correlated GEMM and the selected device activities have device 0, context 1, stream 7. The whole-trace device inventories expose only device 0/stream 7 for `kernel`, `gpu_memset`, and `gpu_memcpy` activities. This is the inventory of these process-scoped traces; it is not a machine-wide contention survey.

Each selected linear scope has exactly one kernel with this full symbol:

```text
void fp32_router_gemm_kernel<__nv_bfloat16, 128, 1, 1, 352, 4096, 1>(float*, __nv_bfloat16 const*, float const*)
```

All six use `cudaLaunchKernelExC`, grid `[352, 1, 1]`, block `[128, 1, 1]`, 62 registers/thread, and recorded shared-memory value 16. The launch and kernel have matching `correlation` and `External id`. CPU-scope wall intervals are not used to time-contain the GPU kernel; asynchronous execution can start after the host annotation ends.

For each call, the correlated preceding eviction order is a cast/copy kernel (`unrolled_elementwise_kernel`, 276.224–277.856 us), a 4-byte device memset (0.768–0.800 us), then an int64 `reduce_kernel` (234.912–238.624 us). The GEMM is already enqueued before that reduction finishes. Its recorded start is immediately at the reduction boundary, followed by the routing scope's twelve kernels and two 32-byte DtoD copies. The six selected neighborhoods each contain fifteen kernels: two eviction kernels, one GEMM, and twelve routing kernels. Memory activities were included separately.

All quantities below are microseconds. “Launch queue interval” means GEMM start minus the end of the host launch API. “Reduction boundary” means GEMM start minus the preceding reduction end. “Next routing gap” is the first routing kernel start minus GEMM end. These intervals are distinct from the single-kernel duration.

| Trace / active call | GEMM duration | Launch API duration | Launch queue interval | L2 device span | Reduction boundary | Next routing gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| e344dfd2 / 10 | 3.072 | 7.627 | 92.190 | 520.096 | -0.128 | 1.024 |
| e344dfd2 / 11 | 4.416 | 9.009 | 87.432 | 519.967 | -0.160 | 6.432 |
| e344dfd2 / 12 | 3.072 | 7.453 | 84.034 | 517.183 | -0.160 | 6.528 |
| 3d55773b / 7 | 3.008 | 9.663 | 23.080 | 517.920 | -0.128 | 70.080 |
| 3d55773b / 8 | 4.768 | 9.509 | 72.926 | 516.320 | -0.128 | 17.600 |
| 3d55773b / 9 | 3.040 | 7.576 | 97.017 | 518.977 | -0.160 | 1.184 |

Call 11 is 4.416 us against 3.072 us in both neighbors, an excess of 1.344 us. Call 8 is 4.768 us against 3.008/3.040 us. The first outlier's L2 span is between its neighbors. The second outlier's L2 span is shorter than both neighbors. Neither outlier has a prolonged eviction device span. Both launch queue intervals fall within their respective normal-neighbor ranges; the 9.663 us launch API in normal call 7 is longer than the 9.509 us API in outlier call 8. CPU linear scope duration likewise has no consistent exceptional increase: outlier call 8 is 88.196 us while normal call 7 is 100.294 us.

The following timestamp table retains exact three-decimal offsets. For `e344dfd2`, add `2564664020000.000 us`; for `3d55773b`, add `2564664710000.000 us`. The CSV retains full absolute trace timestamps, correlations, external IDs, L2 cast/memset intervals, and routing-memory timestamps.

| Trace / active call | Reduction start | Reduction end | GEMM host launch start | GEMM device start | GEMM device end |
| --- | ---: | ---: | ---: | ---: | ---: |
| e344dfd2 / 10 | 3663.668 | 3901.812 | 3801.867 | 3901.684 | 3904.756 |
| e344dfd2 / 11 | 4455.379 | 4694.003 | 4597.402 | 4693.843 | 4698.259 |
| e344dfd2 / 12 | 5275.090 | 5511.986 | 5420.339 | 5511.826 | 5514.898 |
| 3d55773b / 7 | 5603.522 | 5840.930 | 5808.059 | 5840.802 | 5843.810 |
| 3d55773b / 8 | 6482.786 | 6717.698 | 6635.135 | 6717.570 | 6722.338 |
| 3d55773b / 9 | 7306.339 | 7544.579 | 7439.826 | 7544.419 | 7547.459 |

For example, outlier call 11 has GEMM correlation 79684 / External id 12914, host launch at `2564664024597.402 us`, device start at `2564664024693.843 us`, and preceding reduction end at `2564664024694.003 us`. Outlier call 8 has correlation 83679 / External id 14267, host launch at `2564664716635.135 us`, device start at `2564664716717.570 us`, and preceding reduction end at `2564664716717.698 us`.

`ts` and `dur` are the retained microsecond trace values. `displayTimeUnit: ms` is a display preference and was not used to multiply either field. Both traces record `baseTimeNanoseconds: 1790857026000000000`; these internal timestamps were not converted into civil wall-clock times. The comparison uses Decimal arithmetic on the selected JSON numbers. Three-decimal reporting preserves the selected values; it does not claim nanosecond measurement accuracy.

## Overlap, synchronization and causal limits

Each GEMM overlaps only the preceding reduction in the recorded interval test, by 0.128 or 0.160 us. That small boundary overlap appears in all four normal calls as well as both outliers, on the same recorded stream. It is not evidence of physical parallel execution or outlier-specific contention. Treat it as a limitation of interpreting the exported start/end boundaries; this sidecar does not assign a CUDA/CUPTI clock-conversion mechanism to it. No positive idle gap between that reduction and GEMM is recorded.

There is no recorded `gpu_memset` or `gpu_memcpy` overlap with any of the six GEMMs. Each eviction memset completes before the reduction; the two routing copies occur after GEMM completion. There is also no other recorded kernel or stream overlapping those GEMMs apart from the shared reduction-boundary condition. This establishes absence of an additional overlapping activity in the retained trace, not absence of external process activity.

There are zero wait/synchronize runtime calls in the six selected neighborhoods. Each full trace has three recorded `cudaDeviceSynchronize` calls; their exact positions are outside the selected intervals:

| Trace | Synchronize start, absolute us | Duration, us | Relation to selected neighborhoods |
| --- | ---: | ---: | --- |
| e344dfd2 | 2564664011465.060 | 6.797 | before |
| e344dfd2 | 2564664032553.138 | 8.244 | after |
| e344dfd2 | 2564664032578.050 | 2.868 | after |
| 3d55773b | 2564664709785.943 | 6.972 | before |
| 3d55773b | 2564664726761.442 | 8.754 | after |
| 3d55773b | 2564664726785.259 | 3.023 | after |

The first wait precedes the inspected calls and the other two follow them. Their individual caller/entry/exit ownership is not inferred from the selected neighborhoods. Their locations rule out a recorded local synchronization wait as the explanation for these two selected outliers.

The 23.080–97.017 us launch queue intervals overlap outstanding preceding reduction work. They do not describe an empty device waiting for a host launch, and they are outside the one-kernel `KERNEL_ONLY` duration. A larger host interval cannot be added directly to the measured 4.416/4.768 us kernel duration. Post-GEMM routing gaps also do not identify the cause of an already completed kernel; the outliers' gaps are within the broad range seen in their normal neighbors.

The observations cannot establish the following: an L2-caused slowdown, the effectiveness/completeness of eviction, SM/memory clock or power state, physical contention from an untraced process, identical cache residency, input-value dependence, or the accuracy of sub-microsecond timestamp boundaries. Launch configuration equality is observed; those unrecorded states are not inferred from it. The traces also do not diagnose the separate H20032 CUDA_EVENT regime, because these are all-dummy KERNEL_ONLY baselines, not simultaneous traces of the earlier unprofiled event samples.

## Findings and disposition

| ID / severity | Finding | Disposition |
| --- | --- | --- |
| V001 / High, admission blocker inherited from the outcome review | H20032 all-dummy linear CV remains 9.485/11.866%, above D31.5. Both longest samples are actual late one-kernel duration outliers, with unchanged launch configuration. This sidecar neither recalculates the CV nor changes samples. | Keep H20032 source timing unadmitted and the unchanged source retries parked. The existing sample population is retained. |
| V002 / Informational, negative attribution evidence | The preceding L2 span, host launch/queue interval, local wait inventory, and additional device activities do not distinguish both outliers from their normal neighbors. | No L2 synchronization/delay intervention, launch-timing correction, or event-allocation repair is selected by this evidence. |
| V003 / Medium, interpretation limit | All six calls have 128–160 ns apparent reduction/GEMM boundary overlap on the same stream. No extra memory activity overlaps GEMM. | Do not label the boundary overlap as physical contention or subtract it from kernel samples. |
| V004 / Medium, unresolved causality | The retained process-scoped trace contains no discriminator for the changed single-kernel execution duration. External activity and relevant hardware/cache states remain unobserved. | Causal attribution remains unresolved. This is a blocker to claiming a causal repair; it is not a new blocker on the main agent's already authorized H20064 collection. |

**Smallest justified next disposition:** close this retained-neighborhood inspection and preserve the selected evidence. It has not yielded a concrete discriminating intervention, so no new GPU action is proposed. The measured common adjacency to L2 is insufficient to select a synchronization, delay, eviction change, clipping rule, or warmup change. A future intervention would require a concrete observed difference that it changes while preserving the measurement question; none is supplied by these two neighborhoods. No generic tooling or additional campaign is justified here.

The main agent's original H20064 full-source follow-up and Faraday's L2-gap work retain their separate ownership. This sidecar provides no training validation, consumed-shape coverage claim, publication, price admission, stage change, or core/timer change.

## Delivered evidence and verification

Evidence directory: `evidence/d31_item2b_h20032_source_variance_20261031/`.

- `read_exact_trace_slices01.py` and `read_exact_memory_slices02.py`: the exact remote stdin programs, bound by the command receipts.
- `trace_slices01.json` and `memory_slices02.json`: selected events and restricted inventories, with the two remotely verified hashes.
- `trace_slices01_command.json`, `memory_slices02_command.json`, and their empty stderr logs: exact execution receipts and limits.
- `summarize_neighborhoods01.py`, `launch_neighborhoods01.csv`, and `synchronize_events01.csv`: offline six-call and six-synchronization comparisons.
- `comparison_receipt01.json` and `comparison_initial_failure01.log`: final PASS and the corrected local symbol assertion failure.
- `checkpoint01.md` and `evidence_index01.json`: completion self-check and evidence hashes; the index excludes itself.

Verification result: two exact remote hashes match in both reads; both remote exits are 0; six correlated single-GEMM neighborhoods have the same device/context/stream and launch configuration; each includes twelve routing kernels; all memory activity overlap checks are complete; no selected neighborhood contains a recorded wait; all six full-trace synchronizations lie outside them. The offline derivation passes. These checks establish the exported evidence and the stated interpretation limits, not a causal diagnosis or production qualification.

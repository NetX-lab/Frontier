"""Finalize the assigned report from existing recovered evidence; perform no new collection."""
import csv
import hashlib
import json
import platform
import shlex
from collections import defaultdict
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent
TASK = OUT.parent.parent
REPORT = TASK / "test_report_2026-10-31_item2b_l2_source_variance.md"
assert not REPORT.exists()

def load(name):
    return json.loads((OUT / name).read_text())

traces = load("original_trace_samples.json")
failures = load("original_failures.json")
reproduction = load("original_variance_reproduction.json")
discriminators = load("l2_launch_discriminators.json")
neighborhoods = load("outlier_neighborhoods.json")
samples = load("all_tp1_scope_samples.json")
assert len(traces) == 3 and len(failures) == 3
assert reproduction["target_kernel_samples"] == 60
assert len(neighborhoods) == 9
by_scope = defaultdict(list)
for sample in samples:
    by_scope[(sample["trace_filename"], sample["operator"])].append(sample)
neighbor_comparisons = []
for neighborhood in neighborhoods:
    if not neighborhood["is_target_max"]:
        continue
    scope_values = []
    for sample in neighborhood["same_repeat_native_scope_samples"]:
        peers = by_scope[(sample["trace_filename"], sample["operator"])]
        reference = median(peer["kernel_ms"] for peer in peers)
        scope_values.append({
            "operator": sample["operator"],
            "scope_event_index": sample["scope_event_index"],
            "duration_us": sample["kernel_ms"] * 1000,
            "same_scope_all_20_median_us": reference * 1000,
            "duration_over_same_scope_median": sample["kernel_ms"] / reference,
            "same_scope_max_call_index_zero_based": max(peers, key=lambda peer: peer["kernel_ms"])["scope_call_index_zero_based"],
        })
    neighbor_comparisons.append({
        "role": neighborhood["role"], "width": neighborhood["width"],
        "operator": neighborhood["operator"],
        "target_max_call_index_zero_based": neighborhood["call_index_zero_based"],
        "trace_sha256": neighborhood["trace_sha256"],
        "same_repeat_scopes": scope_values,
        "interpretation": "The target maximum is not a uniform slowdown of all four adjacent non-embedding scopes. This does not exclude a transient device-state change during only the target kernel.",
    })
(OUT / "same_repeat_discriminators.json").write_text(json.dumps(neighbor_comparisons, indent=2) + "\n")

decision = {
    "date": "2026-10-31",
    "scope": "D31 Item 2b exact original linear source variance; Mill F001 prerequisite",
    "original_failures": [{**item["original_observation"], "original_ledger_index_zero_based": item["original_ledger_index_zero_based"]} for item in failures],
    "recovery_files": 3,
    "recovery_bytes": sum(trace["bytes"] for trace in traces),
    "actual_target_samples": 60,
    "confirmed_attribution": "The original CV is reproduced by recorded durations of a single correlated CUDA kernel per call. Count, name, grid, block, registers, shared memory, device, context and stream are constant within each target. CPU scope, launch duration, preceding L2 work and launch-to-start waiting are excluded from the KERNEL_ONLY statistic.",
    "underlying_cause": "UNKNOWN",
    "ruled_out_explanations": [
        "Accidental addition of CPU scope or queue waiting to the original KO duration.",
        "A varying number of kernels or recorded launch geometry at the target.",
        "A failure explained only by the first traced call.",
        "A uniform multiplicative slowdown of every adjacent non-embedding scope in the target maximum repeat.",
    ],
    "unresolved": [
        "Transient GPU resource contention or clock/device state within an individual kernel.",
        "Profiler duration-recording variability versus physical execution-time variability.",
        "Original linear CUDA_EVENT sample attribution: samples were not persisted.",
    ],
    "evidence_based_producer_timer_l2_intervention": None,
    "measurement_decision": "WITHHOLD_ALL_THREE_PLANNED_L2_INVOCATIONS; NO_REPAIR_OR_ADMISSION_SUPPORTED",
    "withheld_subsets": [
        {"role": "PREFILL", "method": "CUDA_EVENT", "widths": [1]},
        {"role": "PREFILL", "method": "KERNEL_ONLY", "widths": [1]},
        {"role": "DECODE", "method": "KERNEL_ONLY", "widths": [1, 2, 4, 8, 40, 48]},
    ],
    "smallest_future_diagnostic": {
        "status": "PROPOSAL_ONLY_NOT_EXECUTION_READY_NOT_RUN",
        "hypothesis": "The exceptional DECODE TP1 width2 final_residual duration occurs during overlapping GPU execution from another context, rather than solely within the producer's single observed stream.",
        "why_this_case": "It is the largest representative max/median excursion (1.8648648648648651), and its one maximum accounts for 90.02624882778607% of squared deviations. Same-repeat adjacent scopes do not share that excursion.",
        "input": {"role": "DECODE", "method": "KERNEL_ONLY", "producer_profile_method": "record_function", "tp_plan": [1], "num_tokens": [2], "max_num_tokens": 2},
        "boundaries": "Use existing TP and exact-token selections and the original model, inference context, untraced 20-repeat priming forward, synchronization, traced 20-repeat forward, native BF16 callables, all five TP1 scopes and the original per-repeat L2 eviction. Do not isolate the residual kernel or add event/synchronization/eviction changes. The narrower preceding-width history makes this a diagnostic, not reproduction of the entire original sweep.",
        "new_evidence_required": "Read-only all-context GPU kernel activity with timestamp resolution and complete coverage adequate to resolve each approximately 1-3 us target interval; join it to every original-form target launch/correlation and preceding L2 neighborhood. Retain all 20 durations and honest fresh runtime facts. A process-only trace or millisecond utilization/clock polling is insufficient for this discriminator.",
        "outcomes": {
            "overlap_at_long_intervals": "Supports temporal contention as a candidate; overlap alone does not prove causation or justify a repair/admission. Record normal-call overlap too before deciding any separately reviewed controlled measurement.",
            "long_kernel_with_complete_coverage_and_no_overlap": "Excludes overlapping other-context kernel execution as the explanation for that captured long call; clock/device state and profiler recording remain UNKNOWN.",
            "no_long_call_or_incomplete_coverage": "INCONCLUSIVE. Stop after this bounded diagnostic; do not launch retries to obtain a favorable result or interpret a quiet run as a causal explanation.",
        },
        "prerequisite": "An already available read-only capture path must first be shown to provide the required all-context interval coverage without changes to producer/timer/L2. No such path was established in this authorized CPU/SSH sidecar. If unavailable, preserve the hold; do not build generalized tooling or substitute an unchanged retry.",
        "execution_authorized_by_this_report": False,
        "repair_or_qualification_release": False,
    },
    "no_gpu_or_platform_operation": True,
    "no_new_download_after_three_original_traces": True,
    "no_fit_query_fidelity_cache_or_full_stage_check_repeated": True,
    "raw_candidates_and_active_caches_unchanged": True,
    "original_ce_samples_synthesized": False,
    "source_timing_gating_used_as_linear_equivalent": False,
    "prior_design_preservation": load("prior_design_preservation.json"),
    "price_publication": False,
    "routing_switch": False,
    "stage_or_commit": False,
}
(OUT / "measurement_decision.json").write_text(json.dumps(decision, indent=2) + "\n")

lines = [
    "# D31 Item 2b original linear source-variance evidence — October 31, 2026",
    "",
    "## Modification History", "",
    "| Date | Change |", "| --- | --- |",
    "| 2026-10-31 | Recover exactly three original linear traces, bind the frozen rejected observations, reproduce their samples and record bounded timing attribution and the measurement decision for Mill F001. |", "",
    "**Disposition: the original CV failures are reproduced in actual recorded CUDA kernel durations; the underlying cause remains UNKNOWN. No timer, L2 eviction or producer intervention is supported. All three previously designed L2 invocations remain withheld.** Recovery and the assigned CPU attribution/report are complete. A single-case, observation-only diagnostic is specified below as a proposal; it is neither staged nor executed and does not release the retry queue.", "",
    "This report continues the existing raw-linear assignment and reuses the completed trainer, missing-width design and Mill review. It does not remap the 28 gaps or repeat producer execution, training, queries, fidelity, cache or stage verification. The completed missing-width design and its evidence remain unchanged. All prose and retained raw evidence are in English; original machine errors and statistics retain their values.", "",
    "## Exact recovery and original row binding", "",
    "Only the two original personal-cloud trace directories were listed over `ssh shai-ycfeng`. PREFILL contains four traces and DECODE eighteen, with unique modification times within each directory. The frozen producer uses one visible GPU, TP plans `[1,8]` in that order and descending exact-token order: PREFILL `[6128,1]`; DECODE `[48,40,32,24,16,8,4,2,1]`. TP1 scope deduplication retains the first existing statistics. These facts identify the selected first-TP-plan traces; all five original TP1 scope/count/statistic summaries then validate each proposed binding. Modification-time order alone is not the binding proof.", "",
    "The original stage manifests identify source commit `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`. `producer_order_binding.json` retains the manifests and seven selected original source-file excerpts with matching manifest entries. That was a targeted order/timer/L2 read, not a new full verifier.", "",
    "All row, ledger, trace-order and call indices below are zero-based; CSV row index excludes the header.", "",
    "| Frozen target | CSV row | Ledger index | Trace order | File | Bytes |",
    "| --- | ---: | ---: | ---: | --- | ---: |",
]
labels = ["D2 residual", "D4 post-attention norm", "P1 input norm"]
for trace, failure, label in zip(traces, failures, labels):
    lines.append(f"| {trace['role']} / KO / TP1 / width {trace['num_tokens']} / `{trace['operator']}` | {trace['original_csv_row_index']} | {failure['original_ledger_index_zero_based']} | {trace['trace_mtime_order_index']} | `{Path(trace['local_path']).name}` | {trace['bytes']:,} |")
lines += ["", "Exactly three files, **1,382,327 bytes**, were downloaded to `/data/ycfeng/tmp/d31_l2_source_variance_20261031_01/`. Remote SHA-256 and local SHA-256 match for every file. Remote size and modification time were unchanged across the remote hash read. No trace bulk download, cloud write or unrelated directory access occurred.", ""]
for trace, label in zip(traces, labels):
    lines += [f"**{label}:**", "", f"- SHA-256, local = remote: `{trace['remote_sha256']}`.", f"- Local raw file: `{trace['local_path']}`.", f"- Exact SSH restoration source: `{trace['path']}`.", f"- Worker/cloud equivalent: `{trace['restoration_cloud_path']}`.", ""]
lines += [
    "`recovered_trace_index.json` records full paths, nanosecond modification times, byte counts, hashes and exact per-file SSH command arrays. `original_failures.json` preserves the original ledger objects, ledger indices, source CSV receipts and rejection reasons. The D4 norm locator is ledger index **196**; ledger 199 is D2 residual and ledger 33 is P1 input norm.", "",
    "## Reproduction of all target samples", "",
    "The offline projection follows the original `RecordFunctionTracer` rules: a `vidur_*` user annotation contains the CUDA runtime/driver launch strictly inside its CPU interval; the launch correlation identifies the first matching CUDA kernel; only that kernel's recorded `dur` is added. CPU scope time, launch time, preceding eviction work and launch-to-kernel-start queue waiting are not included. No zero-time fallback is used.", "",
    "**PASS:** fifteen original TP1 scope summaries and all 105 statistic fields match their original CSVs within `1e-12`; the maximum absolute numerical difference is `4.336808689942018e-19`. Each trace has twenty samples for `input_cast`, both layer norms and `final_residual`, plus twenty-one embeddings, exactly as the original summaries record. The complete 303 scope samples are retained in `all_tp1_scope_samples.json`; the sixty requested target kernel samples are retained in `target_kernel_samples.csv` and `original_trace_samples.json` with original scope/launch/kernel events and indices.", "",
    "| Target | Original/reproduced CV | Median (us) | Maximum (us) | Maximum call | Max / median | Maximum share of squared deviations | Original admission |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
]
for item, label in zip(discriminators, labels):
    s=item["summary"]
    cv=next(t["target_cv"] for t in traces if t["role"]==s["role"] and t["num_tokens"]==s["width"])
    lines.append(f"| {label} | {100*cv:.6f}% | {s['kernel_median_us']:.3f} | {s['kernel_us_at_max']:.3f} | {s['target_max_index']} | {s['kernel_max_over_median']:.4f} | {100*s['max_sample_share_of_squared_deviation']:.4f}% | FAIL (`CV > 5%`) |")
lines += ["", "The twenty actual per-kernel durations for each target are below, in original call order. Units are microseconds. These are direct projections of the original trace records, not synthetic samples.", "", "| Call | D2 residual | D4 post-attention norm | P1 input norm |", "| ---: | ---: | ---: | ---: |"]
for i in range(20):
    values=[trace["target_kernel_ms"][i]*1000 for trace in traces]
    lines.append(f"| {i} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |")
lines += [
    "", "The original rejection is preserved: every selected observation has `candidate=false`, `reasons=cv`, twenty samples and kernel count one. No value is clipped, removed or admitted. Original CUDA_EVENT linear sample arrays were **not persisted**. This report cannot reconstruct their outliers, attribute their event endpoints or use unrelated MoE samples as equivalent evidence.", "",
    "## Bounded timing attribution and outlier neighborhoods", "",
    "Within each target's twenty samples, kernel name, count, grid, block, registers, shared memory, device, context and stream are unchanged. D2 launches `_add_fp32` with grid `[8,1,1]`, block `[128,1,1]`, 31 registers/thread and 4096 shared-memory bytes. D4 BF16-input RMSNorm uses grid `[4,1,1]`, block `[128,1,1]`, 78 registers/thread and 16 shared-memory bytes. P1 FP32-input RMSNorm uses grid `[1,1,1]`, block `[128,1,1]`, 80 registers/thread and 16 shared-memory bytes. The full native kernel names and actual event arguments are retained. All three traces identify NVIDIA H200, 132 SMs, device 0, context 1 and stream 13; this is recorded metadata, not a new platform inspection.", "",
    "The maxima occur at calls 4, 16 and 1, rather than call 0. Excluding only the first call as a diagnostic calculation leaves CV at 18.564353%, 15.696878% and 12.112754%. This rules out a first-traced-call-only explanation. It is not an admission calculation and no sample is dropped.", "",
    "The original eviction callback sums a uint8 buffer sized at twice the actual L2 size. Each trace contains forty nested CPU `aten::sum` records, giving twenty outer eviction calls. Each repeat's preceding GPU neighborhood is conversion/copy, a four-byte memset and a long reduction, outside the operator scopes on stream 13. The full GPU span is approximately 0.52 ms. The observed launch-to-kernel-start interval increases across the traced forward to 3.424, 3.473 and 3.531 ms respectively. That waiting is excluded from KO duration; its growth is not evidence that it causes the microsecond kernel outlier.", "",
    "| Target at its maximum | CPU scope max / median (us) | CUDA launch max-call / median (us) | Preceding L2 span max-call / median (us) | Target start minus launch start (us) |",
    "| --- | ---: | ---: | ---: | ---: |",
]
for item,label in zip(discriminators,labels):
    s=item["summary"]
    lines.append(f"| {label} | {s['cpu_scope_at_max_us']:.3f} / {s['cpu_scope_median_us']:.4f} | {s['launch_duration_at_max_us']:.3f} / {s['launch_duration_median_us']:.4f} | {s['l2_span_at_max_us']:.4f} / {s['l2_span_median_us']:.4f} | {s['launch_to_start_at_max_us']:.4f} |")
lines += [
    "", "The D2 residual maximum coincides with that trace's longest L2 span, about 1.32% above its median, while residual duration is 86.49% above its median. D4 and P1 maxima do not coincide with their longest L2 spans; D4 host scope and L2 span are essentially median. The maximum CUDA launch duration is at call 0 for all three traces. These observations do not support a consistent L2-duration or host-launch-duration cause.", "",
    "The adjacent non-embedding scope durations in each maximum repeat provide a second local discriminator. Ratios below use each scope's own twenty-sample median, not another operator's price.", "",
    "| Maximum repeat | input_cast / median | input_layernorm / median | post_attention_layernorm / median | final_residual / median |",
    "| --- | ---: | ---: | ---: | ---: |",
]
for compare,label in zip(neighbor_comparisons,labels):
    values={s["operator"]:s["duration_over_same_scope_median"] for s in compare["same_repeat_scopes"]}
    lines.append(f"| {label}, call {compare['target_max_call_index_zero_based']} | {values['input_cast']:.4f} | {values['input_layernorm']:.4f} | {values['post_attention_layernorm']:.4f} | {values['final_residual']:.4f} |")
lines += [
    "", "A uniform whole-repeat slowdown does not explain these maxima: D4 cast and residual remain exactly at median; P1 cast is near median and the later norm is below median. A transient device-state change during only one kernel remains possible. Sparse launch grids are observed geometry, not proof of contention, a clock transition or a kernel defect. Original traces provide neither dynamic clocks/hardware counters nor complete other-context activity; recorded CUPTI durations alone do not prove whether their variability is entirely physical.", "",
    "`outlier_neighborhoods.json` retains nine exact neighborhoods: maximum +/- one call for each target, including preceding L2 GPU events, launch correlations, scope events, same-repeat native calls and nearby following GPU events. `l2_launch_discriminators.json` retains all twenty L2 neighborhoods per trace and summary comparisons. `same_repeat_discriminators.json` records the additional local ratios from the already extracted scope samples; no trace or producer is rerun for them.", "",
    "**Confirmed discriminator:** variance is in one recorded CUDA kernel duration, with constant count and geometry, rather than CPU/queue time accidentally entering KO statistics. **Underlying cause: UNKNOWN.** Attribution to L2 eviction, clock policy, external contention, event initialization or a source implementation bug would go beyond this evidence.", "",
    "## Measurement decision and smallest subsequent diagnostic", "",
    "Mill F001 is answered here by the requested chain: exact raw linear evidence -> bounded timing attribution -> an explicit discriminator and measurement decision. This report supplies the prerequisite record; it does not declare the review finding closed on the reviewer's behalf or authorize L2 execution. F002 and the completed design remain untouched for main integration.", "",
    "The intervention justified now is **none**. Preserve the original timer, model callables, L2 buffer/reduction, inference context, all samples and the <=5% within-run admission gate. Do not trim maxima, alter the threshold, add synchronization, substitute CUDA_EVENT prices, introduce an event-preparation fix or publish diagnostic prices. The three designed PREFILL CE `[1]`, PREFILL KO `[1]` and DECODE KO `[1,2,4,8,40,48]` invocations remain withheld. Stable independently collected gating observations cannot release linear rows. The reviewed PREFILL source-timing diagnostic measures gating linear/top-k only; its event intervention did not consistently improve both repeats. Its retained result is reused, not rerun or relabeled as linear evidence.", "",
    "If main elects a separately reviewed follow-up, the smallest new diagnostic is **one DECODE / TP1 / width2 / `record_function` case**, testing a specific unresolved hypothesis: the exceptional residual interval overlaps GPU execution from another context. Choose this case because its target maximum is 1.865 times median and accounts for 90.03% of squared deviations, while the adjacent scopes do not share that excursion.", "",
    "Use the unchanged producer's existing TP and exact-token selections (`TP=[1]`, tokens `[2]`, max tokens 2), original untraced twenty-repeat priming forward, original synchronization, traced twenty-repeat forward, original per-repeat L2 eviction and all five TP1 scopes. Retain native BF16 callables, model/role/method/cache contracts and honest fresh runtime facts. Do not replace the forward with an isolated residual loop. A narrower preceding-width history differs from the full original sweep, so this remains a diagnostic observation, not reproduction or qualification of the old sweep.", "",
    "The added discriminator must be **read-only, complete all-context GPU activity**, with adequate timestamp resolution to join each approximately 1-3 us residual interval to competing kernel intervals. Keep all twenty target durations, original-style correlation records and preceding L2 neighborhoods. A process-only trace or millisecond utilization/clock polling cannot establish absence of overlap at these intervals. No producer/timer/L2 modification or new production knob is proposed.", "",
    "| Diagnostic outcome | Permitted interpretation and next decision |",
    "| --- | --- |",
    "| Complete capture shows other-context execution overlapping long residual intervals | Temporal contention becomes a supported candidate. Compare overlap in normal calls too; overlap alone is not causal proof and does not justify repair, scheduling control or admission. Decide any controlled follow-up separately. |",
    "| A long residual call has complete interval coverage and no other-context kernel overlap | Exclude overlapping other-context kernel execution for that captured call. Clock/device state and profiler recording remain UNKNOWN; keep the hold. |",
    "| No long call occurs, coverage is incomplete, or the observer changes the measurement regime | INCONCLUSIVE. Stop this bounded diagnostic; do not retry until a favorable result or treat one quiet observation as attribution. |", "",
    "**Readiness limit:** this CPU/SSH assignment established no existing capture path that guarantees the required all-context microsecond coverage. The proposal is not execution-ready; first verify such a read-only facility within main's separate diagnostic authorization. If none exists, keep L2 withheld rather than building generalized tooling or submitting a plain retry as a substitute. No diagnostic was implemented, staged or launched here. This is the smallest missing measurement requirement; it is not evidence for a source repair.", "",
    "## Commands, environment, retained errors and limits", "",
    f"Local offline environment: `/data/ycfeng/envs/frontier-py310/bin/python`, Python {platform.python_version()}, standard-library JSON/CSV/statistics/hashlib/subprocess only. CWD is `/data/ycfeng/Frontier/.worktrees/step5-preview`. All heavy reads/recovery/extraction use a 31,457,280 KiB virtual-memory limit and a 60-second timeout. Raw temporary files stay under `/data/ycfeng/tmp`; no Docker, GPU or platform command is used.", "",
    "Executed recovery/extraction command forms (script paths are under this report's matching evidence directory; remote code is sent on stdin, and every remote path is in the two authorized original directories):", "",
    "```sh", "ulimit -Sv 31457280",
    "EVIDENCE=/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_source_variance_20261031",
    "PYTHON=/data/ycfeng/envs/frontier-py310/bin/python",
    "timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'ulimit -Sv 31457280; timeout 60s python3 -' < \"$EVIDENCE/list_original_traces_remote.py\" > \"$EVIDENCE/remote_trace_inventory.json\" 2> \"$EVIDENCE/remote_trace_inventory_stderr.txt\"",
    "timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'ulimit -Sv 31457280; timeout 60s python3 -' < \"$EVIDENCE/hash_selected_traces_remote.py\" > \"$EVIDENCE/remote_selected_trace_hashes.json\" 2> \"$EVIDENCE/remote_selected_trace_hashes_stderr.txt\"",
    "timeout 60s \"$PYTHON\" -B \"$EVIDENCE/recover_three_traces.py\" > \"$EVIDENCE/recovery_stdout.json\" 2> \"$EVIDENCE/recovery_stderr.txt\"",
    "timeout 60s \"$PYTHON\" -B \"$EVIDENCE/extract_original_samples.py\" > \"$EVIDENCE/sample_extraction_stdout.json\" 2> \"$EVIDENCE/sample_extraction_stderr.txt\"",
    "timeout 60s \"$PYTHON\" -B \"$EVIDENCE/inspect_outlier_neighborhoods.py\" > \"$EVIDENCE/neighborhood_stdout.json\" 2> \"$EVIDENCE/neighborhood_stderr.txt\"",
    "timeout 60s \"$PYTHON\" -B \"$EVIDENCE/complete_source_variance_report.py\" > \"$EVIDENCE/completion_stdout.json\" 2> \"$EVIDENCE/completion_stderr.txt\"",
    "```", "",
    "Each actual per-file download command, including the exact remote `cat -- <path>` command, is preserved in `recovered_trace_index.json`. Recovery, extraction and neighborhood commands completed with exit zero; corresponding retained stderr files are empty. There was no suppressed SSH/source-extraction error. The first final-report writer invocation failed with a Python SyntaxError caused by unescaped quotes in report text; the full original stderr is retained in `completion_stderr_attempt01.txt` and the exit/correction in `completion_attempt01.json`. Only the report writer was corrected and rerun; no recovery, extraction or measurement was repeated. The original measurement failures remain in `original_failures.json` and `original_variance_reproduction.json`; successful offline extraction is not a qualification PASS.", "",
    "Expected/actual checks: exactly three recoveries and equal remote/local hashes PASS; all five scope summaries per trace and 105 statistics PASS; sixty target samples plus nine neighborhoods retained PASS; unchanged original within-run CV gate FAIL for all three targets; underlying cause UNKNOWN; all planned L2 execution/price/routing releases withheld. Original CE sample attribution remains unavailable.", "",
    "The final evidence index lists every retained evidence file's bytes and SHA-256; raw large files remain at the three exact local/cloud paths above. The completion audit checks report/evidence structure from existing records only. The scoped check-progress self-check records completion of this assignment and leaves shared records unchanged. No trainer/fit/query/fidelity/cache/full-verifier, source-stage construction, additional cloud download, raw/candidate/cache mutation, core edit, shared document edit, Git stage or commit occurs during completion.", "",
    "Persistent writes are confined to this report and `evidence/d31_item2b_l2_source_variance_20261031/`. `prior_design_preservation.json` records the previously completed design SHA-256 `7dadacc84436a0cd4ea98ab77ccc3a214b2ed9252ffcd0c99518d633d640d5ae` and equality to its completed index; this sidecar has made zero writes to that design or its evidence. Main retains independent ownership of native H20064 collection and Parfit of gating-trace attribution.", "",
]
REPORT.write_text("\n".join(lines))

checkpoint = """## 1. Planned completion

**Modification History**

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete the scoped raw-linear attribution checkpoint; preserve main and completed design records. |

**Totals:** PASS 5 | BLOCKED/FAILED/SKIPPED 0 | TODO 0

| Assigned subtask | Status | Evidence |
| --- | --- | --- |
| Recover only the three requested original files | PASS | recovered_trace_index.json: 3 files, 1,382,327 bytes, matching local/remote hashes. |
| Bind exact original row and scope samples | PASS | original_failures.json and original_variance_reproduction.json: 15 summaries, 105 fields, 60 targets. |
| Attribute the bounded timing evidence | PASS | l2_launch_discriminators.json, outlier_neighborhoods.json and same_repeat_discriminators.json; cause remains UNKNOWN. |
| Record discriminator and measurement decision | PASS | measurement_decision.json: no supported repair; three L2 invocations withheld; one conditional diagnostic proposal. |
| Deliver assigned report and matching evidence | PASS | test_report_2026-10-31_item2b_l2_source_variance.md; completion index and audit. |

## 2. Drift detection

**Conclusion:** No drift found in this sidecar.
**Window:** Existing raw-linear recovery through final report. **Frontier:** Exact recovery -> bounded attribution -> decision -> delivery, as requested and required by Mill F001. Main native collection and Parfit gating attribution remain independent owners.

| Pattern | Verdict | Evidence |
| --- | --- | --- |
| D1 Tooling polish | CLEAR | Existing recovery/extraction is reused; no general tooling or new producer checks. |
| D2 Retry loop | CLEAR | No GPU measurement or fit/query retry occurs; unknown cause results in a hold. |
| D3 Side quest | CLEAR | Reads and new local ratios support only the assigned raw-linear attribution. |
| D4 Stalled frontier | CLEAR | User delegates disjoint native/gating work elsewhere and directs this sidecar only. |
| D5 Gold-plating | CLEAR | Only the assigned report/evidence is written; no source fix or broader design. |
| D6 Analysis sprawl | CLEAR | Existing analysis is completed with a concrete hold and conditional measurement discriminator. |
| D7 Off-route | CLEAR | Three-trace SSH limit, personal-cloud scope, no GPU, no repeated fits/coverage/cache checks and stable completed design are preserved. |

**Document check:** S1-S6 show no additional defect in this assigned slice under the latest explicit scope. Mill F001 is a real execution prerequisite, now answered by the report; F002 and design integration remain outside the write scope. No invented generation/fingerprint blocker or cross-method admission is introduced.
**Attribution:** None.

## 3. Route correction

**Branch:** A, latest assigned scope is sound; leave shared requirements, plan, progress, design and review unchanged.

**Drift behavior to stop:** None.

**Next route:**
1. Deliver the completed report and evidence to main -> done when exact paths and UNKNOWN/withheld decision are returned.
2. Parallel: main native H20064 collection | Parfit gating attribution, under their existing scopes.
3. Any future linear measurement remains conditional on a separately reviewed, available read-only discriminator; a plain retry is not a substitute. This proposal is not an unfinished execution obligation of this CPU assignment.

## 4. Three points to watch

1. Recorded kernel durations reproduce all three original rejected CVs; no repair or admission is justified.
2. Other-context activity, dynamic device state and profiler effects remain unobserved; the proposed minimal diagnostic is not execution-ready.
3. Original CE raw arrays are absent; the completed 28-gap design and all candidate/cache/shared records stay unchanged.
"""
(OUT / "check_progress.md").write_text(checkpoint)
with (OUT / "target_kernel_samples.csv").open(newline="") as handle:
    csv_rows = list(csv.DictReader(handle))
assert len(csv_rows) == 60
assert all(not trace["target_cv_gate_pass"] for trace in traces)
assert all(trace["local_sha256"] == trace["remote_sha256"] for trace in traces)
assert all(not item["original_observation"]["candidate"] for item in failures)
assert REPORT.read_text().count("| Call | D2 residual") == 1
stderr = {path.name: path.stat().st_size for path in OUT.glob("*stderr.txt")}
assert all(size == 0 for size in stderr.values()), stderr
commands = {
    "finalization": ["ulimit -Sv 31457280", "timeout 60s /data/ycfeng/envs/frontier-py310/bin/python -B " + str(Path(__file__).resolve()) + " > " + str(OUT / "completion_stdout.json") + " 2> " + str(OUT / "completion_stderr.txt")],
    "per_file_recovery": [trace["recovery_command"] for trace in traces],
    "prior_command_forms": "Exact script paths and stdout/stderr redirections are recorded in the report; recovery command arrays are in recovered_trace_index.json.",
}
(OUT / "completion_commands.json").write_text(json.dumps(commands, indent=2) + "\n")
audit = {
    "status": "ASSIGNED_REPORT_AND_EVIDENCE_COMPLETE",
    "report": str(REPORT),
    "python": platform.python_version(),
    "recorded_trace_files": len(traces), "recorded_trace_bytes": sum(trace["bytes"] for trace in traces),
    "actual_target_csv_rows": len(csv_rows), "original_scope_samples": len(samples), "outlier_neighborhoods": len(neighborhoods),
    "original_statistic_fields_matched": reproduction["original_statistic_fields_matched"],
    "all_original_targets_still_rejected": True,
    "stderr_file_bytes": stderr,
    "raw_or_producer_reexecution_during_finalization": False,
    "durable_write_scope": [str(REPORT), str(OUT)],
    "preservation_evidence": "prior_design_preservation.json; finalization has zero write operations outside the declared scope",
    "underlying_cause": "UNKNOWN",
    "supported_intervention": None,
    "l2_execution_released": False,
}
(OUT / "completion_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
index = []
for path in [REPORT] + sorted(OUT.iterdir()):
    if path.name in {"evidence_index.json", "completion_stdout.json", "completion_stderr.txt"}:
        continue
    if path.is_file():
        raw = path.read_bytes()
        index.append({"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
(OUT / "evidence_index.json").write_text(json.dumps({
    "date": "2026-10-31", "files": index,
    "excluded_from_self_index": ["evidence_index.json", "completion_stdout.json", "completion_stderr.txt"],
    "completion_streams": "Non-final stdout/stderr omitted to avoid hashing an open file; exact final completion streams are retained separately.",
    "raw_trace_restoration_index": str(OUT / "recovered_trace_index.json"),
}, indent=2) + "\n")
print(json.dumps(audit, indent=2))

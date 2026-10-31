# D31 Item 2b gating live-domain review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Close reviewed finite gating diagnostic without source admission; retain original42/63 fit progress and sole consumer. |
| 2026-10-31 | Record independent experiment-design review and deterministic resolution of the evaluation-input ambiguity. |

## Component and reviewer

Finite native gating-linear experiment; independent Codex reviewer Bernoulli (`01a190c9-c795-79a0-ba13-838f5a9dc5c9`). Inspected the design, 14 selected native rows, binding audit, native GateLinear/source context, profiling cell/timer/L2/inference path and original controls. No fits, GPU operations or state edits were performed by the reviewer.

## Findings and resolution

No P0/P1 design blocker. P2: BF16 gathered16/physical8/live7 corresponds to two actual inventory contexts. The parent fixed all eight evaluation tuples in `experiment_plan.json` before execution. The selected tuple is `h200_32_decode_00326/lane0`; `00374/lane1` is explicitly omitted. The stage dry-run independently enumerates 26 controlled plus eight evaluation calls with eight distinct evaluation tuples.

The reviewer confirms that per-lane cached materialization, restoration before evaluation, unchanged native source preparation, normalized native binding and original inference/timer/L2 behavior are necessary. A favorable result permits only a later narrow production design; it cannot explain old CV failures, establish general latency invariance or admit prices.

## Implementation review

Independent Codex/Bernoulli implementation review is complete: Standards0 findings and Spec0 findings, no P0/P1/P2. The review checks exact34 calls and original eval inputs, per-lane hidden reuse, patch restoration, inference/source preparation/timer/L2, trace association, NumPy and typed metadata serialization, worker scratch/personal-cloud placement and preserved native preflight. The staged script matches the repository file. The original plan native binding matches except for the required new generation. Parent CPU verification confirms the complete reverse order, unchanged control peer frames and exact eight missing keys. The existing stage is ready for one native execution; no invariance or numerical admission result is claimed.

## Native outcome and recovery review

Independent Codex/Bernoulli review is complete with no new P0/P1/P2 findings. All six disjoint trace batches exit0 and cover34 unique calls/paths,680 samples, matching receipts and final results. The reviewer independently recalculates all8 errors and confirms370 qualified original training observations supply the reference, with no diagnostic/held-out contamination. Quality28/34, controlled22/26 and evaluation6/8 are correct; maximum qualified error2.3173%. Two physical8 evaluation CV failures prevent full8-gap admission.

The original CSV omission of `runtime_stack_signature/evidence_kind` was discovered after the initial implementation review. Its values remain absent; actual runtime versions and source/image facts remain evidence, without synthesized labels. The future producer's two-line helper correction matches the original main entry, leaves timing unchanged, and has14 passing metadata checks plus unchanged34-call planning output. The sealed run is unchanged.

The two collection timeouts are preserved. Moving per-trace metadata operations out of summary reading reduces that summary to1.655s; all trace operations still complete in six bounded batches. This supports the stated I/O hypothesis without claiming a general filesystem result.

Decision follows design stop condition4: keep exact physical/live source support, original CV cause UNKNOWN and general latency invariance NOT_ESTABLISHED. No retry, core/domain change, price or routing publication. Resume the original collector/fits/support path. The reviewer performed read-only checks and did not control any live workload.

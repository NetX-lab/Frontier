# D31 Item 2b: investigate the gating-linear live-count domain

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Close reviewed finite gating diagnostic without source admission; retain original42/63 fit progress and sole consumer. |
| 2026-10-31 | Apply independent design review: freeze all eight evaluation inputs before execution; verify 34 exact planned calls. |
| 2026-10-31 | Propose a finite controlled native comparison for the eight newly observed H20032 source gaps; no production-domain change yet. |

## Problem and evidence

The original H20032 decode package has eight `moe_gating_linear` source keys without any training observation meeting D31.5. They cause 426 source-operator uses across 258 retained balanced-schedule forwards. The completed raw-quality review is `review_2026-10-31_item2b_h20032_decode_quality.md`. All eight keys are active sources; their failed rows remain excluded. Existing held-out source inputs do not test any of them.

The current source curve requires an exact `(num_tokens, live_routing_token_count)` pair. Native-source inspection suggests that the second dimension may unnecessarily restrict gating linear. `SigmoidBiasGatingNetwork.forward` times only `self.gate(hidden_states)` before installing mask/position context for the subsequent routing operation. `_profile_position_cell` materializes the complete physical tensor. The installed H200 GateLinear dispatch for FP32 `(4096,352)` with physical rows8/16/24 calls `fp32_router_gemm` based on tensor shape and reads no live count or forward mask. The observed GateLinear and native Step5 caller hashes match the original installed-source receipt; current profiling source matches the frozen stage.

This establishes shape and dispatch independence in the inspected implementation. It does not establish measured latency invariance across source contexts or explain the old CV failures. The proposed work tests that missing claim. It does not rerun the old source/L2 variance experiment, repair its timer, change CV, admit a failed row or model a complete step.

## Proposed finite experiment

Use one H200, `step_main`, non-preemptible, through this session's personal local StepMind Python backend. Original decode collection/fits and the sole support consumer continue unchanged. Use the pinned position-cyclic image, installed source listing, clean16d83e79 source and existing offline dependencies. Build a fresh stage directory. Verify the complete staged sources, shell syntax and actual diagnostic planning CLI before submission. Only original task-owned jobs may be controlled, and any GPU stop uses `rjob_stop.sh`.

Five source partitions cover all eight missing keys. Each comparison retains role DECODE, TP8/DP2/EP16, KERNEL_ONLY, routed group/precision, complete native binding, gathered width and `standalone_legacy`. Existing qualified active keys provide controls:

| Routed group | Gathered / source physical rows | Control live count | Target live counts |
| --- | --- | ---: | --- |
| 3-87 | 16 / 8 | 6 | 4,5 |
| 3-87 | 32 / 16 | 8 | 1 |
| 3-87 | 48 / 24 | 1 | 2 |
| 88-90 | 16 / 8 | 5 | 4,7 |
| 88-90 | 48 / 24 | 3 | 4,9 |

There are thirteen controlled variants. For each partition, keep the same wrapper, gate weights and cached source hidden tensors. Derive legal source frames by changing only the selected source's positions/query lengths/live mask at the fixed physical width; keep its peer frame and all other dimensions fixed. Record every exact frame. Use the existing `_profile_position_cell` and `_profile_cell_callable` path, including the original source preparation, timers, L2 eviction, inference mode, warmup and twenty observations. The only controlled input substitution is reusing the same previously materialized hidden tensors through the wrapper's materialization method. Do not copy or modify the timing loop or replace the native callable with an isolated synthetic GEMM.

Run the thirteen variants once in a declared order and once in reverse order. Each execution retains all twenty samples and the full trace. The second pass describes order/repetition sensitivity; it does not select the more favorable observation. A source kernel/count mismatch or differing complete native binding invalidates the comparison for that partition.

Outside every timed section, compare GateLinear outputs for the unchanged hidden tensor before and after binding each source frame. Retain the equality result, shape/dtype and native callable identity. Inspect trace kernel name, geometry and count for every variant; these are measured operator checks, not a KV/native qualification campaign. No whole-model output or checkpoint is required.

Separately evaluate the eight exact missing source keys using their retained original inventory inputs and ordinary fresh materialization through `_profile_position_cell`, once each, with no hidden-tensor substitution. Those observations remain independent evaluation-only evidence for a possible source-domain change. Do not add them to training or replace failed original training rows. They preserve actual low-live source contexts that the existing held-out set omits. Record their complete native source/binding facts. The experiment therefore makes thirty-four finite cell calls:26 controlled and8 evaluation-only, each with the unchanged warmup and20 active observations. It does not collect gathered-rank cells or other measurement families.

Large traces remain in `/mnt/codesign-exp/ycfeng`; local summaries retain exact cloud paths. The worker uses local scratch for active tracing and publishes completed artifacts through the existing stage/worker mechanism. No changes to core, existing profile tables, original caches or the ongoing collector are part of preparation or execution.

## Analysis and stop conditions

1. Verify native source, complete selected identity, fixed input/weights, output equality and trace dispatch/count before interpreting timing. Keep all failed observations visible.
2. Apply the unchanged twenty-sample, positive integral count and CV<=5% rule to each observation. Compare all paired medians and count values; report absolute and relative differences. Independent second-median agreement remains diagnostic under D31.5. Do not merge favorable rows from the two passes.
3. The eight evaluation-only target observations must independently pass their own quality checks to support timing-accuracy claims about those keys. Evaluate a proposed physical-row model only against qualified held-out observations. Record excluded points and every prediction error; a supported domain is not an accuracy claim.
4. If the controlled comparison changes dispatch/output, lacks complete binding, has insufficient qualified target evidence, or shows a systematic live-dependent latency difference, keep current exact support. Report the unresolved cause. Do not repeat until a favorable outcome, loosen the threshold or substitute another measurement family.
5. A supported outcome permits a separate narrow core design/review for this native `moe_gating_linear` implementation only. Preserve role/topology/group/precision/family/native-binding/gathered-width/context identity, paired duration/count ownership and truthful estimation provenance. Existing empty/all-dummy exact rules and every other source operator remain unchanged. No core implementation is selected by this experiment design.

The subsequent production design must state how qualified existing training rows supply an active physical-row estimate, how cache identity reflects the actual changed semantics, and how the original failed and held-out rows remain excluded. It needs the ordinary source review, affected checks and a fresh77/77 fidelity comparison if core behavior changes. Existing63-partition original fits are never discarded or repeated for this diagnostic. Actual position-priced schedule support and clean G/E remain later acceptance steps.

## Review status

Independent Codex reviewer Bernoulli found no P0/P1 design blocker. Finding P2 was the ambiguous BF16 gathered16/physical8/live7 evaluation input. The planning manifest now deterministically selects `h200_32_decode_00326/lane0`; `h200_32_decode_00374/lane1` is explicitly untested. No choice may change after seeing timings. The exact evaluated cells are:

| Group | Gathered / physical | Live | Original input | Lane |
| --- | --- | ---: | --- | ---: |
| 3-87 | 16 / 8 | 4 | h200_32_decode_00230 | 1 |
| 3-87 | 16 / 8 | 5 | h200_32_decode_00230 | 0 |
| 3-87 | 32 / 16 | 1 | h200_32_decode_00033 | 0 |
| 3-87 | 48 / 24 | 2 | h200_32_decode_00122 | 1 |
| 88-90 | 16 / 8 | 4 | h200_32_decode_00230 | 1 |
| 88-90 | 16 / 8 | 7 | h200_32_decode_00326 | 0 |
| 88-90 | 48 / 24 | 4 | h200_32_decode_00228 | 1 |
| 88-90 | 48 / 24 | 9 | h200_32_decode_00442 | 0 |

Controlled variants reuse each selected source frame, with its lane ID rebound to the control lane; the control peer frame is unchanged. The same wrapper and separately cached hidden tensor for each lane are retained across globally forward and reverse orders. Evaluation restores ordinary materialization. This is a finite diagnostic, with no price admission, routing switch or new E2E result. Implementation review and native execution are separate steps.

## Executed disposition

The finite run and independent outcome review are complete; see `test_report_2026-10-31_item2b_gating_live_domain.md` and its review. All34 traces are reconciled, but only6/8 evaluation observations qualify. Apply stop condition4: keep existing exact source support and do not repeat this experiment. This design does not authorize a production-domain change. The original missing metadata labels are retained as a limitation; no native result is rewritten.

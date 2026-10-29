# D31 Item2b numerical analysis review

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Complete one ordinary numerical-admission review and close its held-out-pair finding. |

## Component and reviewer

Component: tests/integration/step5_pd/moe_curve_analysis.py and
 tests/unit/test_step5_moe_curve_analysis.py. Reviewer: Codex McClintock,
agent01a1895f-6200-7e72-bc06-b98f5991b22f. Static review only; no reviewer test,
GPU operation or source mutation. Scope follows D31.5/D31.10 and the finite
operator measurement plan's admission/held-out requirements.

## Finding and disposition

P2: the initial report omitted explicit h09_order/h09_lane and h16_order/h16_lane
comparisons. Corrected with declared pairs, frozen-ID/global-position checks,
complete method/operator/native/physical lane/rank joins, and paired actual and
predicted duration/count differences. Both sides retain quality and domain
status; unavailable predictions remain unavailable and zero denominators have
undefined relative differences. No new latency threshold was added.

Reviewer confirmed the P2 closed on current bytes and found no remaining omission
in that correction. The initial review found no invalid-training admission,
held-out contamination, domain relaxation or paired-count ordering issue. Parent
verification:7/7 focused checks, actual first native864-cell inventory/facts PASS.
Full native numerical evaluation remains pending; review does not admit timing.

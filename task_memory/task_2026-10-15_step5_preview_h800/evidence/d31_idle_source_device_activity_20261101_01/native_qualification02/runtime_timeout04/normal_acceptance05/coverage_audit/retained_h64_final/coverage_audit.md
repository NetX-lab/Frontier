Terminal position coverage audit: h200_64 — FAIL

No coverage claim. Retained prefix and/or audit failures require review.

Reconstructed groups: 0; operator/layer demands: 0; unmatched: 0.
Retained prefix: {"inputs_by_role":{"DECODE":0,"PREFILL":1},"observed_forward_groups":1,"retained_operator_rows":44,"retained_rejections":1,"retained_source_groups":1,"successful_operator_calls":156,"successful_position_calls":8,"unique_successful_queries":43}
Historical dispositions (all cases, never counted as mandatory execution): {"not-reached":28,"reached-reject":1}.
Failed strict checks: external_exit_zero, terminal_case, status_complete, runtime_complete, request_identity_verified, no_first_rejection, start_receipt, start_observer_identity; input errors: 2; query identity failures: 0.
First rejection: {"error":"MoE source-local curve requires an exact physical/live measured key","layer_id":3,"method":"CUDA_EVENT","operator":"moe_gating_linear","rejection_kind":"operator","role":"PREFILL"}.
Cache reconciliation: {"observer_calls":318,"pass_reconciliation":false,"status":"UNAVAILABLE"}; cache byte changes: UNAVAILABLE.

Cache reconciliation and individual unmatched demands/dispositions, including native metadata and model hashes, are in coverage_audit.json.

- Coverage is limited to this case's frozen workload/configuration and exercised schedule; it does not cover other schedules or cases.
- Not-reached historical keys are not executed successes; existing measured support is neither revoked nor re-proved here.
- H64 active heldout topk remains an evaluation-quality rejection, not an additional runtime coverage gate.
- Unmeasured active physical/live 1/1 keys remain unsupported and block only when actually required; idle 1/0 prices cannot substitute.
- cost.exact_lookup=false alone is not a coverage failure; successful active count-domain predictions are allowed by the frozen runtime guards.
- Request metrics are diagnostic. This audit does not close clean G/E, routing agreement, price publication, or ticket10.
- Successful deduplicated queries prove shared support, not a per-group call ledger. Constructor cache deserialization is read-only; no fit or new prediction is performed.

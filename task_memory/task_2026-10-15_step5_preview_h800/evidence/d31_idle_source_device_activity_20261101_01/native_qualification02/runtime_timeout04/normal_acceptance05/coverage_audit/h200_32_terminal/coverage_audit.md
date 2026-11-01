Terminal position coverage audit: h200_32 — FAIL

No coverage claim. Retained prefix and/or audit failures require review.

Reconstructed groups: 0; operator/layer demands: 0; unmatched: 0.
Retained prefix: {"inputs_by_role":{"DECODE":0,"PREFILL":0},"observed_forward_groups":0,"retained_operator_rows":0,"retained_rejections":0,"retained_source_groups":0,"successful_operator_calls":0,"successful_position_calls":0,"unique_successful_queries":0}
Historical dispositions (all cases, never counted as mandatory execution): {"not-reached":29}.
Failed strict checks: external_exit_zero, status_complete, constructor_complete, runtime_complete, request_identity_verified, position_prices_executed, successful_position_calls; input errors: 2; query identity failures: 0.
First rejection: none retained.
Cache reconciliation: {"normal_calls":386,"observer_calls":386,"pass_reconciliation":true}; cache byte changes: {"added":20,"changed":24,"removed":0}.

Cache reconciliation and individual unmatched demands/dispositions, including native metadata and model hashes, are in coverage_audit.json.

- Coverage is limited to this case's frozen workload/configuration and exercised schedule; it does not cover other schedules or cases.
- Not-reached historical keys are not executed successes; existing measured support is neither revoked nor re-proved here.
- H64 active heldout topk remains an evaluation-quality rejection, not an additional runtime coverage gate.
- Unmeasured active physical/live 1/1 keys remain unsupported and block only when actually required; idle 1/0 prices cannot substitute.
- cost.exact_lookup=false alone is not a coverage failure; successful active count-domain predictions are allowed by the frozen runtime guards.
- Request metrics are diagnostic. This audit does not close clean G/E, routing agreement, price publication, or ticket10.
- Successful deduplicated queries prove shared support, not a per-group call ledger. Constructor cache deserialization is read-only; no fit or new prediction is performed.

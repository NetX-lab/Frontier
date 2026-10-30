# Item 2b source inventory and measured-support review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Close Spec review and locally complete Standards after the external reviewer exhausted HTTP 429 retries; retain actual inventory acceptance as pending. |

The reviewed code change is limited to `tests/integration/step5_pd/moe_source_inventory.py` and `moe_curve_coverage.py`, as an uncommitted diff against `57550fb4`. Review command: `git diff 57550fb4 -- <the two paths>`. The commit interval is empty; this is a WIP review. Requirements are D31.5/.7/.9/.10 and the current Item 2b continuation in `plan.md`. The selected-native-binding rule comes from `design_2026-10-29_item2b.md`, particularly its source-operator selection section.

## Standards

Meitner's delegated Standards review failed after exhausting HTTP 429 retries. It returned no review verdict and was closed; no further retry was started. The lead Codex agent completed this axis locally by inspecting both files, their imported materialization/selector/registry/support owners, the repository's module-size and naming rules, and the code-review smell baseline.

No documented-standard breach or actionable smell was found (0 findings). The recorder observes the existing first routed layer and then calls the original materialization method; it restores the method in `finally`. Coverage uses the existing native binding and exact-source/ordered-count support rather than reproducing pricing. The scripts contain 133 and 248 lines and remain task-scoped. No core module, config schema, registry mechanism or prediction formula changes. The optional `routing_token_count` lookup follows the inspected scheduler signature.

## Spec

Reviewer: Bernoulli, agent `01a18bbd-5d01-7192-a079-f42c4267491e`; source-read review completed on October 30. Final report: 0 findings. The earlier missing support enumeration is implemented: selection first fixes role, family, group, precision, topology and gathered width, then source operators use that native binding. The recorder retains balanced pricing, and both scripts state that this observed schedule cannot establish future position-schedule coverage or publish prices. Measurement families come from the real runtime selector.

Bernoulli explicitly leaves complete 128-request inventories and the actual inventory CLI acceptance open. The lead additionally verified the full CLI on a clearly marked constructed fixture assembled from the four existing measured held-out inputs; this is integration evidence, not canonical inventory acceptance.

Standards: 0 findings, locally completed. Spec: 0 findings, Bernoulli completed. Full source02 collection and actual missing-tuple enumeration remain pending.

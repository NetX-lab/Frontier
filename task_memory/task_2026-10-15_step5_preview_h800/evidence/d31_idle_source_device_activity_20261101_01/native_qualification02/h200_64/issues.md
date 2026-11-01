# Audit issue and resolution

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Preserve the initial copied-cache byte assertion failure and state-level diagnosis. |

The sole main analysis/export/consumer/candidate workflow completed with zero exits. The first independent audit then failed in `audit_outputs02.py` at the assertion that every candidate seed copy remains byte-identical to the original analysis cache (`audit02.log`, exit 1).

Observed: all 14 original analysis-cache SHAs remain unchanged. Seven copied count files remain byte-identical. Seven copied duration files have changed SHA; their only individually different attribute serialization is `_frontier_kernel_count_model`. Every attribute inside that paired count object independently serializes identically, and all other duration attributes serialize identically.

Cause: the audit assumed a byte-preserving warm consumer. Existing `prediction_family_trainers.py:1698-1708` instead replaces the embedded count reference, reattaches the support object and stores the duration pair on a warm cache load. Serialized object sharing can change without a changed estimator, exact lookup or measurement identity. The saved candidate receipt confirms 7/7 complete duration/count cache keys reused; no fit was repeated.

Resolution: retain the original failure; report SHA differences rather than suppress them; verify original source SHAs, all independently serialized duration/count attributes, exact target/features/lookup/native/layer/role identities and paired predictions in the read-only output audit. Only the audit is rerun with a distinct log; the completed analysis/export/consumer/candidate is not replayed. Numerical acceptance remains with primary/analyzer.

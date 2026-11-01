# Final evidence check: resolved scope-label assumption

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Preserve first targeted-check failure and the receipt-only red/green cause diagnosis. |

The first bounded `final_acceptance01.py` read-only check exited 1 at line 121:

```text
assert scope == 'expert_group' and rank is not None
AssertionError
```

This was an agent-written check's incorrect label, not a data/model/workload failure. All four actual receipts use exactly `source_local` and `dp_gathered`. `scope_probe01.json` records their counts, and all `dp_gathered` cells have a non-null EP rank. A cheap receipt-only probe returned the same RED condition without running any analysis, export, consumer or fit.

Prediction tested: if the check's guessed `expert_group` label is the cause, changing only that assertion to the observed `dp_gathered` label preserves the rank check and clears this failure. The original check source is preserved as `final_acceptance01_failed_source.py`; its minimal correction is recorded in `final_acceptance_scope_fix01.diff`. Successful new output uses `final_acceptance02.json`, not an overwritten result. No fallback, exception suppression, assertion removal or workload rerun is introduced.

# Affected width64 support script: independent read-only review

Reviewed `check_affected_support01.py` and the production `moe_curve_coverage.py` selector, registry loader and query enumeration. No execution, fit, support query or script edit was performed by this reviewer.

Observed original registry: 63 fitted partitions; exactly seven are DECODE/KERNEL_ONLY/width64. The other 56 comprise 42 DECODE partitions and 14 PREFILL partitions. Old width64 query denominator is 172536, supported 166656; total original evidence is 286888/292824. Removing the old width64 contribution and adding the new slice is arithmetically correct. Even a fully supported new width64 slice leaves the original 56 non-width64 missing queries; it cannot imply combined completeness.

The query stream retains input ID, role, method, layer, width, source lane, EP rank, physical/live counts, ordered counts, all-dummy flag, graph modes and forward multiplicity. Sequential geometry equality and final iterator exhaustion guard the unchanged denominator and ordering. Query counts intentionally use the same unweighted observations as the original summary; `forwards` is separately retained. Retained caches are symlinked to their original paths; new caches retain their recorded IDs. No fit API is called. `PASS` describes only the affected slice and the purpose explicitly disclaims actual position-priced coverage.

## Conditional finding

If a new grouped-GEMM partition is unfitted, production `input_queries()` emits one row with `operator=None` per source/rank scope. This changes the source operator count and cannot equal the original geometry. The script will then raise at its geometry assertion and leave partial output without a coverage summary. Missing fitted source operators do retain named operator queries and are counted correctly. Before the sole support execution, the lead should either confirm both grouped-GEMM partitions fitted, or record an explicit unavailable/unverified support outcome for that failure. Do not relabel partial output complete or repeat fitting to make the assertion pass.

The script excludes `native_binding` from geometry comparison. This is acceptable only together with the independent numerical/source review: per-generation native binding, role/layer/width and complete paired source ownership must be verified before drawing combined evidence conclusions. The review will perform that check from the completed new artifacts. Cache selection and original numerical evidence alone do not establish new source identity.

Main accepted the conditional finding: verify both new grouped-GEMM partitions fitted before the sole support execution; otherwise record an unverified result without partial geometry replay or refitting. No remaining source-review blocker applies once that stated precondition and the numerical/source review pass.

## Limits

This is source review of a task-local script, not runtime support validation. Main owns its one support execution and the resulting evidence. New generation quality, fitter outcomes and the actual support transition counts remain pending.

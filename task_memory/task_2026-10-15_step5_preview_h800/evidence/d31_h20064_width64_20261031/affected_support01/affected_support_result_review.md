D31 H20064 width64 affected-support result: independent review

Completed: 2026-10-31T11:12:04.638105+00:00. Reviewer: independent Codex task. Compact arithmetic, selected-source identity receipts and the existing geometry execution receipt are consistent; all49 checks pass. The actual support verdict remains **INSUFFICIENT_EVIDENCE**. The increase in supported queries does not remove the complete-group regression.

| Affected width64 result | Original | Replacement |
| --- | ---: | ---: |
| Queries | 172536 | 172536 |
| Supported queries | 166656 | 170797 |
| Unsupported queries | 5880 | **1739** |
| Complete input/mode groups, of2054 | **1248** | **1012** |

The four query transitions sum exactly to172536: unsupported->unsupported1146; unsupported->supported4734; supported->unsupported593; supported->supported166063. Thus supported queries increase by4734-593=4141. Complete groups decrease by236 net. The summary does not retain group transition identities, so236 is not a verified count of individually lost old-complete groups; separate group gains/losses remain unmeasured by this review. Query counts are unweighted observations, not forward multiplicities; the original geometry receipt preserves `forwards` separately.

| Layer/scope | Queries | Old supported | New supported | New gaps |
| --- | ---: | ---: | ---: | ---: |
| 3-87 / dp_gathered | 65728 | 65693 | 65728 | 0 |
| 3-87 / source_local | 24648 | 21162 | 23502 | 1146 |
| 88-90 / dp_gathered | 65728 | 65693 | 65728 | 0 |
| 88-90 / source_local | 16432 | 14108 | 15839 | 593 |

All four old/new scope denominators match. The untouched original contribution is120232 supported of120288 queries, with56 retained failures and1420 complete groups. Combining that existing evidence, without rerunning it, gives120232+170797=**291029/292824**,1795 failures and1420+1012=**2432 complete groups**. The original totals were286888 supported and2668 complete groups. Its coverage SHA256 matches the recorded unchanged-evidence hash `f1321afd87b14bef50840275151d2ac57a991bcc61497540fad5cc379498ca86`.

The two remaining unique source keys are DECODE/KERNEL_ONLY, gathered width64, source-local `moe_gating_linear`, physical16, `standalone_legacy`:

| Precision/layers | Live rows | Qualified training observations | Measured CV | Limit | Affected gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 / 3-87 | 15 | 0/1 | 5.889536778486985% | <=5% | 1146 |
| BF16 / 88-90 | 11 | 0/1 | 7.385513342906151% | <=5% | 593 |

These values come from the accepted numerical review's completed source-key quality evidence; raw timing data were not rescanned. The unchanged measurement rule requires20 samples and CV<=5%. Both rejected keys remain excluded. The667-byte missing-query file holds two deduplicated representatives across source lanes; its two records must not be confused with1739 failing query occurrences. All other previously recorded CV exclusions and heldout failures remain intact.

The selected registry contains63 unique full partition identities:56 unchanged models (42 DECODE,14 PREFILL) plus exactly seven new DECODE/KERNEL_ONLY/width64 models. All seven old width64 IDs are absent. Retained SHA256, complete selected native metadata, layer identity and resolved source paths match the original receipt. Seven new SHA256 and full role/layer/width/generation/native metadata match the accepted numerical cache audits. Both grouped-GEMM models are fitted, with1088 admitted metadata rows each; their prior execution precondition is satisfied. New-cache training IDs match their audited training sets and contain zero heldout IDs. This review compared recorded hashes and path targets, without loading or rehashing model binaries.

One reviewer comparison initially failed because nested `native_binding` was a JSON string in the audit and a parsed mapping in the support receipt. The production registry explicitly performs this parse at `prediction_model_registry.py:683-690`. Decoding that single field makes every metadata key/value equal for all seven models; no fields were dropped or source values overridden. The initial failed result and exact correction are retained in `affected_support_result_review.json` under `review_check_history`.

The existing run started2026-10-31T10:38:54.754405+00:00 and wrote its COMPLETE summary at11:00:24.555819+00:00; its supervisor recorded exit0/SUPPORT_COMPLETE at11:00:24.837681+00:00. The script, preflight, independent script review and execution state share SHA256 `d707be8085371eb5c472f01150bf69b26eb1194c19ce2cceaa01be2caf953900`. The terminal log equals the saved scalar summary, and20 progress receipts reach2000 groups/168000 queries before final2054/172536 completion. The reviewed script writes its summary only after per-query old/new geometry equality, original iterator exhaustion and original denominator/support assertions. This is verification of the existing execution receipt, not independent geometry replay. Geometry excludes only `supported`, `reason`, `model_hash`, `native_binding`; native-binding equality is separately covered above.

Primary evidence: `../affected_support01/coverage_summary.json`, `model_sources.json`, `missing_queries.jsonl.gz`; `../affected_support_state01.json`, `../affected_support_preflight01.json`, `../affected_support01.log`; and this directory's `affected_support_script_review.json`, `numerical_metrics.json`, `raw_metrics.json`. `affected_support_result_review.json` records exact paths, hashes,49 check outcomes and the limited follow-up. Review commands used Python3.10.6 at `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, `ulimit -Sv 31457280` and timeout60s, with standard-library reads only.

The separately authorized whole-frame assembly already completed export, production consumer and partition identity verification once each:11431 frames,12819 applicable observations,49 partitions; see `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h20064_decode_preparation01/report.md`. This support result uses the selected original/new analysis caches, not newly fitted whole-frame models. Changed observation subsets cannot inherit these models' accuracy or support automatically. No support/fit/measurement/export/consumer rerun, query-stream replay, raw scan, platform action, deletion or main task edit was performed during this compact review. No actual position-priced schedule coverage, routing, G/E or E2E admission follows.

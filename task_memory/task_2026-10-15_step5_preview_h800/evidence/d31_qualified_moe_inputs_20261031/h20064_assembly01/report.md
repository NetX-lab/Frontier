H20064 DECODE combined qualified CSV: execution report

Completed: 2026-10-31T11:05:07.959830+00:00. Result: export field verification PASS, existing production consumer PASS, per-partition complete measurement-identity comparison PASS. Each of the three authorized commands ran once. The earlier preparation scan was not repeated.

Target: `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h200_64/decode/moe_kernel_only.csv.gz`

Compressed size: **1152427928 bytes**. SHA256: `e584e06e00976cb40204e2fe979f29354199a97976192d984ea846bbdab86f14`.

| Executed step log | Exit code | Elapsed seconds |
| --- | ---: | ---: |
| export.log | 0 | 379.401 |
| consumer.log | 0 | 203.107 |
| partition_identity.log | 0 | 0.096 |

Exact command arrays, timestamps, Python 3.10.6 and the verified clean core module paths are in execution.json. Commands used `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, `PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031`, `PYTHONDONTWRITEBYTECODE=1`, and `ulimit -Sv 31457280`. Export/consumer each used timeout1800s; the identity check used timeout60s. The core worktree was clean at preflight.

Actual output is **9061 original non-width64 frames + 2370 new width64 frames = 11431**, with **12819 applicable operator observations in 49 partitions**. All2160 old width64 frames were removed from selection; all seven old width64 partitions were replaced with the new generation. The 98 CSV fields are unchanged. Both complete raw file hashes agree with their original collection receipts. The written retained-field sequence SHA256 is `9b238d929d6a936139775960c63af095af2dd65021fcbc2b497b35b9db48fbf4`.

The unchanged consumer's pandas reader, operator binding, complete physical-scope validation, feature selection and quality checks pass for all exported rows. The maximum observed retained CV is **4.990895245047855%**, within the unchanged5% limit and20-sample rule. Its49 complete measurement-identity hashes and selected observation counts match the manifest. This is consumer/identity evidence, not a fitted-model or timing-accuracy result.

The frozen manifest retains each partition's own original/new generation, full measurement identity, baseline selected-layer identity and frozen heldout references. Its1176 mapped heldout outcomes include31 quality rejections; none entered training. quality_failures.json preserves all528 training and45 heldout rejected observations across both raw generations, including replaced old-width64 outcomes. The574 additional qualified observations excluded by whole-frame conjunction remain explicit; prior model accuracy cannot transfer automatically.

One initial import-path preflight failed because `frontier` is a namespace package with `__file__=None`. The failure and correction are preserved in preflight_failure01.log. Actual imported core-module files were then verified against the clean worktree before export; this did not rerun export or preparation. The existing Step5 experimental-profile warning remains in consumer.log and was not suppressed.

Evidence: completion.json, execution.json, manifest.json, quality_failures.json, partition_identity.json, and the target's `.csv.receipt.json` and `.csv.consumer.json` files. preparation.json and the manifest's PREPARED_NOT_EXPORTED label retain the accepted preparation snapshot; completion.json and execution.json carry current execution status. All original raw files and49 baseline caches remain present. No raw deletion, platform action, native run, fit, support replay, routing change or E2E admission occurred. Parent owns archival and main task documentation.

# D31 Item 2b source inventory and measured-support capability

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Record retained cached-model checks, full CLI validation on constructed inputs, closed review and original source02 automatic collection. |

## Result and verification limit

The new tests-only recorder and coverage command have passed their capability checks. Both original source02 simulations are still running and were not restarted. Their complete 128-request inventories and actual missing-query lists remain pending. This step introduces no operator price, routing switch, GPU submission or G/E result. The preceding 77/77 default fidelity and 519/519 cache equality are retained for unchanged core source; the matrix was not repeated.

Code: `tests/integration/step5_pd/moe_source_inventory.py` (133 lines) and `moe_curve_coverage.py` (248 lines). The recorder preserves balanced prices while collecting position-cyclic source demands. Coverage selects a unique gathered native expert binding and checks its paired source operators with the runtime's support objects. It does not calculate costs.

## Environment and exact commands

- Clean imported simulator: `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`, commit `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`.
- Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6.
- Current diagnostic scripts are executed by absolute path from the clean checkout. `PYTHONPATH` is that clean checkout; `TMPDIR=/data/ycfeng/tmp`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `WANDB_DISABLED=true`, `VIDUR_DISABLE_WANDB=1`.
- Heavy commands use `ulimit -v 31457280` and the recorded timeout.

Original inventory commands, already running from the preceding continuation:

```bash
bash /data/ycfeng/tmp/d31_inventory_20261030/run_inventory.sh h200_32 source02 /data/ycfeng/tmp/d31_inventory_20261030/h200_32_source01/cache
bash /data/ycfeng/tmp/d31_inventory_20261030/run_inventory.sh h200_64 source02 /data/ycfeng/tmp/d31_inventory_20261030/h200_64_source01/cache
```

The exact runner is retained as `evidence/d31_item2b_source_support_20261030/run_inventory.sh`. It applies the declared environment, clean checkout, memory cap and 36000-second timeout. Original tool sessions are 27426/26050, Python PIDs 2247848/2247895. The source01 KeyErrors remain in the original logs; the optional lookup fix is the only recorder correction.

Cached-model validation01 and rejection validation02 were completed before this continuation. Their scripts are `/data/ycfeng/tmp/d31_inventory_20261030/coverage_validation01/validate.py` and `coverage_validation02/validate.py`, executed under the runtime Python/environment above. Their actual scripts, PASS logs and results were read and retained without rerunning. The exact previous shell wrappers are not reconstructed here.

The current continuation executed the full CLI once against a clearly marked constructed inventory:

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_coverage.py   --inventory-dir /data/ycfeng/tmp/d31_inventory_20261030/coverage_validation03/constructed_inventory   --analysis-dir /data/ycfeng/tmp/d31_item2b_analysis_20261029/resume02   --cache-root /data/ycfeng/tmp/d31_item2b_analysis_20261029/native01   --output-dir /data/ycfeng/tmp/d31_inventory_20261030/coverage_validation03/output
```

The fixture uses the four existing stage04 held-out input records under both roles, with FULL graph modes. Its summary explicitly labels it `CONSTRUCTED_NATIVE_INPUT_CLI_VALIDATION_ONLY`, with `formal_request_acceptance=false`. DECODE is measured; the same inputs under PREFILL intentionally test role rejection. These are not new measurements or canonical forwards. Fixture source and expectations: `coverage_validation03/fixture_receipt.json`.

## Observed checks

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Existing fitted model loading | Nine native models; no training | Nine models loaded | PASS |
| KERNEL_ONLY held-out support | 336/336 supported | 336/336 supported | PASS |
| CUDA_EVENT support visibility in validation01 | Preserve missing native partitions | 128 supported / 176 unsupported among 304 emitted queries | PASS |
| Source-valid context6162 | Reject missing ordered direction | 4/84 queries rejected, including EP rank1 | PASS |
| Unmeasured live pair5 | Reject exact source key | 20/84 source-local queries rejected | PASS |
| Changed gathered width | No matching native binding | 0/72 supported | PASS |
| Wrong DP2 topology | No DP4 binding reuse | 0/36 supported | PASS |
| Wrong PREFILL role | No DECODE binding reuse | 0/72 supported | PASS |
| Mixed forward graph modes | Reject | ValueError retained | PASS |
| Full constructed CLI | DECODE336 supported; PREFILL288 missing | 624 queries, 336 supported, 288 missing; 16 deduplicated missing queries | PASS |
| CLI completion semantics | Report insufficient evidence without publication | Exit0, status INSUFFICIENT_EVIDENCE, all position/dispatch/publication claims false | PASS |
| Original source02 full inventory | Both 128-request outputs, complete P/D inputs and widths | Still running; prefix snapshot only | PENDING |
| Actual inventory coverage CLI | Complete topology/role/family/width/key/count gap list | Automatic collector waits for original runs | PENDING |

CUDA_EVENT query counts above are the coverage command's emitted support queries, not the numerical evaluator's 144/336 duration predictions. A missing gathered binding emits a partition-level placeholder instead of individual source-operator queries; the two denominators must not be equated.

Runtime families are PREFILL NONE to CUDA_EVENT, FULL/PIECEWISE to KERNEL_ONLY, and this configured DECODE to KERNEL_ONLY. The flushed real prefixes contain PREFILL NONE/FULL and DECODE FULL/PIECEWISE. Step-5 uses `standalone_legacy`; `prefill_hot` is not enabled.

## Original-run automatic continuation

Collector command, started once in tool session50581:

```bash
timeout 36000s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_inventory_20261030/collect_coverage01.py
```

The collector waits independently for original PIDs2247848/2247895 to finish. It then requires 128 formal requests, 917504 total tokens and 131072 output tokens, the unchanged clean source, and the same reviewed coverage script. It runs exactly one CLI per case against `h200_{32,64}_source02`, with the same analysis/cache arguments above and fresh outputs `h200_{32,64}_coverage01`. Logs and receipts are adjacent. It does not retry an inventory, train models or operate GPUs.

The collector is still waiting. Log: `/data/ycfeng/tmp/d31_inventory_20261030/coverage_collection01.log`; final receipt: `coverage_collection01.json` when complete. Do not start another collector. Full inventories then determine necessary operator supplements; actual position-schedule support and clean G/E remain subsequent obligations.

## Evidence and review

Selected immutable evidence: `evidence/d31_item2b_source_support_20261030/`, including retained validation scripts/results, lossless compressed logs/query rows, and `resume_snapshot01.json`. Larger inputs/caches stay in their existing locations. Review: `review_2026-10-30_item2b_source_support.md`. Bernoulli's Spec axis and the lead's locally completed Standards axis each report zero findings; the former Standards service exhausted HTTP429 retries and returned no verdict.

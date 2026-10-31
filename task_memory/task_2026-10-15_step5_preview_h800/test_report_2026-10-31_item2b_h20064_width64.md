# D31 Item 2b: H20064 width64 measured replacement

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete independent affected-support result review and retain the complete-group regression. |
| 2026-10-31 | Complete independent native-quality and numerical review; preserve source gaps and ongoing affected support. |
| 2026-10-31 | Submit once and verify Running worker identity; preserve the sole collector and pending numerical admission. |
| 2026-10-31 | Complete reviewed input selection, fresh stage and both actual dry runs; prepare one native measurement. |

## Scope and acceptance

The original complete support identifies20 unmeasured source keys (5810 queries) and one grouped vector (70 queries) at DECODE KERNEL_ONLY width64. The independent design review accepts a complete replacement of the seven width64 operator partitions because existing receipt and paired-source ownership reject same-width generation mixing. Other42 DECODE partitions, both PREFILL inputs and original held-out evidence remain unchanged. The two width96 CV failures, P4 gaps and L2 limits stay outside this measurement.

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Exact required demand | Original width64 workload only | 2054 source inputs;172536 queries,5880 missing;11 source keys and174 ordered vectors | PASS |
| Training selection | Cover all current width64 demands without old-generation support credit | Existing greedy/domain selector selects34 inputs,160 exact vectors; remaining14 vectors in planned convex domain | PASS for planned domain |
| Original held-out isolation | No old evaluation row enters training | No input or per-lane position-multiset overlap; missing vector is observed training owner01217 | PASS |
| New evaluation | Independent input plus source-order check | Input02319 absent from training;2 variants,2 unseen ordered vectors,1 unseen histogram | PASS for input scope |
| Ordinary Codex design review | No unresolved issue before build | Goodall accepts seven-partition replacement and34/2 inputs; no narrower legal same-scope merge | PASS |
| Fresh immutable stage | Correct image,source,resources,inputs | 7731 frozen files; clean359e142a;one non-preemptible H200/step_main | PASS |
| Existing verify and actual dry runs | All staged identities and exact planned physical cells | Train2448,heldout144;both record_function dry runs pass | PASS |
| Native numerical quality | Actual20 samples,CV<=5%,count/held-out checks | Train2777/2856,heldout163/168 qualified;160 qualified/supported predictions,max9.090909%,count mismatches0 | PASS with retained exclusions |
| Affected width64 support | Only admitted new generation; retain residual failures | Seven partitions fitted; original2054-group check running | IN PROGRESS |

The selector initially stopped on an invalid network label and subsequently on a two-value unpack of the existing three-value heldout helper. Corrected task-local calls use the canonical DEVICES entry and full return tuple. selection03 completes. No original fit, support prediction, measurement or gate rule was repeated or changed. The34-input selection is the existing heuristic result, not a globally optimal cardinality claim. New held-outs are one independent input plus an order control; finite statistical and feature novelty remain post-measurement checks.

## Commands and environment

Clean source worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031`, commit359e142a. Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`,3.10.6. Commands use `ulimit -Sv 31457280`, task tmp, single-thread BLAS/OMP and no bytecode. `STEP5_POSITION_CYCLIC_IMAGE` is pinned to imagef037d958; installed-source listing comes from the existing position_routing/image_publication directory and is unchanged.

```bash
# Full build arguments, pinned image and paths are recorded in this script.
bash /data/ycfeng/tmp/d31_h20064_width64_20261031_01/build_stage01.sh

PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031 \
  timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  tests/integration/step5_pd/moe_curve_stage.py verify \
  --stage /data/ycfeng/tmp/d31_h20064_width64_20261031_01/native01/stage \
  --output-dir /data/ycfeng/tmp/d31_h20064_width64_20261031_01/verify01
```

Both build and verify exit0. Verification executes both real planning CLIs with `--dry_run`, checks2448/144 planned physical rows, tensor/EP ownership and exact frozen inputs, without CUDA. The offline dependency site targets the Python3.12 worker; local verification uses the existing CPU environment. No redundant unit or77-case matrix is needed for this input/stage-only step.

Selected source/input/review/stage/command evidence is retained in `evidence/d31_h20064_width64_20261031/`, bound by `stage_evidence_receipt.json`. Stage and original measurements remain under task tmp/cloud paths. The native run ID is `item2b_h20064_decode_width64_20261031_01`; output is `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20064_decode_width64_20261031_01`.

## Single native submission and live verification (historical)

Preflight at09:57:50UTC: PASS, no duplicate or pre-existing package and0 task-owned active H200. The personal account has other-session jobs; none is controlled. Existing verified stage is submitted once at10:00:29UTC as `exp-1031-180029-144035`. Running snapshot10:02:01UTC passes creator i-fengyicheng,1H200,step_main,non-preemptible,imagef037d958 and local NFS source checks. Worker reports NVIDIA H200,torch2.13.0+cu130 and offline dependencies ready3.0.5. This is runtime identity evidence; numerical timing is pending.

```bash
ulimit -Sv 31457280
python3 -u /data/ycfeng/tmp/d31_h20064_width64_20261031_01/launch_packages01.py

# Separate persistent collector and bounded read-only inspection; personal credentials are never printed.
source /data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh
export PYTHONPATH=/data/ycfeng/steptron PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp
/data/ycfeng/tmp/stepmind-env/bin/python -u /data/ycfeng/tmp/d31_h20064_width64_20261031_01/collect_completed01.py
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python /data/ycfeng/tmp/d31_h20064_width64_20261031_01/inspect_snapshot01.py
```

The original supervisor2734232/session76077 and launcher2734255 have ended naturally; collector2741538/session81317 completed at10:38:34UTC. Do not replay these commands. Selected exact scripts and JSON receipts are retained in `evidence/d31_h20064_width64_20261031/submission01/`. Collector has no GPU control path; auxiliary collection errors retain unverified evidence without stopping native work. The native job is Succeeded, with launcher exit0.

## Next and limits

Width64 numerical and affected-support reviews are complete. Finish the already-running qualified models, then resolve compatible-input limits and actual position-priced support. No price publication, routing switch, new G/E reading or full coverage claim is made. Existing77/77 and519/519 remain; D31.5 and D31.10 are unchanged. Closed source96/PREFILL/L2 diagnostics are not repeated.

## Completed numerical review

At10:44:23UTC independent Codex/Ohm review is COMPLETE with zero consistency findings. `numerical01/receipt.json` pins retained report, scripts, logs, compact raw/quality/domain checks, original collection and prediction rows. Python3.10.6 uses numpy2.2.6/sklearn1.7.2. The original review entry executed `timeout 180s <runtime-python> -B numerical_review01/review_raw.py` and then `review_numerical.py`; both exit0. Their one-pass checks were not repeated.

| Population | Actual outcome | Verdict |
| --- | --- | --- |
| Physical CSV train/heldout |2448/144 rows; both collector SHA256 values match | PASS |
| Train operator observations |2777/2856 admitted;79 CV rejects | All rejects retained |
| Heldout observations |163/168 quality-qualified;164 predictions;160 qualified with predictions | Partial support |
| Qualified prediction error |mean0.843199%,p90 1.683607%,max9.090909% | Finite numerical evidence |
| Worst relative error |actual0.002112ms,predicted0.002304ms,absolute0.000192ms |9.090909% |
| Qualified kernel-count sums |actual1296,predicted1296;zero per-row mismatches | PASS |
| New histogram predictions |4 values;max actual0.120656ms vs predicted0.1209259411393421ms,absolute0.0002699411393421ms |max0.2237279036% |
| Independent heldout grouped domain |24/24 partition/vector checks | PASS |

Two missing gating-linear exact keys remain: FP8 physical16/live15 has one training observation withCV5.8895368%; BF16 physical16/live11 has one withCV7.3855133%. The FP8 absence explains all four unsupported heldout rows; three of those pass quality and one fails quality. No rejected source observation is promoted. The previously missing grouped vector is now measured, so it supplies no unseen-vector evidence. The finite heldout remains one independent input plus an order control.

The support consumer started10:38:54UTC against the original balanced-schedule inventory, replacing7 and retaining56 partitions. It completed at11:00:24UTC; the independently reviewed result follows below. Qualified whole-frame filtering changes source observation subsets and needs its own fresh numerical evidence. This review does not establish complete workload coverage, position-priced coverage, price publication or E2E admission.

## Completed affected-support review

The existing run completed2054 groups and172536 queries; its supervisor recorded exit0. Independent Codex/Ohm completed49 compact arithmetic, source identity and execution-receipt checks at11:12:04UTC with no consistency findings. No query stream, model fit or native measurement was repeated.

| Result | Original | Replacement |
| --- | ---: | ---: |
| Supported queries |166656/172536|170797/172536|
| Complete input/mode groups |1248/2054|1012/2054|
| Remaining failed queries |5880|1739|

Transitions are false→false1146, false→true4734, true→false593 and true→true166063. Query support improves4141 while complete groups decrease236 net. Group transition identities were not saved;236 must not be described as the number of individually lost old-complete groups. The two unchanged CV-rejected gate keys explain1146 and593 failures. The untouched contribution is120232/120288 supported queries and1420 complete groups, giving combined291029/292824 and2432 complete groups. Verdict: **INSUFFICIENT_EVIDENCE**.

Selected identity is63 unique models:56 unchanged and7 new width64, with all old width64 model IDs excluded. The review relies on the original execution's per-query geometry assertions and recorded model hashes; it did not independently replay geometry or reload model binaries. New whole-frame qualified models still need their own numerical and support evidence. Detailed49 checks, scope limits and exact source paths are retained in `evidence/d31_h20064_width64_20261031/affected_support01/affected_support_result_review.json` and its adjacent Markdown report.

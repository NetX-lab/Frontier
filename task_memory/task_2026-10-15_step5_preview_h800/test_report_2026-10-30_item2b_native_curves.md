# D31 Item 2b native operator curves: completed numerical evaluation

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Clarify Step-5 gating reachability: standalone_legacy applies; no prefill_hot supplement is required. |
| 2026-10-30 | Preserve raw CR/whitespace-containing logs as lossless gzip and verify byte-identical decompression. |
| 2026-10-30 | Collect completed stage04, recover KERNEL_ONLY fitting after disk cleanup and record held-out errors plus finite-domain limits. |

## Result and disposition

Native collection and numerical evaluation are complete. The original job
`exp-1030-042456-955638` succeeded at **2026-10-29T20:50:12Z**; container and
launcher exited 0, and Pi56087 exited 0. It used one non-preemptible H200 on
step_main as i-fengyicheng. Four CSVs contain 864/864 training and 288/288
held-out physical cells across CUDA_EVENT/KERNEL_ONLY: **2,304 cells** total.
All 10 collected files match cloud hashes, and all 7,733 frozen stage hashes
remain unchanged. This task has no remaining GPU job.

KERNEL_ONLY fits all seven native/physical partitions and accepts all **336/336
held-out queries** into the measured support. Kernel-count prediction errors are
zero for every available prediction in both families. CUDA_EVENT fits only two
partitions because most observations fail the existing CV rule; it yields
144/336 predictions and retains 192 unavailable rows. No missing value is filled.
There are 2,688 per-operator observations, including 2,016 training and 672
held-out observations. Physical-cell rows and operator observations are different
counts because one source-local row contains several operators.

These results do **not** publish prices, switch routing or establish canonical
G/E coverage. The BF16 active held-out maximum error is 12.6176%; the final 10%
E2E criterion is not a newly imposed per-operator acceptance rule. The relevant
remaining work is broader measured support and subsequent E2E validation.

## Admission and held-out measurements

Expected: each applicable observation has 20 samples, finite duration statistics,
positive integral kernel count and CV <=5% to enter training. Every paired-method
kernel count must match. Actual: all applicable observations have 20 samples,
paired-method conflicts are **0**. Training admission:

| Operator | Layers | CUDA_EVENT | KERNEL_ONLY |
| --- | --- | ---: | ---: |
| `moe_gating_linear` | 3-87 | 0/48 | 40/48 |
| `moe_gating_linear` | 88-90 | 0/48 | 41/48 |
| `moe_gating_routing_topk` | 3-87 | 0/48 | 48/48 |
| `moe_gating_routing_topk` | 88-90 | 0/48 | 48/48 |
| `moe_grouped_gemm` | 3-87 | 0/384 | 384/384 |
| `moe_grouped_gemm` | 88-90 | 354/384 | 384/384 |
| `moe_input_quantize` | 3-87 | 6/48 | 39/48 |

KERNEL_ONLY training admits 984/1,008 observations and held-out observation quality
admits 332/336. The four unstable held-out source-local observations remain visible
with their CV flags; they never enter fitting. Both grouped-GEMM precisions admit
384/384 training observations: 13 active, 339 empty-local and 32 all-dummy. Held-out
queries contain eight active and 120 empty-local rows per precision; all satisfy
CV <=5%. Only the 16 active grouped-GEMM queries use an estimated RF duration;
source-local and empty queries use their measured exact feature keys.

| KERNEL_ONLY operator | Layers | Launch | Rows / quality admitted | Actual range (ms) | Max absolute error (ms) | Max relative error |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `moe_gating_linear` | 3-87 | source_local | 16 / 14 | 0.005793–0.005904 | 0.000064 | 1.105% |
| `moe_gating_linear` | 88-90 | source_local | 16 / 15 | 0.005808–0.005920 | 0.000068 | 1.149% |
| `moe_gating_routing_topk` | 3-87 | source_local | 16 / 16 | 0.013938–0.014514 | 0.000334 | 2.397% |
| `moe_gating_routing_topk` | 88-90 | source_local | 16 / 16 | 0.014641–0.014848 | 0.000100 | 0.682% |
| `moe_grouped_gemm` | 3-87 | active | 8 / 8 | 0.090927–0.121118 | 0.010229 | 8.446% |
| `moe_grouped_gemm` | 3-87 | empty_local | 120 / 120 | 0.069840–0.071265 | 0.000865 | 1.214% |
| `moe_grouped_gemm` | 88-90 | active | 8 / 8 | 0.080640–0.169936 | 0.018095 | 12.618% |
| `moe_grouped_gemm` | 88-90 | empty_local | 120 / 120 | 0.044368–0.044704 | 0.000217 | 0.484% |
| `moe_input_quantize` | 3-87 | source_local | 16 / 15 | 0.002128–0.002144 | 0.000012 | 0.577% |

Largest active prediction errors, with both sides shown:

| Precision | Held-out identity | Actual (ms) | Predicted (ms) | Absolute error (ms) | Absolute relative error |
| --- | --- | ---: | ---: | ---: | ---: |
| FP8 | `item2b_decode_dp4_h09_lane`, rank 0 | 0.121104000 | 0.110875499 | 0.010228501 | 8.4460% |
| BF16 | `item2b_decode_dp4_h09_lane`, rank 0 | 0.143408000 | 0.125313349 | 0.018094651 | 12.6176% |

CUDA_EVENT BF16 active maximum relative error is 11.1493%; empty-local maximum
is 2.6909%. Its quantize maximum is 15.6063% on an observation whose CV exceeds
5%, so that row is not reliable precision evidence. Full actual/predicted values,
absolute/relative errors, quality flags and domain status are retained in
`evidence/d31_item2b_native_curves_20261029/heldout_predictions.csv`.
The analysis defines relative error as undefined if actual=0; no evaluated
positive-duration row here needs that exception.

## Order/lane pairs and coverage limits

The frozen pairs are h09_order/h09_lane and h16_order/h16_lane (full ID prefix
`item2b_decode_dp4_`). They preserve global live positions. All 336 pair rows
across both families are retained. In KERNEL_ONLY the maximum actual differences
are 1.5941% for FP8 grouped GEMM and 0.3581% for BF16; predicted pair differences
are zero. Source routing's maximum actual pair difference is 3.1855%. These are
observations, not proof that every token order or mask is invariant. No pair
threshold is introduced. CUDA_EVENT's larger differences remain diagnostic
beside its rejected observation-quality flags.

The finite package contains only DP4/TP8/EP32 DECODE, physical source width 16,
gathered width 64, query lengths 1, contexts 6160/6161 and `standalone_legacy`
gating context. It has 12 training inputs and four held-out inputs. It contains
no DP2 package, PREFILL long intervals, other capture widths,
or canonical schedule input census. CUDA_EVENT lacks complete admitted operator
partitions. These gaps prevent using this package as complete P/D G/E inputs. Step-5 does not enable the prefill_hot gating contract; standalone_legacy is the reachable context, so no hot-context supplement is required.

A direct support check of the actual fitted KERNEL_ONLY models constructs legal
DP4 sources with nine or 16 requests per source and contexts 6160–6203 (one full
position-routing period). It is **not a replay of the canonical schedule**.
Only 8/44 contexts admit every EP rank for either precision and either source
size. This ratio is a property of the constructed examples, not a measured
canonical coverage rate. The first rejection is context6162, nine requests per
source, EP rank1, local counts `[0,0,0,0,0,36,36,36,36,36,36]`: the measured
ordered-count domain rejects it. The supported contexts are 6160/6161,
6171/6172,6182/6183,6193/6194. Missing observed ordered-count directions must be
measured; changing a rectangular bound or scaling prices cannot supply them.
Detailed queries are retained in `coverage_probe.json.gz` and `coverage_summary.json`.

Next: capture/derive the intended canonical P/D source input inventory, enumerate
missing topology/width/context/count-domain partitions, collect only the needed
operator cells under the existing reviewed design, then evaluate support before
switching the runner and rerunning G/E. Do not repeat the completed timeline,
host diagnostics, source/fidelity checks or stage04 job. B's statistic remains
unchanged, cadence remains off, and D31.10 prohibits a whole-step prediction table.

## Commands, recovery and evidence

Runtime source: clean `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`,
commit `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`. Analysis entry is the
byte-identical external copy of committed cb7373e3 `moe_curve_analysis.py`.
Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 3.10.6;
PYTHONPATH is the clean source; OMP/OPENBLAS/MKL threads are one, fitting jobs four,
PYTHONDONTWRITEBYTECODE=1, ulimit -v31457280. Temporary and joblib paths remain
under `/data/ycfeng/tmp/d31_item2b_analysis_20261029/`.

Original exact runner: `run_native01.sh` in that directory (full CLI and inputs
are retained in evidence). It exited 1 with ENOSPC while writing the FP8 grouped
KERNEL_ONLY admitted CSV. CUDA_EVENT and three KERNEL_ONLY partitions had already
completed. The failed log remains `native01.log`.

```bash
bash /data/ycfeng/tmp/d31_item2b_analysis_20261029/run_resume02.sh > /data/ycfeng/tmp/d31_item2b_analysis_20261029/resume02.log 2>&1
```

The runner applies the same environment and a 3,600 s timeout. It invokes
`resume_kernel02.py`, verifies its input inventory/config, reuses prior
CUDA_EVENT result rows and loads all six completed KERNEL_ONLY model caches.
Only the four unfinished partitions (eight duration/count estimators) are fitted.
The unchanged RF grid is n_estimators=[250,500,750], max_depth=[8,16,32],
min_samples_split=[2,5,10]. Recovery exits 0; measured fit/evaluation section
elapsed 271.534 s. Final combined outputs are in `resume02/`.

The direct count-domain probe runs `coverage_probe02.py` with the same Python,
clean PYTHONPATH and thread environment under ulimit -v31457280 and timeout60s.
It exits 0 after testing 5632 queries without changing models or prices.
All commands and logs are retained in the evidence directory. Raw native01/resume02
logs use `.log.gz` because their original CR/trailing whitespace triggers Git whitespace
checks. `raw_log_integrity.json` verifies decompression reproduces every original byte. Existing seven
analysis-entry tests, 77/77 fidelity and 519/519 cache equality were already
verified before this data evaluation; no core code changed, so they were not
repeated. This report establishes raw collection, measured quality and finite
model evaluation only.

Raw native CSVs and traces remain at
`/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_04`.
Local collected originals remain in
`/data/ycfeng/tmp/step5_item2b_curves_20261029_04/ops/artifacts`.
The source CSVs and frozen inputs were not edited. Storage recovery and precise
restoration indexes are recorded separately in
`test_report_2026-10-30_storage_recovery.md`.

## Analysis artifact archival

After evaluation and the support probe completed, archived all 79 analysis files
(721,488,127 bytes) to
`/mnt/codesign-exp/ycfeng/step5_archives/local_space_20261030_02/d31_item2b_analysis_20261029.tar.gz`
(140,082,340 compressed bytes). The SSH path uses `/mnt/ws-jfs/ycfeng`.
Archive and all member SHA256 values pass. Only the nine derived admitted CSVs
>=1 MiB were removed locally (705,670,701 bytes); fitted models and final result
CSVs remain local. The native source CSVs stay in stage04 and its original OSS
location. Command: `ulimit -v 31457280; timeout 3600s python3 -u /data/ycfeng/tmp/d31_storage_20261030/archive_analysis.py`, exit 0.
Complete script, manifest, receipt and log are in `evidence/d31_storage_20261030/`.

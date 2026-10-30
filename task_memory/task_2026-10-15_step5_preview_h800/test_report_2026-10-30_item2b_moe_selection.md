# Item 2b MoE supplement selection verification — October 30, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Verify source-based supplement selection, close focused review, and retain actual collection as a separate prerequisite. |

## Result and limits

The tests-only selector is verified. It preserves exact source physical/live/context keys and both empty-launch kinds, then uses the existing joint ordered-count domain to select actual recorded source owners of missing support. Previously supported counts remain planning evidence and never become new measured rows. Every planning input is checked against `source_counts`, including inputs covered only by prior models.

The final active-count correction excludes all-zero vectors from unseen active evidence. A symmetric input may omit its source/order pair; a package without unseen active candidates reports `INSUFFICIENT_EVIDENCE`. These planning flags do not admit timings, approve routing, or replace native lookup and held-out accuracy checks.

No simulator core, profile table or predictor option changed. The retained 77/77 fidelity and 519/519 cache equality remain applicable; neither was rerun. No GPU job or new G/E comparison was performed. G/E remain at the retained `w01_q2` readings, and cadence remains off with collective B unchanged.

## Environment and provenance

- Worktree: `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`, pre-step HEAD `9723ea6f6eb3b4d28d9c9401c0becf4fffd6410c`.
- Changed code: `tests/integration/step5_pd/moe_curve_selection.py` and `moe_curve_analysis.py`; hashes are in `evidence/d31_item2b_moe_selection_20261030/verified_sources.json`.
- Runtime Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6, GCC 11.3.0.
- Scratch: `/data/ycfeng/tmp/d31_moe_selection_20261030/`.
- CPU checks used `ulimit -v 12582912`, `timeout 60s`, `PYTHONDONTWRITEBYTECODE=1`, explicit `PYTHONPATH`, and temporary files under `/data/ycfeng/tmp`.

## Verification

| Check | Expectation | Observed | Status |
| --- | --- | --- | --- |
| Initial constructed selection checks | Joint-domain rejection, both empty kinds, exact source keys, and no repeated supported DECODE supplement | 20 checks passed; original artifacts retained, not rerun | Historical PASS |
| Initial profile CLI dry runs | Four explicit train/held-out method invocations | 576 planned cells; no GPU execution | Historical PASS |
| Review counterexamples | Corrupted prior counts rejected; no invented pair; missing active evidence remains pending | 15 checks pass in `review03.json` | PASS |
| Final empty-count counterexample | Prior-supported empty counts cannot prove unseen active accuracy | DP2/DP4 pass: old difference includes one zero vector, active difference is zero, pair retained, ready=false | PASS |
| Final constructed selector CLI | Complete software envelope is handled without claiming native acceptance | PREFILL plans 2 training and 2 held-out inputs, reports `INSUFFICIENT_EVIDENCE`; price/canonical flags false | PASS |
| Selected-input check | Only changed profile inputs require another dry run | Training inputs identical; held-out selection changed | PASS |
| Final affected dry runs | Current held-out inputs match actual profiler output | 2 method outputs, 144 cells each; 288 planned cells | PASS |
| Single-method analysis entry | Reuse prior fits; absent pair is explicitly uncollected | 14 cache loads, zero fits, 336 identical predictions, 14 original cache files unchanged; 16 non-exact and 16 estimated active predictions | PASS |
| Entry rejection checks | Default missing CSV, duplicate method and retained-output writes fail | Default `moe.csv` required; duplicate method rejected; four equality/child output paths rejected; six retained files unchanged | PASS |
| Final affected pytest | Existing analysis tests pass after the last analysis edit | 7/7, 8.46 s, exit 0 | PASS |

The initial fixtures and complete inventory envelope are constructed software inputs. They must never be submitted as actual supplements or cited as canonical demand coverage. Counts above are software checks and planned cells, not native measurements. Initial and final dry-run counts are not added together as measured coverage.

The final analysis pytest command was:

```bash
ulimit -v 12582912
timeout 60s env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview \
  TMPDIR=/data/ycfeng/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest \
  tests/unit/test_step5_moe_curve_analysis.py -q \
  --basetemp /data/ycfeng/tmp/d31_pytest/moe_selection_final08 \
  -p no:cacheprovider -p no:logging
```

Focused scripts and exact child commands are retained in the evidence directory: `validate_empty06.py`, `single_method03/verification.json`, `dry_runs_final09.json`, and `collect_final_dry09.py`. The final selector CLI used `--coverage-dir /data/ycfeng/tmp/d31_moe_selection_20261030/constructed_entry02/coverage --role PREFILL --method KERNEL_ONLY --output-dir /data/ycfeng/tmp/d31_moe_selection_20261030/prefill_final08`.

## Failed auxiliary checks and their resolution

The first new counterexample script used the wrong model attribute and then attempted to slice the dictionary returned by `source_counts`. Both failures occurred before the intended assertions; `empty04.log` and `empty05.log` are retained. The corrected script uses `ReplicaConfig.router_topk` and contiguous expert-ID indexing and passes both topologies.

An equality check first compared tuple-containing `to_json()` objects to JSON lists. Reading both inputs through `read_routing_profile_inputs` established that training was unchanged but held-out selection had actually changed. Only the affected held-out dry runs were therefore required.

The first dry-run receipt writer attempted to parse the model warning as JSON and failed after one child had exited 0; its uncollected companion was canceled when the event loop closed. The completed CUDA_EVENT output was retained. Reading the actual `_dry_run()` output structure recovered its 144 cells; only the uncollected RECORD_FUNCTION companion was executed again. Both final outputs contain exactly the current held-out inputs. This auxiliary failure affected no GPU job or native observation.

## Review

Standards: Erdos (`01a18c2e-9b32-7562-8652-528af7d72c0d`) reports No findings after prior-count/source-key corrections. Spec: Heisenberg (`01a18c2e-d1b4-7651-8666-97b94a9b6098`) reports final No findings after excluding all-zero active candidates. Both reviewers are closed. Details are in `review_2026-10-30_item2b_moe_selection.md`.

## Actual collection and next action

At 2026-10-30 18:15:57 HKT, original source02 PIDs 2247848/2247895 still ran from clean `16d83e79`; prefixes were 4,909/3,338 forwards. Complete inventory summaries and coverage receipts were absent. Sole collector PID 2759170 remains unchanged. See `resume_snapshot02.json`. A prefix is not a completed-request count.

Continue the original collector, requiring 128 requests, 917504 total tokens and 131072 output tokens per topology. Select actual supplements only from its complete coverage, stage into new directories, verify/dry run, and submit through Pi. Native count, CV <=5%, held-out support and actual position-schedule coverage remain prerequisites for routing acceptance and clean G/E. The already required L2 linear measurements remain independently pending; finite stage04 measured MoE only.

## Authorized cleanup

Removed only the 14 completed entry-derived `admitted_*.csv` duplicates under this step's `single_method01/03` output directories: 1,035,041,294 bytes. Their hashes and exact paths are in `derived_csv_cleanup.json`. Native raw files, original numerical-analysis models, active inventory caches, logs and small receipts are retained. This uses the user's October 30 disk-cleanup authorization; no new cloud upload was needed for these disposable derivatives.

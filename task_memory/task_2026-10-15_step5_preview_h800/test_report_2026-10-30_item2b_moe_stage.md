# D31 Item 2b: MoE supplement stage capability

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Record four-role/topology fixture verification, the JSON comparison diagnosis and closed stage-immutability review. |

## Result and limits

`tests/integration/step5_pd/moe_curve_stage.py` builds and verifies separate H20032/H20064 PREFILL/DECODE MoE supplements using the existing `describe_p0_profiles`, `describe_job` and `stage_package`. The caller supplies disjoint training and held-out inputs and selects only the required CUDA_EVENT or KERNEL_ONLY producer methods. Each stage binds the position-cyclic image and installed-source listing and requests one non-preemptible H200 on step_main. This is a tests-only code change; it publishes no measurements or prices.

All four explicitly constructed fixtures passed the actual CPU planning CLI: 12 dry-run commands and 5,184 planned cells. A fresh DP4 DECODE fixture then verified the review corrections with two more dry runs and two rejected output paths. These fixtures do not establish canonical coverage, timing quality, or a GPU result. No GPU was submitted. Existing 77/77 default fidelity and 519/519 cache equality are retained because `frontier/`, `data/config`, profiling data and the fidelity driver are unchanged from clean16d83e79; the matrix was not rerun.

## Environment and exact execution

- Worktree: `/data/ycfeng/Frontier/.worktrees/step5-preview`; parent HEAD `0ee9be6f`.
- Imported, staged simulator: `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`, commit `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`.
- Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python3.10.6/GCC11.3.0.
- Environment: PYTHONPATH points to the clean simulator; PYTHONDONTWRITEBYTECODE=1, TMPDIR=/data/ycfeng/tmp, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, WANDB_DISABLED=true, VIDUR_DISABLE_WANDB=1. STEP5_POSITION_CYCLIC_IMAGE is the D31.3 pinned f037d958 image.
- Worker dependencies: `/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site`, already verified for the image's Python3.12. CPU CLI verification uses the current CPU environment rather than loading those ABI-specific worker packages.

The preceding invocation receipts and scripts are retained, rather than reconstructed or rerun. They record the exact build/verify arguments, commands, working directory, UTC timestamps and exits:

```text
/data/ycfeng/tmp/d31_moe_stages_20261030/validate_fixture01.py
/data/ycfeng/tmp/d31_moe_stages_20261030/resume_verify02.py
/data/ycfeng/tmp/d31_moe_stages_20261030/fixture02_result.json
```

This continuation ran the review-correction check once:

```bash
ulimit -v 31457280
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_moe_stages_20261030/validate_review03.py > /data/ycfeng/tmp/d31_moe_stages_20261030/review03.log 2>&1
```

Its actual commands and times are in `review03/result.json`. New stage: `/data/ycfeng/tmp/d31_moe_stages_20261030/review03/package/stage`; output verification is its sibling under `review03/verification`. Old fixture stages were not modified. Every producer command is the staged `python -B -m frontier.profiling.moe.main ... --dry_run`, retaining typed inputs, requested method, TP1 and the selected EP16/32.

## Expected and observed results

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| H20032 DECODE, record_function | Two commands,576 planned cells | Two,576 | PASS |
| H20032 PREFILL, both methods | Four commands,1,152 planned cells | Four,1,152 | PASS |
| H20064 DECODE, record_function | Two commands,1,152 planned cells | Two,1,152 | PASS |
| H20064 PREFILL, both methods | Four commands,2,304 planned cells | Four,2,304 | PASS |
| Payload integrity per original fixture | All7,731 hashed payload files valid | All7,731; no payload edit | PASS |
| Worker import preflight | Disable bytecode before imports | Actual generated argv begins python3 -B -c | PASS |
| Verify output equal to stage | Reject before writing | Exit1 with explicit frozen-stage error | PASS |
| Verify output under stage | Reject before writing | Exit1; target directory not created | PASS |
| Fresh DP4 stage verification | Two dry runs;1,152 planned cells | Two;1,152 | PASS |
| Fresh stage after all verification calls | Every file identical; no bytecode | 7,732/7,732 hashes identical, zero pyc | PASS |
| Source binding | Existing clean source record | Exact repository/commit equality | PASS |
| Actual128-request source inventory | Both complete request/token outputs | Original processes still active | PENDING |
| Native measurements / canonical position support | Real rows and accepted support | Not attempted by these fixtures | UNVERIFIED |

The first four verifier calls returned failure after their actual CLI exited0. The checker compared dataclass tuples directly with JSON lists. `verify_cause01.json` reproduces the mismatch and shows that JSON-normalized input, cell counts, TP and EP are equal. The correction compares the staged raw JSON after typed validation and checks input count. Only affected verification was repeated; original stage files remain frozen.

Standards review then identified two stage-immutability issues: the preflight Python process could create bytecode, and verification output could be placed under the frozen stage. The preflight now uses -B; output equality and descendants are rejected before any write. The builder also reuses existing `committed_source()` rather than duplicating its clean-source check. Final Standards and Spec report no findings; see the matching review record.

## Original-running work and next acceptance

At2026-10-30T09:18:16Z, original source02 inventories remained active: H20032 had3,351 flushed forwards and108 seen request IDs; H20064 had2,216 and79. These are prefixes, not completed-request counts. Gzip streams are open and neither inventory summary exists. Sessions27426/26050 and Python2247848/2247895 remain protected. Collector50581/Python2759170 is the sole collector and still waits for complete128-request outputs,917504 total tokens and131072 output tokens.

After its actual coverage CLI lists gaps, use the verified stager only for necessary operator cells, with fresh names and verify/dry run before Pi submission. Profile quality, exact source/empty keys, ordered-count support, held-out accuracy and actual position-schedule coverage precede routing acceptance and clean G/E. B remains unchanged and cadence remains off. There is no new G/E calibration result.

Selected evidence: `evidence/d31_item2b_moe_stage_20261030/`; full unsubmitted fixture payloads remain in scratch. Raw logs are retained losslessly as gzip with original-byte hashes. Check-progress: `check_progress_2026-10-30_item2b_moe_stage.md`.

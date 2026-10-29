# D31 Item 2b C: stage-owned kernel gaps

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Verify C public P/D completion, ordinary review and clean77-case fidelity. |

## Result and scope

PASS for source/CPU behavior. Input-cast and final-residual counts now own their
kernel gaps at the stage boundary. The measured operator durations remain intact;
layer kernel gaps exclude these two counts. Stage totals, first attention scope,
real final helpers and the component ledger each consume the appropriate gap once.
Dummy completion consumes final residual duration plus gap and updates both stage
elapsed times, with no serving metric. Event-inclusive behavior and family selection
are unchanged. B prices, routing and E cadence remain unchanged.

Five core files match clean fidelity candidate936b8e79 byte for byte. Public tests
passed at clean120cc628; only test fixes separate it from936b8e79. No new simulation
run was needed after these test-only fixes. Core source identity is retained in
`evidence/d31_item2b_c_20261029/source_identity.json`.

## Verification

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Public shared P/D predictor, real/dummy | Preserve92 measured roots; exact boundary count/family ownership; ledger closes; correct final events and no dummy serving metrics | 5 passed/76.81s | PASS |
| Initial affected regression | No new core failure | 136 passed/4 failed/151.48s; one copied-owner fixture lacked mandatory zero-valued attention entries and passed after fixture repair; remaining3 are baseline failures | PASS with retained baseline failures |
| Baseline serving reproduction | Same two missing `take_forward_start_batch` fixture failures | 2 failed/2.33s on unchanged baseline | Baseline confirmed |
| Ordinary design/implementation review | Resolve dummy final path; no actionable findings | Design P2 fixed; final0 findings | PASS |
| Fresh full fidelity | 77/77 identical | 77 compared,77 identical,0 missing/mismatched/failures/provenance findings | PASS |
| Clean-cache identity | Same519 model files on both sides | Both --clean-cache=true,519/519,0 differences/findings | PASS |

Initial regression retains `test_every_collective_launches_one_kernel_by_default`
and the two first-serving fixture failures. The full original regression argv was
not preserved across handoff; its log is `regression01.log` in scratch, and no
unrecorded command or full-suite green result is claimed. The corrected copied-owner
case passed in `public02.log`. Public01/02/03 failures were fixture expectations,
an illegal no-attention/no-FFN slice, and missing stage-owner setup respectively;
core bytes did not change during those corrections. A mistyped interpreter path
exited127 before public04 started; `public04.log` retains that error.

## Exact final commands and environment

Scratch: `/data/ycfeng/tmp/d31_item2b_c_20261029`.
Runtime Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`.
Fidelity Python: `/data/ycfeng/envs/frontier-py310/bin/python`,3.10.6,
NumPy2.2.6/pandas2.3.3/SciPy1.15.3/sklearn1.7.2.
All commands use `ulimit -v 31457280`, `TMPDIR=/data/ycfeng/tmp`,
`PYTHONDONTWRITEBYTECODE=1`, and `PYTHONPATH` set to the selected checkout.

```bash
# cwd: /data/ycfeng/Frontier/.worktrees/step5-d31-c-public-20261029 (120cc628)
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest   tests/unit/test_step5_measured_public_predictor.py -q   --basetemp /data/ycfeng/tmp/d31_pytest/item2b_c_public04   -p no:cacheprovider -p no:logging

# Existing run collected; not restarted.
timeout 1200s /data/ycfeng/envs/frontier-py310/bin/python -B   tests/e2e/refactor_fidelity/run_matrix.py run   --repo-root /data/ycfeng/Frontier/.worktrees/step5-d31-c-boundary-20261029   --label boundary_c --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030   --python-bin /data/ycfeng/envs/frontier-py310/bin/python --clean-cache

mkdir -p /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/compare_boundary_c
timeout 180s /data/ycfeng/envs/frontier-py310/bin/python -B   tests/e2e/refactor_fidelity/run_matrix.py compare   --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/compare_boundary_c   --baseline-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/curves_runtime02   --candidate-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/boundary_c
```

The unchanged baseline27b6609f was reused. No A3/D or baseline simulation was
repeated. The final comparison and public logs are retained in
`evidence/d31_item2b_c_20261029/`. Test fixtures demonstrate timing accounting, not
native H200 latency. New operator measurements, coverage and final G/E remain open.

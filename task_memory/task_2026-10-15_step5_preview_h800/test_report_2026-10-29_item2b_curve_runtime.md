# D31 Item 2b A3/D count-domain and shared runtime verification

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Verify actual P/D queries, close the warm-point regression and ordinary review, and confirm final clean 77/77 fidelity. |

## Scope and current result

CPU runtime checks pass on clean candidate
`27b6609f4722dbdf5489290cda69f7d5df9379d4`, based on `4a07ce706f1c`.
Ordinary review closed all findings, including the final binding parse corrections.
Fresh default fidelity passes 77/77, comparator exit0, with equal 519/519 clean
cache inventories and no provenance or evidence findings. The 12 source/test
files in the development checkout match the final clean candidate byte for byte.
This closes source/CPU acceptance for the runtime slice.

The implementation uses admitted ordered-count support within the selected
role/family/native/physical-width partition, retaining the existing load-feature
RF and paired kernel-count query owner. It selects gathered experts before
source operators, checks source-local exact pairs, preserves separate exact
empty-local/all-dummy prices, and uses ordinary measured DP/TP communication.
Both public result types expose operator costs without fabricating a physical
frame or collective proof. Existing physical-point rules remain enforced.

All new timing observations in these tests are explicitly **CPU fixtures**.
They are not H200 measurements, admission evidence, a canonical workload census,
or evidence of final E2E accuracy. D31.10 whole-step tables remain prohibited.

## Environment and evidence

Development checkout: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
Final clean checkout:
`/data/ycfeng/Frontier/.worktrees/step5-d31-curves-runtime02-20261029`.
Runtime Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`,
Python3.10.6. Fidelity Python: `/data/ycfeng/envs/frontier-py310/bin/python`,
Python3.10.6. Scratch: `/data/ycfeng/tmp/d31_item2b_curves_20261030`.
Selected evidence: `evidence/d31_item2b_curve_runtime_20261029/`.

Heavy commands use this environment; each test gets its own basetemp:

```bash
ulimit -v 31457280
export TMPDIR=/data/ycfeng/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD
```

## Runtime and regression results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| public10, inherited completed run | Actual DP2/DP4 shared P/D, both result types; empty-kind and ordinary-linear corrections | 22 passed /103.62s; original session61786 collected exit0 | PASS |
| public14, clean first candidate | One occurrence per priced operator, exact compute/collective gaps, ambiguous second native identity rejected even after cached prediction | 2 passed /94.12s | PASS |
| regression12, affected set | No new failure compared with retained baseline | 152 passed /9 failed /340.98s;8 baseline failures and1 new warm-point parsing regression | Initial FAIL; new failure corrected below |
| binding15 | Existing physical-point and public query checks after duplicate FFN parse removal | 18 passed /1 failed /202.26s; warm-point failure persists | FAIL; first cause hypothesis ruled out |
| binding16 | Warm physical-point parsing limit and stale/fresh row, identity and model checks | 1 passed /11.42s after reading only the coverage metadata in feature construction | PASS |
| public17, final clean candidate | Original warm-point regression plus actual DP2/DP4 public callers on final bytes | 3 passed /97.45s, exit0 | PASS |

Runs overlap; counts are not added. The retained baseline failures are seven
`test_step5_measured_ffn_replay` fixtures lacking `moe_all2all_backend`, plus
`test_every_collective_launches_one_kernel_by_default` expecting that field on
all operator specs. Exact IDs and the baseline evidence comparison are retained
in `regression_disposition.json`. The seven deferred measurement-family selector
failures were not run or reopened. No new failure remains in the executed set.

The new warm regression initially observed21 JSON reads against the unchanged
limit of fewer than20. Removing a redundant FFN binding normalization did not
fix it: the failed assertion occurs in `_step5_position_queries` before the
FFN predictor is called. The cause was feature construction normalizing an
entire native binding only to obtain its coverage declaration. It now reads
that field from the existing parsed measurement identity, retaining the normal
full model selection and all stale/fresh checks. The final regression passes;
no test threshold or error handling changed.

public11 and public13 failed while constructing the ambiguity fixture, first
mutating a serialized identity as a dict, then failing to reserialize the edited
dict. public14 and public17 use the registry's parse/canonical serialization
pair and exercise both ambiguity failures. Their old logs remain. Earlier
public05–08 and runtime04 failure records remain at the scratch path and in
progress.md; they were not deleted or used as passing evidence.

Selected fixture observations:

| Query | Expected duration / count | Actual | Absolute / relative error |
| --- | --- | --- | --- |
| Empty-local experts | .05ms /1 | .05ms /1 | 0 /0% for both |
| All-dummy experts | .09ms /2 | .09ms /2 | 0 /0% for both |
| Unseen active in-domain load | RF query, paired count7 | Both public results use RF, count7, repeated calls agree | No independent measured latency target; latency error undefined |
| Ordinary local linear width8 | In-range prediction from widths4/16/32 | Accepted, exact_lookup=false | No independent measured target; error undefined |
| Domain, source-pair, graph/vector or quantization mismatch | Clear rejection | Expected errors in actual callers | Not a numerical comparison |

Final phase checks sum all operator durations and communications plus gaps,
require each positive operator exactly once, and verify gap ownership for
combine, routed TP and merge. Event-inclusive execution has no added compute
gap; the kernel-only fixture charges its configured .002ms per kernel exactly.
No stage scheduler or real GPU timing is inferred from the layer fixture.

## Exact commands

Runtime/public10 command is preserved in progress and the original handoff.
The affected regression ran from the development checkout:

```bash
timeout 600s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest \
  tests/unit/test_moe_operator_curves.py \
  tests/unit/test_step5_measured_ffn.py \
  tests/unit/test_step5_measured_ffn_replay.py \
  tests/unit/test_moe_routing_runtime.py \
  tests/unit/test_moe_routing_conservation.py \
  tests/unit/test_prediction_measurement_bindings.py \
  tests/unit/test_kernel_gap_pricing.py \
  tests/unit/test_step5_measured_public_predictor.py \
  tests/unit/test_moe_prediction_coverage.py \
  tests/unit/test_moe_grouped_gemm_padded_features.py \
  -q --basetemp /data/ycfeng/tmp/d31_pytest/item2b_curves_regression12 \
  -p no:cacheprovider -p no:logging
```

binding15 selected `test_prediction_measurement_bindings.py` and
`test_step5_moe_curves_runtime.py`, with timeout300s and basetemp
`item2b_curves_binding15`. binding16 selected only the node below, with
 timeout180s and basetemp `item2b_curves_binding16`. public11/13/14 selected
`test_step5_moe_curves_runtime.py`, with timeout300s and their correspondingly
named basetemps. public14 ran from the first clean candidate;11/13/15/16 ran
from the development checkout. The final command ran from the final clean
checkout with the environment above:

```bash
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest \
  tests/unit/test_step5_moe_curves_runtime.py \
  tests/unit/test_prediction_measurement_bindings.py::test_prepared_points_follow_actual_model_rows_identity_and_fresh_queries \
  -q --basetemp /data/ycfeng/tmp/d31_pytest/item2b_curves_public17 \
  -p no:cacheprovider -p no:logging
```

## Fresh default fidelity

Completed: session41841 returned exit0, with all77 cases producing artifacts.
The completed producer baseline was reused without rerun:
`/data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/curves_producer`.
The initial e2704d80 snapshot completed77/77 artifact production but predates
the final parsing correction and is not the source acceptance candidate.
Final fresh command:

```bash
timeout 1200s /data/ycfeng/envs/frontier-py310/bin/python -B \
  tests/e2e/refactor_fidelity/run_matrix.py run \
  --repo-root /data/ycfeng/Frontier/.worktrees/step5-d31-curves-runtime02-20261029 \
  --label curves_runtime02 --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030 \
  --python-bin /data/ycfeng/envs/frontier-py310/bin/python --clean-cache
```

The final comparison command was:

```bash
mkdir -p /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/compare_curves_runtime02
timeout 180s /data/ycfeng/envs/frontier-py310/bin/python -B \
  tests/e2e/refactor_fidelity/run_matrix.py compare \
  --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/compare_curves_runtime02 \
  --baseline-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/curves_producer \
  --candidate-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/curves_runtime02
```

Result: **PASS**, exit0. Identical77, mismatched0, failures0, missing evidence0,
provenance findings0, cache findings0; both manifests record clean-cache=true,
clean source and519 cache files. The harness revision labels differ, but
`git diff 90f74790 4a07ce70 -- tests/e2e/refactor_fidelity/` is empty.
The initial comparison exited1 because its output directory did not exist.
After creating it, the same retained artifacts compared successfully; no
simulation was restarted. Both comparison logs are retained.

## Remaining work

Source review/fidelity is complete. Next collect source-bound,
L2-evicted H200 operator observations with CV<=5%, validate held-out latency and
counts and intended P/D coverage, and only then change routing and rerun G/E.
C's two boundary-owned counts remain separate. B's statistic and all explicitly
deferred topics remain unchanged. G's accepted baseline stays w01_q2; E's w02
cadence rejection is unchanged.

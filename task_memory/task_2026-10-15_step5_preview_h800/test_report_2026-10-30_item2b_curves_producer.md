# D31 Item 2b A3/D producer and identity verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Record producer/identity source checks, ordinary review and clean77/77 fidelity; retain inference/measurement limits. |

## Result and scope

PASS for this source slice: input/cell/probe/fixture serialization preserves the
absent legacy declaration and explicit physical_point/operator_curves contracts.
The producer emits coverage and gathered width in both scopes. Separate DP2/EP16
and DP4/EP32 packages use their own source geometry. Shared training retains full
native metadata and separate duration/count identities at each gathered width.
Independent and standalone trainers reject new curves; physical-point indexing
cannot use curve audit rows. No actual operator curve query, H200 observation,
new price or routing switch is admitted by this deliverable.

## Source, environment and evidence

Development base:90f74790608b5cfcf2719784a27cd50ecc7e5076. Clean candidate:
ee4959724ff5552389119eddd07c40da8893b261, worktree
`/data/ycfeng/Frontier/.worktrees/step5-d31-curves-producer-20261030`.
The13 reviewed source/test files match that candidate exactly. Later count-domain
work is separate and excluded from this snapshot and completion claim.

Runtime tests use `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`
(Python3.10.6); fidelity uses `/data/ycfeng/envs/frontier-py310/bin/python`
(Python3.10.6). The producer call uses the existing Torch CPU environment,
`/data/ycfeng/envs/oneshot-opd-py312/bin/python` (Python3.12.13), with the existing
namespace bootstrap `/data/ycfeng/tmp/d31_item2b_l2_20261030/run_pytest.py`.
Heavy commands use `ulimit -v 31457280`, timeout,
TMPDIR=/data/ycfeng/tmp, PYTHONPATH=$PWD and OMP/OpenBLAS/MKL thread counts1.

Evidence: `evidence/d31_item2b_curves_producer_20261030/`.
Scratch: `/data/ycfeng/tmp/d31_item2b_curves_20261030/`.
The snapshot script, manifests, results and original failure logs are retained.

## Focused verification and ordinary review

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| New declaration/facts/registration cases | Round trips, topology, width identities and explicit failures | 19 checks pass across retained runs | PASS |
| Shared fitting and padded-schema regression | Curve schema works through real fit; old padded schemas retained | scope03:22 passed (1 shared check plus21 existing checks) | PASS |
| Actual source-local producer emission | Absent legacy field and explicit curve width survive producer | producer04:2 passed on Torch CPU | PASS |
| Wider affected regression | No failure in selected metadata, binding, routing, public predictor and probe checks | regression05:166 passed,142 skipped | PASS within executed scope |
| Ordinary Codex review | No outstanding source finding | Hegel: Standards0, Spec0 | PASS |

Totals overlap and are not added as distinct checks. Skips are not verification.
Scope01 retained10 passes and9 fixture errors because a new fixture failed to
create its tables directory. Scope02 retained8 passes,1 failure and10 deselections:
real shared fitting exposed an omitted post-fit coverage argument. Both causes
were fixed. Scope03 and regression05 validate the corrected schema plus the final
registration persistence/physical-point guard assertions. No product failure
remains from these runs. Detailed review:
`review_2026-10-30_item2b_curves_producer.md`.

The completed wider command, preserved from the active tool session:

```bash
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest \
  tests/unit/test_moe_prediction_coverage.py::test_shared_registration_keeps_complete_distinct_width_identities \
  tests/unit/test_moe_profiling_output_metadata.py \
  tests/unit/test_prediction_measurement_bindings.py \
  tests/unit/test_moe_routing_conservation.py \
  tests/unit/test_step5_measured_public_predictor.py \
  tests/unit/test_step5_dispatch_probe.py \
  -q --basetemp /data/ycfeng/tmp/d31_pytest/item2b_curves_05 \
  -p no:cacheprovider -p no:logging
```

Older scope invocations' complete command strings were not retained across the
handoff; their original logs and case scopes are retained. They were not rerun
only to reconstruct command history.

## Fresh clean fidelity

The completed L2 candidate c08f1d48 is reused as baseline; it is not rerun.
Fresh candidate command:

```bash
timeout 1200s /data/ycfeng/envs/frontier-py310/bin/python -B \
  tests/e2e/refactor_fidelity/run_matrix.py run \
  --repo-root /data/ycfeng/Frontier/.worktrees/step5-d31-curves-producer-20261030 \
  --label curves_producer --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030 \
  --python-bin /data/ycfeng/envs/frontier-py310/bin/python --clean-cache

mkdir -p /data/ycfeng/tmp/d31_item2b_curves_20261030/fidelity_compare
timeout 120s /data/ycfeng/envs/frontier-py310/bin/python -B \
  tests/e2e/refactor_fidelity/run_matrix.py compare \
  --output-root /data/ycfeng/tmp/d31_item2b_curves_20261030/fidelity_compare \
  --baseline-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/l2_candidate \
  --candidate-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/curves_producer
```

PASS:77/77 identical, comparator exit0, equal clean-cache inventories and no
provenance/definition/evidence finding. The first compare invocation omitted
creation of its output directory and failed writing comparison.json. Creating
that directory and rerunning only compare resolved the invocation error.
No simulation, baseline, source artifact or harness was changed for the retry.

## Limits and next work

The current rows used by these tests are CPU fixtures. Source verification and
legacy fidelity establish neither native timing quality nor canonical coverage.
Implement ordered-count hull admission, active/empty counts, shared P/D binding,
both public queries, communication and merge ownership. Then collect actual
L2-evicted H200 observations, CV and held-out errors before switching routing
and rerunning clean G/E. D31.10 forbids whole-step timing tables throughout.
Original G w02 is separately verified in915d2a2d; E continues to reject cadence.

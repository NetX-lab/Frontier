# Test report: D31 Item 2b design source checks

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record completed coverage review and count-domain feasibility evidence; keep GPU timing, canonical coverage and implementation unverified. |
| 2026-10-29 | Add CPU physical-width, position-period and exact-key cardinality witnesses for the A3/D coverage review. |
| 2026-10-29 | Close source review with E/L2 conditions and retain the separate A3/D design blocker. |
| 2026-10-29 | Record retained table scope checks, actual repeat ownership and profiling entry points. |

## Scope and environment

This is design verification, not an implementation or a new GPU measurement.
Source inspected: `a5d59bd8` (runtime code `c6526b39`) in
`/data/ycfeng/Frontier/.worktrees/step5-preview`. The existing G/E w02 runs use
their separate immutable checkout and inputs. No completed runtime test is rerun.
Read-only source checks used Python 3.10.6 and `rg`/`sed`.

Exact metadata/AST command, from the repository root:

```bash
ulimit -v 31457280
timeout 60s python3 /data/ycfeng/tmp/d31_item2b_design_20261029/inspect_profile_scopes.py > /data/ycfeng/tmp/d31_item2b_design_20261029/profile_scope_inventory.json
```

The checked JSON is retained at
`evidence/d31_item2b_design_20261029/profile_scope_inventory.json`.
The command exited 0. A follow-up Python check required 340 rows per MoE file,
zero missing backend/class identity fields, and both linear repeat sites.

## Observations

| Check | Expected condition | Observed result | Verdict |
| --- | --- | --- | --- |
| Selected producer identity can be retained for E | Existing MoE tables identify the measured native experts implementation | 680/680 rows have backend/class; each of two files contains 170 FP8 DEEPGEMM/TritonOrDeepGemmExperts and 170 BF16 TRITON/TritonExperts rows | PASS |
| A3/D rows cannot be relabeled from merged04 | Source-based measurements need actual routing/physical facts | Neither file contains native_context, routing_input or native_facts | PASS: absence confirmed; A3/D measurement coverage remains UNVERIFIED |
| L2 flush reaches every linear observation | Identify all repeats before choosing insertion point | LinearOpWrapper passes 20 repeats to GPTModel for RECORD_FUNCTION; GPTModel.forward repeats internally | FAIL for the initial outer-flush-only design; implementation has not begun |
| E does not depend on a previous grouped prediction | Check caller order | sklearn_moe_execution_time_predictor.py and moe_operator_times.py have shuffle-before-grouped calls | PASS: design now uses the selected model directly |
| Operator profiling uses an existing staging path | Source package and producer commands have existing owners | profiling/step5/job.py composes role producers through common/step5_job.py; canonical_stage.py is the native workload path | PASS |

The linear repeat sites are in `linear_op_wrapper.py:80` and
`linear_op_impl.py:1173`. Source inspection also identified the nested embedding
call and once-per-forward MTP scopes. Codex review
chooses eviction inside the existing repeat loop and retains the current outer
embedding/residual setup and once-per-forward MTP calls. The design now uses
that choice; its implementation and runtime checks remain pending. The L2 correction
must cover native grouped event/record-function loops, local wrapper calls and
source-bound cells, and exclude eviction from timed scopes and kernel counts.

## Review disposition

`review_2026-10-29_item2b.md` completes the ordinary source/design review.
E is ready under selected-model identity and paired duration/count conditions;
L2 is ready with internal linear eviction and all actual MoE collection loops.
The physical-cell trace also needs repeated samples; one sample with std=0 does
not prove stability. These corrections are incorporated in the design.
The initial review left A3/D's coverage contract unresolved. The later dated
follow-up in `review_2026-10-29_item2b_coverage.md` accepts the revised count-domain
operator-curves design for shared-manager construction; its implementation and
measurement remain unverified. No new price or runtime schema is admitted.
B remains unchanged; C is confined to the two known boundary-owned gaps.

## Validation limits

No duration, CV, new operator coverage, cadence acceptance or E2E gate is claimed.
The 680-row check proves retained metadata availability, not runtime selection;
E still needs actual selected-family output/count checks after implementation.
The existing 77/77 numerical fidelity result is unchanged, including its recorded
unverified official clean-cache flag. No old manifest was edited.

For the next required fidelity run, run_matrix.py:337 removes `<repo>/cache` only
when that directory exists, and `_run_case` removes an existing output case.
Fresh worktrees with absent cache directories and a new output label avoid both
deletions while allowing the required --clean-cache receipt. If either exists,
choose a fresh path; do not delete retained evidence. This inspection does not
re-run or relabel the previous matrix.

## A3/D coverage witnesses, 2026-10-29

Source is still c6526b39 at documentation HEAD 45ff2830. Runtime G/E source and
inputs were not edited. The only new execution is a bounded CPU diagnostic:

```bash
bash -c 'ulimit -v 31457280; export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1; timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_item2b_coverage_20261029/inspect_source_features.py > /data/ycfeng/tmp/d31_item2b_coverage_20261029/source_features.json 2> /data/ycfeng/tmp/d31_item2b_coverage_20261029/source_features.stderr'
```

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
Python 3.10.6. Exit 0; stderr empty. Script and JSON are retained in
`evidence/d31_item2b_coverage_20261029/`. The model dimensions are checked
against the local Step source config; production `WaveRoutingSource`, expert
materialization and `MoELoadImbalanceInput` calculate the examples.

| Expectation | Observed result | Verdict |
| --- | --- | --- |
| Equal assignments at unequal physical widths must be distinguishable | Existing 14 features are identical at DP2 32/48 rows and DP4 64/96 rows | PASS as a demonstrated old-schema limitation |
| Absolute positions need not always be a measurement key | Shifting every interval by 44 preserves all expert counts at DP2 and DP4 | PASS for count semantics; no latency equivalence claim |
| Aggregate statistics omit ordering | Reversing the example local count vector preserves all 14 values within 1e-14 | PASS as a feature property; the reversed vector is not claimed to be a canonical reachable source |
| Empty routing does not imply an empty physical launch | All-dummy examples have 32/64 physical rows and zero live assignments | PASS for workload semantics; native times remain unmeasured in this diagnostic |
| Exact full-vector coverage has a finite campaign cost that must be considered | A rank touches up to 4/3 position residue groups; at 128 global requests, combinatorial counts are 12,082,785 / 366,145 | PASS for domain-valid counting; canonical reachability and actual campaign size remain UNVERIFIED |
| Retained stage rows suffice for a complete source-key census | All 2380 inspected curve ledger rows lack explicit context arrays and DP physical shape | FAIL for that intended use; do not infer a complete census from it |

The combinatorial count is `C(128 + b, b)`: assign nonnegative request counts
to each of the b residue groups touching a rank, using one remote residue
group for the remaining requests. The actual trace may reach only a small
subset; no claim of exhaustive canonical reachability follows. The native
selector, time, kernel count and cache-state behavior were not executed.

Darwin completed the review in `review_2026-10-29_item2b_coverage.md` and
rejected exact-vector lookup as the full A3/D solution. The lead replaced the
unimplemented subsection with physical_point and operator_curves contracts.
Darwin's dated follow-up accepts that design in its explicit shared-manager
scope, with implementation and native acceptance still required.
No new coverage contract, feature schema, runtime selector, profile plan or
timing row has been implemented. Several source inspections named
nonexistent files; `rg --files` located the actual owners. Those local read
errors did not touch the running simulators or constitute runtime test failures.


## Count-domain feasibility probe, 2026-10-29

This one additional probe tested the review's explicit concern that nonlinear
statistics can make hull admission almost an exact lookup. It used production
position counts and `MoELoadImbalanceInput`, then compared feasibility in
statistics space and ordered-count space. The command was started by the
preceding continuation and collected here; it was not launched twice.

```bash
bash -c 'ulimit -v 31457280; export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_item2b_coverage_20261029/probe_load_domain.py > /data/ycfeng/tmp/d31_item2b_coverage_20261029/load_domain.json 2> /data/ycfeng/tmp/d31_item2b_coverage_20261029/load_domain.stderr'
```

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
Code baseline c6526b39, documentation HEAD45ff2830; no runtime code diff.
Python3.10.6, NumPy2.2.6, SciPy1.15.3, seed0. Output timestamp
2026-10-29T14:52:35.737011+00:00. Exec session75895 returned exit0;
stderr was empty. Original script/output bytes are retained at
`evidence/d31_item2b_coverage_20261029/probe_load_domain.py` and
`evidence/d31_item2b_coverage_20261029/load_domain.json`.

| Check | DP2/EP16 | DP4/EP32 | Verdict |
| --- | ---: | ---: | --- |
| Fixed gathered width / inspected EP rank | 32 / 1 | 64 / 2 | Observed scope only |
| Constructed domain vertices | 5 | 4 | CPU inputs, not measured GPU rows |
| Statistics-space training rows (vertices +96 interior) | 101 | 100 | Source-valid synthetic inputs |
| Held-out query rows absent from training count vectors | 30 | 29 | Non-exact rows; not claimed distinct |
| Queries accepted by the full-statistics hull | 1/30 | 0/29 | FAIL as a useful general admission choice for these examples |
| Queries accepted by the ordered-count hull | 30/30 | 29/29 | PASS for these count-domain examples |
| Largest reported scaled equality residual | 0 | 0 | PASS against the probe's <1e-10 check |
| Constructed wider launch rejected | Yes | Yes | PASS for that outside-domain load |

The JSON field `measured_domain_vertices` names the **constructed** vertices
in this feasibility script; the file's own limits explicitly say they are not
measurements. The wider-launch probe increases live counts as well as physical
width. It shows rejection of that count vector, not implementation of an
exact physical-width partition. The earlier equal-count/unequal-width witness
is why production partitioning must separately enforce physical width.

The follow-up design chooses raw count-domain membership and a separate
load-statistics estimator. It retains exact source-local and empty queries,
constant measured kernel counts per curve partition, actual producer receipts,
full native binding equality, communication payload checks and public cost
accounting. Shared-manager-only support is explicit; the independent native
name-overwrite path and standalone trainer are not silently declared fixed.

No actual RF latency model was fitted or selected here. The probe establishes
no native selector invariance, mask/order equivalence, GPU duration/count/CV,
whole canonical input coverage, or new G/E accuracy. It also does not exercise
the generic on-demand predictor's bounds: implementation must remove observed
nonlinear-statistic bounds only for the declared curve wrapper after count
domain validation, retaining ordinary validation and count/cache handling.
All actual implementation, native measurement and final acceptance checks
remain required in the ordered plan. No completed regression was repeated.

Archive verification at this checkpoint read all four script/JSON pairs and
required equality with their scratch originals, both stderr files empty, and
every reported DP2/DP4 feasibility result consistent with its totals, positive
weights and zero equality residual. PASS. `git diff --check` passed for the
task's tracked changes. No `frontier/` or tracked `tests/` source diff exists;
the unrelated untracked `attention_census.py` remains untouched.

Final original-run observation: `ps -p 978278,978280 -o pid,etime,%cpu,stat`
at2026-10-29T15:04:22Z reports both active after53m01s, CPU91.7%/91.6%.
Neither wrapper `.exit`, Frontier summary nor either comparison output exists.
This records process progress only; no request-completeness or cadence verdict
is inferred. Their existing wrappers continue to generate comparisons on completion.

Commit attempt1 returned128 for a pre-existing Git index.lock. The following
read-only inspection found the lock absent, HEAD unchanged and the exact12
task files still staged. Its creator was not identified; no crash is inferred.
No lock was deleted and no process was signaled. The scoped retry uses
`git commit --only` with the same explicit12-file list.

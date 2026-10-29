# Test report: D31 Item 2b design source checks

## Modification History

| Date | Change |
| --- | --- |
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
A3/D remains unresolved at the explicit curve/exact coverage contract and joint
physical-width/load schema. No fallback, new price or schema change is admitted.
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

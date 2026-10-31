# D31 Item 2b: actual position-priced demand observation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Close both implementation P1 findings with direct checks/review and start the sole original-result consumer. |
| 2026-11-01 | Prepare the exact-cache Simulator observation after the completed balanced-schedule support review. |

## Question and existing evidence

The two original `normal_init02` processes generate production caches for the exact role-specific qualified inputs on clean `cabcff41`. They construct `ExecutionTimePredictionModelManager`; they do not construct `Simulator` or its predictors. The completed source/support inventories describe a schedule priced with `balanced`, including 19 H20032 and 10 H20064 missing source keys. They cannot establish the demands of a position-priced schedule.

The next observation must answer whether the normal Simulator can initialize from those exact caches and, if it can, which immutable request-owner source inputs and operator queries it actually reaches with `position_cyclic`. The first strict rejection is useful evidence even when no request completes. In particular, H20032's qualified PREFILL KERNEL_ONLY inputs lack paired BF16 source operators at gathered width 2; initialization may reject this before a forward. CUDA_EVENT PREFILL dummy source keys at widths 6129/6131 are additional recorded gaps. No completed measurement or support inventory is repeated to test this hypothesis.

## Execution

Use a task-local entry under `/data/ycfeng/tmp/d31_position_demands_20261101_01/` and a fresh `runtime01` directory per case. Require the original initializer's terminal success and cache directory. Read its exact `command.json`, change only the metric output directory and log verbosity, and keep its cache path, trace, four training workers, measured communication inputs and predictor options. Verify the source checkout is clean and pinned to `cabcff41`.

Parse the real CLI configuration, apply its seed, construct `Simulator(config)` and call `run()`. Record the model-manager cache loads. A reached estimator-creation seam stops this diagnostic and records a cache/configuration failure before fitting; it does not generate replacement models. Initialization and complete runtime execution are separate result fields.

During runtime, observe `_predict_step5_position_execution` and `_predict_step5_ffn_operator` through temporary delegating wrappers. Record the actual `lane.routing_source`, its request-position intervals, physical/live rows, graph modes, forward-group IDs and ordered expert counts. Retain unique operator queries, selected layer/method/role/native identities, successful original return values and the first original exception. Delegate each original call once with its original arguments. Restore the wrappers when the entry ends. Retain the traceback and no substituted prediction.

An initialization error is recorded as such, with zero observed forward or pricing claims. A runtime error retains the successful prefix and the rejected query. `canonical_position_schedule_coverage` can become true only after the entire 128-request workload completes with both roles, positive successful operator evidence, no cache miss or query rejection, and the existing request-metric/token checks passing. Its result remains a diagnostic, with routing admission, price publication and G/E acceptance false pending the recorded review route.

## Verification and limits

1. Consume each existing initializer once; preserve its logs, actual failure and cache. Inspect command differences and input bindings before using a cache.
2. Obtain one Codex review of this concrete observation path while the original cache generation continues. This is task instrumentation, with no new simulator feature or public configuration.
3. Verify the entry's actual production method signatures and parse it with Python. Do not add a persistent test suite for this single observation.
4. Run one instance per complete cache, concurrently when the two cases are ready. Use the runtime Python, `ulimit -Sv 31457280`, an explicit timeout, thread limits and task scratch.
5. Report every observed rejection and evidence limit. Carry the completed balanced-schedule missing-key inventory forward; a strict prefix cannot enumerate later unexecuted position demands.

D31.5 CV <=5%, heldout separation and D31.10 remain mandatory. The observation neither switches `frontier_workload.py`'s E2E default nor releases closed PREFILL/source96/L2 diagnostics. Routing review and clean G/E follow compatible inputs and actual coverage.

## Disposition

DESIGN_ACCEPTED by independent Codex/Kepler, with no blocking finding or required design correction. The review is retained at `/data/ycfeng/tmp/d31_position_demands_20261101_01/design_review01.md`. Both original normal initializers remain running. Implementation review01 identified two P1 recording/context defects; the scoped fix passes 30 direct checks and review02 is IMPLEMENTATION_ACCEPTED. Sole consumer PID119660/session3324 is running and waits for the original terminal manager/cache results before an actual Simulator observation. No actual runtime coverage is claimed. See `test_report_2026-11-01_item2b_position_demands.md`.

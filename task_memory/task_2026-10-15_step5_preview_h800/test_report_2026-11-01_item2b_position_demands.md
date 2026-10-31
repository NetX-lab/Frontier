# D31 Item 2b: reviewed actual-position observation entry

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Verify all four Simulator setup cache-input identities; retain initial checker failure and bounded cleanup03. |
| 2026-11-01 | Close two observer P1 findings, retain30 direct checks and start one consumer of the original production initializers. |

The task-local observer is ready: independent design and implementation reviews are accepted, with 30/30 direct checks passing. Actual manager completion, Simulator initialization and canonical position-priced coverage are still pending. This report admits no timing input, routing switch or newG/E reading.

## Problem and resulting behavior

The original exact-config `normal_init02` processes construct the shared model manager and production cache. They do not construct Simulator. The new entry preserves the exact cache/configuration and delegates normal production methods; a reached estimator-creation seam stops before fitting. It records the actual immutable position source and real operator queries when reached.

Implementation review01 found two P1 defects. Recorder writes/bookkeeping could replace the original return/error; the fix isolates those operations, marks observation unverified on any recorder failure, and retains the original call result or bare re-raise. A strict position-binding failure before operator selection lost its lane context; the fix stores its actual role/group/layer/EP/ordered-count/physical-row/graph context before restoration and leaves it distinct from an operator rejection. An existing operator rejection is retained. Stream closure and final state persistence are protected, and incomplete recording prevents coverage.

## Exact verification

Candidate checkout: `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031`, clean `cabcff41ad79be34adff4e971288e26a717f5b36`. Runtime interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6, GCC 11.3.0. Entry SHA256: `fe1d436700c8ac1e1d1783ccc8d6581bdee177b835e263d22b038e66bd807ef1`.

```bash
ulimit -Sv 31457280
env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 \
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  /data/ycfeng/tmp/d31_position_demands_20261101_01/verify_observer_p1_02.py \
  > /data/ycfeng/tmp/d31_position_demands_20261101_01/verification_p1_02.log 2>&1
```

Expected: each wrapped original executes once; successful values retain object identity; original exceptions retain identity/type/message under source,write,flush and save faults; strict position rejection retains real lane context with zero invented operator query; nested operator rejection is not overwritten; late close failure makes coverage false and status UNVERIFIED. Production signatures and syntax must match.

Actual:30/30 PASS, including25 direct fault/behavior cases, four production signatures and one observer/consumer syntax check. No model, Simulator, support or GPU was executed by this verification. The first verifier run failed on `operator_return_with_flush_failure`: the successful operator-recording path does not call flush/save. Its exact failure log is retained; the verifier was restricted to actual call sites, then passed. This did not require another observer implementation change.

Independent Codex/Kepler: design ACCEPTED; review01 IMPLEMENTATION_BLOCKED on the two findings above; review02 IMPLEMENTATION_ACCEPTED, zero remaining findings. The review is static and does not claim the later injection PASS.

## Simulator setup cache inputs — continuation

PASS for the four H20032/H20064 P/D roles at 2026-10-31T17:09:13Z. The check parses each original normal command with only a separate output directory, snapshots production hash-relevant predictor configuration and typed FFN identities, then performs the same replica-count and quantization setup as Simulator. All 34 relevant configuration parameters, quantization signatures and four FFN identities per role remain identical. cluster_num_replicas is dynamically absent before setup and becomes 1. No manager or Simulator is constructed, no model is fitted or queried, and no original cache is written.

```bash
ulimit -Sv 31457280
env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 \
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  /data/ycfeng/tmp/d31_position_demands_20261101_01/inspect_setup_inputs02.py \
  > /data/ycfeng/tmp/d31_position_demands_20261101_01/setup_inputs02.log 2>&1
```

Expected: setup does not alter those inputs; no original fit/cache mutation. Actual: four roles PASS. The initial generation01 checker assumed the replica-count field existed and failed with AttributeError before setup; its script/log are retained. Generation02 records its actual absence and makes no production change. This evidence does not assert that selected DataFrames or actual loaded model hashes match: the existing sole consumer must verify actual cache loads and Simulator initialization. Neither normal initializer was restarted.

Selected copies and their equality receipt are in `evidence/d31_position_demands_20261101_01/setup_inputs02/`, including the scripts, original failure, PASS result/log, bounded cleanup03 and phase check-progress. Cleanup03 finds0 safe candidates and deletes 0 files/0 allocated bytes in the specified new-file scope; no cloud operation, expanded scan or actual-runtime result is claimed. Static setup inspection stops at this result.

## Original-result consumer

```bash
ulimit -Sv 31457280
env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 \
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp FRONTIER_TMP_ROOT=/data/ycfeng/tmp \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1 \
  timeout 14400s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B \
  /data/ycfeng/tmp/d31_position_demands_20261101_01/consume_normal_init01.py \
  > /data/ycfeng/tmp/d31_position_demands_20261101_01/consumer01.log 2>&1
```

Working directory is the same clean candidate checkout. The sole consumer starts at2026-10-31T16:32:35.862048Z as PID119660/tool3324; both cases are WAITING_FOR_ORIGINAL. Original initializer PIDs remain 3691163/3691192, tool35284/29428. No original fit is restarted. Each successful original terminal result permits one `timeout7200s` invocation of `observe_runtime01.py <case>` using unchanged exact cache/options. The consumer binds the entry SHA before waiting.

## Evidence and limits

Durable packet: `evidence/d31_position_demands_20261101_01/`, including exact observer/before-fix/consumer/verifier sources, both reviews, command-preparation/signature receipts,30 passing checks, original constructed failure and running snapshots. `retention_receipt01.json` verifies every selected copy. Live initializer and consumer paths, rather than copied RUNNING snapshots, own the later terminal state.

Both traces remain128 requests with786432 input and131072 output tokens. Actual complete coverage requires normal Simulator initialization, full workload completion, both roles, successful actual position/operator calls, no rejected query/cache miss/recording failure, and request identity/token/metric verification. An initialization failure establishes no forward or pricing coverage; a runtime rejection retains only an actual prefix. Balanced support's19/10 missing keys, whole-frame CV exclusions,PREFILL/source96/L2 limits and the direct BF16-live11 accuracy limit remain.

The parallel bounded cleanup finds0 safe candidates and removes0 files/0 allocated bytes; receipts are retained. No GPU or cloud mutation occurred in this step. No `frontier/` code changed: the accepted77/77 fidelity and519/519 cache-name comparison are reused. G remainsw01_q2,8/14 at10%; E14/14,max5.36%,exploratory. Queue2 remains accepted,cadenceoff,collectiveB unchanged. D31.10 forbids whole-step timing tables as prediction inputs.

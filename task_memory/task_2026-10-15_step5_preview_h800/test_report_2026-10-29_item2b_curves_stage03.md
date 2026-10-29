# D31 Item2b corrected finite H200 operator stage

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Collect terminal dependency failure, zero CSV rows, exact traceback and eight RCA reads. |
| 2026-10-29 | Freeze16d83e79, verify3441 files/four CLI dry runs, and record sole new submission. |

## Preparation result (before execution)

Preparation PASS. New stage `_03` uses clean16d83e797ec6f8d6c2041f97455a94a1e8f3212e
at `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`. All3441 packaged
files match; shell/worker syntax and four actual producer CLI dry runs pass.
Source includes separately verified C (de385ec7) and the EP32 constructor
correction (16d83e79). The original failed `_02` remains immutable.

Train/held-out input JSONs are byte-identical to `_02`'s approved recipe. Scope is
DECODE TP8/DP4/EP32, source widths16 and gathered64, both routed groups and both
measurement methods:864 training and288 held-out cells per method,2304 total.
No input, timer, routing or price rule changed. See the existing
`measurement_plan_2026-10-29_item2b_curves.md` for the finite coverage limits.

Pi session45484 submitted once as `exp-1030-040958-272607` at20:09:58UTC
(October30,04:09:58HKT). Launcher3152888 remains owned by that session. Platform confirms creator i-fengyicheng,1x1 H200,non-preemptible/step_main,
8CPUs/32000Mi, pinned image and current-host NFS100.96.128.195. State is Starting
in the retained snapshot. Worker runtime identity and timing remain pending.
Requested resources:1 non-preemptible H200/step_main,1 replica,8 CPUs,
mem_gb32 (expected platform32000Mi). No other task job was operated on.

## Commands and evidence

New root `/data/ycfeng/tmp/step5_item2b_curves_20261029_03`, stage `<root>/stage`.
Cloud `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_03`.
Pinned image is f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee;
all53 native source pins use the existing routing source listing and receipts.

Build and verify run from the clean source with `PYTHONPATH=$PWD`,
`TMPDIR=/data/ycfeng/tmp`, `PYTHONDONTWRITEBYTECODE=1`, `ulimit -v31457280`.
Verification sets OMP/OpenBLAS/MKL threads1. Image environment:
`STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`.

```bash
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/step5_item2b_curves_20261029_03/build_stage.py
timeout 180s /data/ycfeng/envs/oneshot-opd-py312/bin/python -B /data/ycfeng/tmp/step5_item2b_curves_20261029_03/verify_stage.py
/data/ycfeng/codex-home/npm-global/bin/pi --offline --no-mcp --no-extensions --no-skills --no-context-files --provider custom --model gpt-6.1-sol-sys-ptu --session-dir /data/ycfeng/tmp/step5_item2b_curves_20261029_03/pi_sessions --name d31-item2b-curves-submit-1029c --print @/data/ycfeng/tmp/step5_item2b_curves_20261029_03/pi_submit_prompt.md
```

The last command's output is `pi_custom.log`; no short timeout surrounds the GPU
launcher. `ops/submission.json` records the exact job and launcher. Full dry-run
argv vectors, actual cell counts and stage identity are retained in
`evidence/d31_item2b_curves_stage03_20261029/verification.json`.

## Acceptance still pending

A job name or CLI dry run establishes no timing result. Collect this exact job's
terminal state, native/source identity and four outputs, then judge each observed
scope for positive finite duration/integral counts and CV<=5%. Train only on
admitted training rows; evaluate held-out inputs separately with actual/predicted
values, absolute/relative errors and explicit domain gaps. No new per-operator
error threshold is invented. B/cadence and D31.10 remain unchanged; final G/E
await measurement and actual coverage.

## Terminal result — 2026-10-29 20:14 UTC

FAIL for measurement. Container exit1 at20:14:09Z, platform Failed20:14:10Z,
launcher exit1 at20:14:13.317641Z. The producer completed four source-local
cells, then its gathered-expert path imported step5_cost, which initializes
the sklearn predictor package and requires fasteners. The original exception
is `ModuleNotFoundError: No module named 'fasteners'`. No CSV was persisted:
0/2304 output rows. The other three producers did not start. Four partial
traces are retained only as diagnostic artifacts; their contents do not
establish admitted operator rows.

Identity PASS: one H200/step_main/non-preemptible, creator i-fengyicheng,
current-host NFS100.96.128.195, fixed image, Python3.12.3/Torch2.13.0+cu130,
host driver570.124.06 and compatibility libcuda580.82.07. Native preflight
validated53 source pins and524 import origins. All3441 staged files still
match their original hashes. This establishes source/worker identity, not
timing validity.

Pi completed8/8 RCA reads: live/historical Events, exact incident logs, both
all-operation audits and existing DeepScan. Native traceback/container exit1
establish the failure. No positive preemption or OOM evidence was returned;
finite query coverage does not rule out every unsampled host event. Later
platform cleanup and launcher Job Stop20:14:12.667Z did not initiate the failure.
No explicit operator stop or resubmission occurred.

Exact results and traceback: `evidence/d31_item2b_curves_stage03_20261029/`.
Full raw artifacts remain at `/data/ycfeng/tmp/step5_item2b_curves_20261029_03/ops/artifacts`
and the original cloud root above. Repair the persistent offline dependency
package and exercise actual imports on the CPU host before preparing a distinct
stage. The failed stage and timing rules remain unchanged.

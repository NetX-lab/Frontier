# D31 Item 2b finite operator stage verification and submission

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Collect Failed terminal state: EP32 wrapper guard rejects before first timing row;8/8 RCA reads complete. |
| 2026-10-29 | Retain verified stage and the single Pi submission; native results remain pending. |

## Terminal collection

Native run FAIL: exact job exp-1030-033947-735249 reached Running then failed at
2026-10-29T19:51:29.358976UTC in `moe_wrapper.py:199–202`: position profiling still
requires EP16 while this reviewed command requests EP32. Container exit1/restart0;
launcher exit1 at19:51:36.497329UTC. Zero CSVs and0/2304 timing rows. All53 native
pins and worker H200 identity verified before the error; these are not timing
acceptance. Pi session21935 completed collection and exited0.

Eight exact-object RCA queries succeeded. Application traceback precedes platform
failure and launcher cleanup. No operator stop or resubmission occurred. The two
available cloud files (first worker log/config) match SHA256. See selected
`evidence/d31_item2b_curves_stage_20261029/{terminal_summary.md,rca_summary.json}`;
full local receipts remain under the original `ops/` path. The queued snapshot
below is historical. Repair the constructor on CPU, review/commit, and use a new
stage before another authorized submission. Original stage remains frozen.

## Result and scope

Stage preparation PASS: 3,441 packaged files match the manifest, shell syntax and actual
producer arguments agree, and all four producer CLI dry runs pass. Source is clean
`a0833acf0761121da358be50b0836480c6dc8576` at
`/data/ycfeng/Frontier/.worktrees/step5-d31-curves-a0833ac`.
The finite plan is `measurement_plan_2026-10-29_item2b_curves.md`.

The sole submitted job is `exp-1030-033947-735249`, created October 29 at
19:39:47 UTC (October 30, 03:39:47 HKT). At the retained checkpoint it is Pending
for insufficient GPU quota; creator `i-fengyicheng`, non-preemptible H200/step_main,
1 replica x1 GPU,8 CPUs,32000Mi. Launcher PID2612366 remains alive. The platform NFS
source is `100.96.128.195:/data/ycfeng/tmp/step5_item2b_curves_20261029_02/stage`.
No duplicate submission or stop was performed.

The four invocations are train/held-out x CUDA_EVENT/KERNEL_ONLY. Each method
contains864 training and288 held-out cells:2,304 total. Both layer groups are
present:3–87 FP8 and88–90 BF16. Inputs use DECODE TP8/DP4/EP32, widths16 per source,
gathered64, source live counts0,1,8–16 and contexts6160/6161. No attention, linear,
collective or serving run is included. This is limited operator measurement,
not canonical coverage. Actual native timings, CV, paired counts, empty scopes,
held-out accuracy, GPU identity on the worker and terminal success are PENDING.

## Commands, environment and evidence

Stage root: `/data/ycfeng/tmp/step5_item2b_curves_20261029_02`.
Cloud output: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_02`.
Image: `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`.
The existing routing source listing, installed receipt and derivation manifest are
bound in `profile_plan.json`; all53 serving source pins are required.

Build script: `<stage root>/build_stage.py`. Verification script:
`<stage root>/verify_stage.py`. These compose existing `describe_p0_profiles`,
`describe_job` and `stage_package` APIs. No staging API was changed.
Build uses `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`
(Python3.10.6); actual CLI verification uses
`/data/ycfeng/envs/oneshot-opd-py312/bin/python` (Python3.12).
Both use `ulimit -v 31457280`, bounded timeout and `/data/ycfeng/tmp` for temporary
files. Full four-command argv vectors are retained in `evidence/d31_item2b_curves_stage_20261029/verification.json`.
The package itself remains frozen; do not rerun the build against its directory.

Pi prompt: `<stage root>/pi_submit_prompt.md`. Existing execution:

```bash
/data/ycfeng/codex-home/npm-global/bin/pi \
  --offline --no-mcp --no-extensions --no-skills --no-context-files \
  --provider custom --model gpt-6.1-sol-sys-ptu \
  --session-dir /data/ycfeng/tmp/step5_item2b_curves_20261029_02/pi_sessions \
  --name d31-item2b-curves-submit-1029b --print \
  @/data/ycfeng/tmp/step5_item2b_curves_20261029_02/pi_submit_prompt.md \
  > /data/ycfeng/tmp/step5_item2b_curves_20261029_02/pi_custom.log 2>&1
```

Existing tool session21935 owns this execution. Read `ops/submission.json`,
`ops/status_latest.json`, `ops/launcher.log` and the Pi session before any action.
`submission_count=1`; keep this launcher alive through queuing and execution.
Selected evidence: `evidence/d31_item2b_curves_stage_20261029/`.

## Preserved failures and recovery

| Attempt | Observation | Disposition |
| --- | --- | --- |
| Stage `_01` build with Python3.12 | Installed `verl/tests` shadows repo `tests.integration` | No stage or GPU job; build `_02` with the existing runtime Python3.10 |
| `_02` first verify with Python3.10 | Bundled offline pandas extensions require Python3.12 | Original failure retained under `py310_verify_failure/`; actual four CLI dry runs PASS with Python3.12 |
| Initial Pi openai provider | OAuth `invalid_grant` before any GPU operation | Retain `pi.log`; no credential edits; existing custom provider reports ready and performs the one submission |

These are host/tool environment failures, not measured operator failures. None
justifies re-running the completed runtime regression or77-case baseline.

## Pending admission

The original job is fully collected and has no usable timing rows. A fresh corrected stage is required before new measurement. Verify native
identity/scope, repeated samples and CV<=5%, paired kernel counts, empty launch
partitions, and held-out duration/count error. Report actual/predicted values and
absolute/relative errors; a zero actual value has undefined relative error.
Coverage gaps remain explicit. Do not switch routing, alter B pricing, or claim
new G/E accuracy from package success. D31.10 remains mandatory.

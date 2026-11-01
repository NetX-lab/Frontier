# H20064 PREFILL CUDA_EVENT package preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Build failed on the initialized optional submodule; retain original failure, stop before verification, and archive the bounded investigation and checkpoint. |
| 2026-11-01 | Start CPU-only build and verification task D31.11a-package-h20064-01 using the existing stager and verifier. |

## Scope and state

Task: `D31.11a-package-h20064-01`. State: **BUILD FAILED; VERIFICATION BLOCKED**. This is package preparation only, not numerical admission or actual GPU acceptance. No GPU, StepMind authentication/query/submission, cloud access, SSH or network operations were performed. No new wrappers, source edits, commits, delegation or parent progress edits were made.

Source: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify` at `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, expected to match all 21 owned hashes of main `083f1ac1ad0fc629a077234641f3ae2344bab504`. Existing source gates are recorded in `clean_acceptance02/promotion_receipt.json`; they are not rerun by this package task.

## Environment and commands

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`.

```bash
REPO=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
ROOT=/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
INPUT64=/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20064_prefill_cuda_event_source_followup_20261031_01/stage/profile_artifacts
PUB=/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication
DEP=/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site
ulimit -Sv 31457280
export PYTHONPATH="$REPO" TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
timeout 240s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py build --case h200_64 --role PREFILL --methods cuda_event --train-inputs "$INPUT64/moe_inputs_train.json" --heldout-inputs "$INPUT64/moe_inputs_heldout.json" --profile-plan "$REPO/frontier/profiling/step5/h200_profile_plan.json" --image-publication "$PUB" --dependency-site "$DEP" --run-id item2b_h20064_prefill_device_activity_20261101_01 --output-dir "$ROOT/h200_64"
timeout 300s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py verify --stage "$ROOT/h200_64/stage" --output-dir "$ROOT/h200_64_verification"
```

Acceptance: pristine pinned source; byte-identical original train/heldout splits and gathered width 6131, EP32; 72 train and 144 heldout cells; two actual producer CPU dry runs; unchanged 53 native pins; one non-preemptible H200 on `step_main`, existing timeout and personal cloud paths; complete device six-statistic and receipt producer code; no archived measurements or diagnostic prices reused.

All build/preflight stdout and stderr were appended directly to this regular local record file below. This avoided pre-creating either output directory, which the existing stager/verifier require to be absent. The bounded post-failure inspection used `timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B -`, with its inline local inspection reading Git identities, copied inputs, native pins and producer code; stdout/stderr are in the regular file `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01/h200_64/inspection.log`, and its exact observed results are in `build_failure_receipt.json` beside it. Verification and producer dry runs were not executed because the manifest was never created.

## Preflight and build raw log

```text
PREFLIGHT_START=2026-11-01T09:01:31Z
{
  "status": "PASS",
  "source_commit": "604385e0447c5d8bbe177ca941439f8b5b8b9a93",
  "git_status_porcelain": "",
  "owned_source_hashes_equal_main": 21,
  "python_executable": "/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python",
  "python": "3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]",
  "platform": "Linux-5.10.25-nvidia-gpu-x86_64-with-glibc2.35",
  "environment": {
    "PYTHONPATH": "/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify",
    "TMPDIR": "/data/ycfeng/tmp",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "STEP5_POSITION_CYCLIC_IMAGE": "hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee"
  },
  "inputs": {
    "train": {
      "sha256": "1ae4e4ac44650bf41049b7daca9bbf38f1c22723af8875a67373ba4663cf2370",
      "input_count": 1,
      "input_ids": [
        "h200_64_prefill_00000"
      ],
      "gathered_widths": [
        6131
      ]
    },
    "heldout": {
      "sha256": "096816f45a26bc0f1f1dae9d594a1d0d133092281c1dd58a7d7b309c01acf448",
      "input_count": 2,
      "input_ids": [
        "h200_64_prefill_00004_heldout_original",
        "h200_64_prefill_00004_heldout_source_order"
      ],
      "gathered_widths": [
        6131
      ]
    }
  },
  "fresh_owned_destinations": true
}
PREFLIGHT_EXIT=0
BUILD_START=2026-11-01T09:01:31Z
WARNING 17:01:32 model_architectures.py:1404] Experimental model architecture profile selected: step5 (name=stepfun-ai/Step-5-Preview, _model_name=stepfun-ai/Step-5-Preview, model_type=step5, model_arch=generic). Runtime limitations: Step attention timing and complete request execution remain unqualified; PD summary/tail transfer and graph replay remain unqualified; MTP and multimodal execution are unsupported
fatal: path 'frontier/cc_backend/backends/collective-sim/.gitignore' exists on disk, but not in '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
Traceback (most recent call last):
  File "/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/tests/integration/step5_pd/moe_curve_stage.py", line 233, in <module>
    main()
  File "/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/tests/integration/step5_pd/moe_curve_stage.py", line 228, in main
    result = build_stage(args) if args.command == "build" else verify_stage(args)
  File "/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/tests/integration/step5_pd/moe_curve_stage.py", line 124, in build_stage
    result = stage_package(stage, manifest, repo_root=REPO_ROOT, dependency_site=args.dependency_site,
  File "/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/frontier/profiling/common/step5_job.py", line 95, in stage_package
    committed = subprocess.check_output(["git", "show", f"{source['commit']}:{relative}"], cwd=source["repository"])
  File "/data/ycfeng/envs/frontier-runtime-base-py310-d29-20261025/lib/python3.10/subprocess.py", line 420, in check_output
    return run(*popenargs, stdout=PIPE, timeout=timeout, check=True,
  File "/data/ycfeng/envs/frontier-runtime-base-py310-d29-20261025/lib/python3.10/subprocess.py", line 524, in run
    raise CalledProcessError(retcode, process.args,
subprocess.CalledProcessError: Command '['git', 'show', '604385e0447c5d8bbe177ca941439f8b5b8b9a93:frontier/cc_backend/backends/collective-sim/.gitignore']' returned non-zero exit status 128.
BUILD_END=2026-11-01T09:01:34Z
BUILD_EXIT=1
```

## Result and evidence

- Preflight: **PASS**, exit 0. All 21 owned source SHA256 values match accepted source604 and committed main083. Source remained pristine after failure. The original train/heldout SHA256 values match the old package manifest and the copied bytes; one train input and two heldout inputs have disjoint IDs and unchanged gathered width6131/DP4/EP32.
- Build: **FAIL**, exit1, `2026-11-01T09:01:31Z`–`09:01:34Z`. The existing stager copies initialized `collective-sim` files at `frontier/profiling/common/step5_job.py:54`, then reads each copied path through the parent commit at line95. The parent tree stores only gitlink `3dac53c544e546574cb6e8078cd14053d0916113`; `collective-sim/.gitignore` is a child-repository file, so `git show` exits128. The submodule itself is at the exact recorded gitlink and is not dirty; this is not a source-hash mismatch.
- Partial payload: `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01/h200_64/stage`, 8,170 files including438 copied optional-submodule files. **No `manifest.json` exists; manifest SHA256 is unavailable. This directory is not a verified or submittable package.** Retain it as failure evidence; no deletion or retry was attempted.
- Verification: **BLOCKED**, not run; actual producer dry runs **0/2**, and `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01/h200_64_verification` was not created. Expected cells remain72 train +144 heldout, but no dry-run cell count is accepted.
- Copied53 native source pins and the native receipt/derivation bytes are unchanged. The selected plan still requests one H200, `step_main`, non-preemptible, timeout14400s. Launcher descriptions retain personal cloud placement; cloud-destination existence was not queried. Submission files were copied/generated only, never executed or sourced.
- Copied producer code contains all six device-activity statistics and `moe.device_activity.v1` receipt production at `frontier/profiling/moe/moe_wrapper.py:363–400,1085–1087`, plus the existing parser `frontier/profiling/step5/device_activity.py`. Presence and byte identity were checked, not real device execution or receipt quality.
- No old CSV/archive/diagnostic measurement values were reused. Historical packages were read only for the explicitly requested original input files and input provenance hashes.

| Artifact | SHA256 |
| --- | --- |
| Original/copied `moe_inputs_train.json` | `1ae4e4ac44650bf41049b7daca9bbf38f1c22723af8875a67373ba4663cf2370` |
| Original/copied `moe_inputs_heldout.json` | `096816f45a26bc0f1f1dae9d594a1d0d133092281c1dd58a7d7b309c01acf448` |
| Copied `installed_source_pins.txt` | `22631c8a194b5f4e91442f82234b8d0ae7a5615eebf6013e9879a012576682a4` |
| Copied `native_installed_sources.json` | `b99bc33b7e17f1256e970a93be5698544a2b52c11ab0683029b2c75e18f87a09` |
| Copied `derivation_manifest.json` | `561c5a87518cd22b02e8ee47ec396860ad0af84548921874c8f3557e170c32ec` |
| Copied `moe_wrapper.py` | `73617eb68f610df09fd6017194676e0f5c0ebb626770973ff5a1b57b34a98893` |
| Copied `device_activity.py` | `93270ff13b3e940181c5d0ac6281913c0768c76aac19f87d1e3daaab8270ff19` |
| Copied generated `profile_plan.json` | `fcab867c76fb497d972a8158575c9200f2cbadadea1bb0c1c5dff600854c04cb` |

## Validation limits and unresolved prerequisite

The source/input/native-artifact checks passed, but the package is incomplete. CPU preparation acceptance, actual GPU execution, 20 paired samples, kernel-plus-copy association, actual device receipts, timing admission, heldout accuracy, position coverage and numerical acceptance are all unverified. GPU/platform operations are0.

Primary action required: provide a source layout compatible with the unchanged stager, preferably a clean worktree at the same accepted commit with the optional `collective-sim` submodule uninitialized, or explicitly authorize a different remedy. No source/core/submodule changes or validation bypass are authorized in this subtask. The current partial destination already exists, so the original build command cannot be retried without an authorized fresh destination or cleanup. Independent H20032 work remains with its assigned owner.

This same record is copied byte-for-byte into `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/gpu_preparation_h20064_01.md`, an ignored local task-memory path.

## 1. 规划完成情况

**汇总：** PASS3｜BLOCKED/FAILED2｜TODO0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Source、环境和原始输入检查 | PASS | Preflight exit0，21 hashes一致，原始 split未变 |
| 既有 stager完整构建 | FAILED | Build exit1，submodule path无法从父commit读取 |
| 既有 verifier及两个producer dry runs | BLOCKED | 无manifest，dry runs0/2 |
| 失败原因及授权边界确认 | PASS | 仅做本地只读检查，未改source或绕过校验 |
| 证据记录和本地副本 | PASS | 本记录及own failure receipt保留 |

## 2. 偏离检测

**结论：** 未偏移，遇到已定位的构建阻塞。
**检测窗口：** 本子任务启动至本次构建失败归档｜**当前前沿：** Primary处理source layout，之后重新构建和verify。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 未修改任何stager或工具 |
| D2 细节反复重试 | CLEAR | 一次构建失败后停止，没有盲目重试 |
| D3 支线问题修补 | CLEAR | 只定位直接阻塞package的错误 |
| D4 可并行任务停滞 | CLEAR | H20032属于独立owner，本任务未干预 |
| D5 超范围镀金 | CLEAR | 无新增wrapper、core edit或功能 |
| D6 分析空转 | CLEAR | 一次有界检查确认gitlink原因并交还Primary |
| D7 路线违背 | CLEAR | Source gate后执行原命令，GPU/platform操作0 |

**文档检查：** S1–S6未发现本slice的明确规划缺陷；既有stager和初始化submodule不兼容属于实测执行阻塞，修复权限在Primary。
**归因：** 无。

## 3. 纠正建议

**分支：** A：保留spec和验收标准，不放松source校验。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Primary确认兼容的同commit source layout及新的输出目录 → 完成标志：不改core、不绕过校验，stage可完整冻结。
2. 执行既有build和verify → 完成标志：manifest存在且两个dry runs分别72/144 cells PASS；仍不等于GPU验收。
3. 并行：H20032由原owner继续，遇到同类问题时共享此证据。

## 4. 最值得关注的 3 点

1. Pristine parent repo也可以含初始化submodule；既有stager当前无法校验这类payload。
2. 没有manifest且dry runs0/2，不能称为完整或验证通过的package。
3. 需要Primary解决source layout和fresh destination权限，本子任务不自行扩权。

# H20064 PREFILL CUDA_EVENT package preparation02

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Complete full552-file committed-source check and7732-file frozen-payload verification; two actual producer dry runs PASS72/144. Record manifest, provenance, budget and unchanged admission limits. |
| 2026-11-01 | Execute the authorized same-commit uninitialized-gitlink layout recovery using unchanged build and verification commands; preserve original01 evidence. |

## Task and acceptance

Task ID: `D31.11a-package-h20064-02` (continuation of `D31.11a-package-h20064-01`). State: **CPU PACKAGE PREPARATION PASS**. This is not numerical or actual GPU admission. No GPU/StepMind/auth/query/submission/cloud/SSH/network operations, source/stager/validation edits, wrappers, commits, delegation or parent progress edits were performed.

The authorized layout recovery is described in `gpu_layout_diagnosis01.md`. Use clean `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package` at exact604 with the optional collective submodule uninitialized. Existing verification worktree and original01 failure evidence remain untouched. Package acceptance requires unchanged complete source checks, two actual producer dry runs72/144 PASS, exact original width6131/EP32 train/heldout inputs and53 native pins, full manifest, one H200 on non-preemptible `step_main` with existing timeout14400s. Producer dry runs must succeed without the optional collective package; no fallback or validation bypass is permitted.

## Exact build and verify commands

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package`.

```bash
REPO=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package
ROOT=/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
INPUT64=/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20064_prefill_cuda_event_source_followup_20261031_01/stage/profile_artifacts
PUB=/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication
DEP=/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site
ulimit -Sv 31457280
export PYTHONPATH="$REPO" TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
timeout 240s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py build --case h200_64 --role PREFILL --methods cuda_event --train-inputs "$INPUT64/moe_inputs_train.json" --heldout-inputs "$INPUT64/moe_inputs_heldout.json" --profile-plan "$REPO/frontier/profiling/step5/h200_profile_plan.json" --image-publication "$PUB" --dependency-site "$DEP" --run-id item2b_h20064_prefill_device_activity_20261101_02 --output-dir "$ROOT/h200_64"
timeout 300s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py verify --stage "$ROOT/h200_64/stage" --output-dir "$ROOT/h200_64_verification"
```

Build/preflight stdout and stderr are appended to this regular local record file, avoiding pre-creation of either output directory. Verify stdout/stderr and post-run inspections use regular local files in the completed build directory. The existing verifier retains each actual producer dry-run log outside the immutable stage. The local interpreter is Python3.10.6; its CPU dependencies support dry runs, while copied `offline_site` is the unchanged worker Python3.12 dependency site.

## Initial Git identity raw log

Command: `git rev-parse HEAD`, `git status --porcelain=v1`, and `git ls-tree HEAD frontier/cc_backend/backends/collective-sim`, with all stdout/stderr appended to this file.

```text
604385e0447c5d8bbe177ca941439f8b5b8b9a93
160000 commit 3dac53c544e546574cb6e8078cd14053d0916113	frontier/cc_backend/backends/collective-sim
```

## Preflight and build raw log

```text
PREFLIGHT_START=2026-11-01T09:10:00Z
{
  "status": "PASS",
  "source_commit": "604385e0447c5d8bbe177ca941439f8b5b8b9a93",
  "git_status_porcelain": "",
  "owned_source_hashes_equal_main": 21,
  "optional_submodule_uninitialized": true,
  "python_executable": "/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python",
  "python": "3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]",
  "platform": "Linux-5.10.25-nvidia-gpu-x86_64-with-glibc2.35",
  "environment": {
    "PYTHONPATH": "/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package",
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
BUILD_START=2026-11-01T09:10:00Z
WARNING 17:10:00 model_architectures.py:1404] Experimental model architecture profile selected: step5 (name=stepfun-ai/Step-5-Preview, _model_name=stepfun-ai/Step-5-Preview, model_type=step5, model_arch=generic). Runtime limitations: Step attention timing and complete request execution remain unqualified; PD summary/tail transfer and graph replay remain unqualified; MTP and multimodal execution are unsupported
{
  "stage": "/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64/stage",
  "source": {
    "repository": "/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package",
    "commit": "604385e0447c5d8bbe177ca941439f8b5b8b9a93"
  },
  "gpus": 1,
  "files": 7732,
  "commands": 2,
  "expected_cells": {
    "train": 72,
    "heldout": 144
  },
  "admitted": false,
  "platform_operations": 0
}
BUILD_END=2026-11-01T09:10:05Z
BUILD_EXIT=0
```

## Build, verification and acceptance results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Clean source before/after | Exact604;21 accepted owned hashes; stock uninitialized gitlink | `604385e0447c5d8bbe177ca941439f8b5b8b9a93`;21/21; empty optional submodule directory and exactgitlink3dac53c5 | PASS |
| Existing build | Full unchanged committed-source check; two producer commands | Exit0;552 staged code/config files checked against commit; two commands | PASS |
| Existing verify | Exact payload membership, all hashes, native workload checks, syntax/resources and actual CPU dry runs | Exit0;7732 hashed payload files,7733 total including manifest | PASS |
| Train dry run | 72 cells; original one-input split; width6131/EP32/TP1 | Actual producer `train_cuda_event`: PASS72; exit0 | PASS |
| Heldout dry run | 144 cells; original two-input split; width6131/EP32/TP1 | Actual producer `heldout_cuda_event`: PASS144; exit0 | PASS |
| Original inputs | Byte-identical original files and disjoint split IDs | Both original SHA256 and staged bytes match; IDs/frames unchanged | PASS |
| Native pins/image | Same53 serving pins, receipt, derivation and pinned image | All53 and three original artifact files unchanged; image unchanged | PASS |
| Device producer code | Complete six statistics plus device receipt/parser source | Existing source contains min/max/mean/median/std/count and `moe.device_activity.v1`; bytes unchanged | PASS (source only) |
| Resources/mounts | OneH200, non-preemptible step_main, existing timeout and personal paths | 1H200,8CPU,32GB, non-preemptible,14400s; exact localstage + cloud volume descriptors | PASS (description only) |

Times are UTC. Preflight started `2026-11-01T09:10:00Z` and exited0. Build ran `09:10:00Z`–`09:10:05Z`, exit0, approximately5s. Verify ran `09:10:24Z`–`09:10:28Z`, exit0, approximately4s. Producer exit0 and72/144 cells are established by the unchanged verifier's return-code and result checks. No extra producer run was performed.

Package stage: `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64/stage`.

Manifest SHA256: **`bd1720ec5e634a263e0f94a2d525237bf15cab6b33879bd903e4eef7eeb1cc65`**.

Payload:7732 hashed files,7733 total stage files,249374893 payload bytes. Top-level breakdown: `frontier`510, `data`38, `tests`4, `offline_site`7172, `profile_artifacts`6, plus `submit.sh` and `submit_with_env.sh`. The552 code/config files passed the unchanged stager's committed-source validation and remained byte-identical to the source worktree after verification. The optional collective gitlink has no copied leaf files; the two real planning CLI runs succeeded without that package. This proves the CPU planning/import path does not require it, not that a real CUDA workload has run.

### Retained verification and inspection files

- `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64/verify.log`: complete verify stdout/stderr and start/end/exit.
- `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64_verification/verification.json`: existing verifier result, complete exact producer commands and PASS cells. SHA256 `28e8216969a5921d631639531a401738e3ee6f0b27fdb2c94757ae821a00a092`.
- `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64_verification/train_cuda_event.log` and `heldout_cuda_event.log`: actual producer stdout/stderr.
- `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64/acceptance_receipt.json`: exact source, provenance, counts, budget and observed checks.
- `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64/acceptance_inspection02.log`: successful bounded acceptance inspection stdout/stderr.
- `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64/acceptance_inspection.log`: preserved first auxiliary-inspection error, `KeyError: 'role'`. Inspection incorrectly assumed a manifest key; reading the actual schema showed `measurement_role`, and the inspection was corrected. Build/verifier/source/manifest were not changed or rerun, and no fallback/guard was added. This resolved local inspection error does not invalidate the existing verifier PASS.

Both acceptance inspections used the same Python3.10.6 environment and `timeout 60s "$PY" -u -B -` with an inline, local-only artifact inspection; all stdout/stderr were redirected to the regular log files above. Their retained logs/receipt record the exact observations. No reusable script or wrapper was introduced.

### Actual producer commands

These commands were executed by the existing verifier with cwd set to the frozen stage, `PYTHONPATH` set to that stage, `PYTHONDONTWRITEBYTECODE=1`, `VLLM_TARGET_DEVICE=cpu`, `TMPDIR=/data/ycfeng/tmp`, and single-thread BLAS/OMP. Each has the existing subprocess timeout60s. The output paths below were CLI descriptors only; dry runs did not read or write the cloud volume.

```bash
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m frontier.profiling.moe.main --disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview --num_tensor_parallel_workers 1 --expert_parallel_sizes 32 --num_tokens_list 6131 --max_tokens 6131 --precision BF16 --profile_method cuda_event --device h200 --load_distributions balanced --num_samples_per_distribution 1 --routing_runtime_path position_cyclic --output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20064_prefill_device_activity_20261101_02/train/moe --yes --source_revision 604385e0447c5d8bbe177ca941439f8b5b8b9a93 --model_config_revision 604385e0447c5d8bbe177ca941439f8b5b8b9a93 --routing_input_file profile_artifacts/moe_inputs_train.json --dry_run
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m frontier.profiling.moe.main --disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview --num_tensor_parallel_workers 1 --expert_parallel_sizes 32 --num_tokens_list 6131 --max_tokens 6131 --precision BF16 --profile_method cuda_event --device h200 --load_distributions balanced --num_samples_per_distribution 1 --routing_runtime_path position_cyclic --output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20064_prefill_device_activity_20261101_02/heldout/moe --yes --source_revision 604385e0447c5d8bbe177ca941439f8b5b8b9a93 --model_config_revision 604385e0447c5d8bbe177ca941439f8b5b8b9a93 --routing_input_file profile_artifacts/moe_inputs_heldout.json --dry_run
```

## Provenance

Original input root is unchanged: `/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20064_prefill_cuda_event_source_followup_20261031_01/stage/profile_artifacts`. These are the explicitly authorized original input bytes; no previous timing CSVs, archives, same-pass diagnostic prices or old measurement results were reused.

| Staged artifact | SHA256 |
| --- | --- |
| `moe_inputs_train.json` | `1ae4e4ac44650bf41049b7daca9bbf38f1c22723af8875a67373ba4663cf2370` |
| `moe_inputs_heldout.json` | `096816f45a26bc0f1f1dae9d594a1d0d133092281c1dd58a7d7b309c01acf448` |
| `installed_source_pins.txt` | `22631c8a194b5f4e91442f82234b8d0ae7a5615eebf6013e9879a012576682a4` |
| `native_installed_sources.json` | `b99bc33b7e17f1256e970a93be5698544a2b52c11ab0683029b2c75e18f87a09` |
| `derivation_manifest.json` | `561c5a87518cd22b02e8ee47ec396860ad0af84548921874c8f3557e170c32ec` |

Train ID: `h200_64_prefill_00000`. Heldout IDs: `h200_64_prefill_00004_heldout_original`, `h200_64_prefill_00004_heldout_source_order`. IDs are disjoint, gathered width6131 and all four source frames are unchanged. Selected topology remains attentionTP8/DP4, expertEP32, pipelinePP1; the isolated operator producer uses TP1 on one actual GPU as in the existing plan.

## Budget and validation limits

- Local limit: `ulimit -Sv 31457280` (30GiB virtual-memory cap), CPU-only Python3.10.6, BLAS/OMP1. No GPU was allocated or consumed by this task.
- Future job descriptor: oneH200, `step_main`, non-preemptible,8CPUs/32GB, timeout14400s from the unchanged plan. This is a4-hour per-job timeout ceiling, not observed runtime or expected cost. Image remains the exact pinned `f037d958...` digest shown in the command environment and acceptance receipt.
- Source mount: `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_64/stage`; cloud mount descriptor: `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`; future output confined to `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20064_prefill_device_activity_20261101_02`.
- Credentials are described through the existing `/data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh`, never read or sourced here. No submission wrapper was executed. Personal creator/auth/quota, cloud destination existence and live mounts remain Primary-owned checks.
- CPU dry runs use current local dependencies, not the staged Python3.12 `offline_site`. Actual worker Python3.12 imports, native CUDA execution,20 paired samples, trace/kernel-plus-copy association, real six-statistic receipts, timing/heldout admission, position coverage, routing changes and clean G/E acceptance remain unverified. `admitted=false`, `native_timing_verified=false`, platform operations0.

**Unresolved package issues: none.** Next action belongs to Primary: perform its separately authorized live preparation/submission checks. This record is copied identically into the ignored path `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/gpu_preparation_h20064_02.md`.

## 1. 规划完成情况

**汇总：** PASS5｜BLOCKED/FAILED/SKIPPED0｜TODO0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 同commit layout及原始provenance检查 | PASS | Pristine604，21/21，stock uninitialized gitlink |
| 原有build完整冻结 | PASS | Exit0，552 code/config checks，manifest完整 |
| 原有verify和两个真实producer dry runs | PASS | Exit0，7732 payload hashes，72/144 cells |
| 输入/native pins/资源及source复核 | PASS | Exact splits/53 pins/1H200/14400s不变 |
| 记录及相同ignored本地副本 | PASS | 本记录及acceptance receipt/logs保留 |

## 2. 偏离检测

**结论：** 未偏移，02 package准备完成。
**检测窗口：** Primary授权layout恢复至02归档｜**当前前沿：** 本slice完成，live platform工作归Primary。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 原stager/verifier无改动；检查停止于package验收 |
| D2 细节反复重试 | CLEAR | 依据预先记录的gitlink假设恢复，build/verify各一次成功 |
| D3 支线问题修补 | CLEAR | 无非package工作；辅助inspection只纠正已有schema键 |
| D4 可并行任务停滞 | CLEAR | H20032独立owner，本任务不占用GPU或其文件 |
| D5 超范围镀金 | CLEAR | 无wrapper/core/validation edits |
| D6 分析空转 | CLEAR | 检查产出manifest及receipt，验收完成后停止 |
| D7 路线违背 | CLEAR | 原命令仅改变REPO/ROOT/run-id；platform操作0 |

**文档检查：** S1–S6未发现本slice的明确规划缺陷；旧01作为失败历史保留，新02记录当前完成状态。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec与验收标准不变。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Primary合并两个package准备结果 → 完成标志：每包对应fresh manifest及两个dry runs PASS。
2. Primary执行授权的live前置检查与后续native运行 → 完成标志：满足真实GPU/receipt/数值验收；本CPU结果不得替代。

## 4. 最值得关注的 3 点

1. 原stager在同commit uninitialized-gitlink layout上通过，未放松hash或改source。
2. 两个实际纯MoE规划CLI成功，72/144 cells，原inputs和53pins不变。
3. Package准备PASS不等于native worker或数值验收，GPU/platform操作仍为0。

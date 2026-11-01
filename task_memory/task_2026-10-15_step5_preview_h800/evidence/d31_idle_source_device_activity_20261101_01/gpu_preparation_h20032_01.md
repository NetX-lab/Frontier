# D31.11a H20032 package preparation — blocked

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Run the existing CPU-only build once; retain the initialized-submodule source-check failure, partial payload audit and zero-dry-run limitation. |

## Outcome and scope

Task ID: `D31.11a-package-h20032-01`.

**BUILD FAILED; PACKAGE NOT VERIFIED OR SUBMITTABLE.** The existing stager copied the initialized `collective-sim` submodule, then tried to read its files from the parent repository commit. Build exited 1 before `stage/manifest.json` was written. Verify was not run, and no producer dry runs occurred. Do not submit either staged launcher from this partial package.

Only `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01/h200_32` and this report were written. The sibling H20064 package was neither inspected nor changed. No source, wrapper, core, parent progress, Git index or commit edits occurred. GPU, authentication, platform query/submission, cloud, SSH and network operations: **0**. Cloud paths and launchers were only described by the existing stager, never invoked or accessed.

## Environment and exact invocation

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`.

Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, `3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]`. This is the existing environment; no dependency installation or conda changes occurred.

```bash
REPO=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
ROOT=/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
INPUT=/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_cuda_event/stage/profile_artifacts
PUB=/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication
DEP=/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site
ulimit -Sv 31457280
export PYTHONPATH="$REPO" TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
timeout 240s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py build \
  --case h200_32 --role PREFILL --methods cuda_event \
  --train-inputs "$INPUT/moe_inputs_train.json" \
  --heldout-inputs "$INPUT/moe_inputs_heldout.json" \
  --profile-plan "$REPO/frontier/profiling/step5/h200_profile_plan.json" \
  --image-publication "$PUB" --dependency-site "$DEP" \
  --run-id item2b_h20032_prefill_device_activity_20261101_01 \
  --output-dir "$ROOT/h200_32"
```

The command ran through inline local subprocess orchestration, not a new wrapper file. Its stdout/stderr were regular local temporary files under `ROOT`, then copied into `h200_32/logs/build.stdout.log` and `build.stderr.log`. This accommodated the existing build's requirement that its output directory not exist before invocation. Resource limit observed: soft address-space limit `32212254720` bytes (30 GiB), hard limit unlimited. Source-check Git subprocess outputs were also directed to regular local files.

| Operation | Start UTC | End UTC | Seconds | Actual exit |
| --- | --- | --- | --- | --- |
| Existing build | 2026-11-01T09:01:09.111901+00:00 | 2026-11-01T09:01:11.797621+00:00 | 2.6857124068774283 | 1 / FAIL |
| Partial-payload audit | completed 2026-11-01T09:02:06.438776+00:00 | same recorded completion | not separately timed | 0 / PASS for explicitly listed partial checks only |
| Existing verify | NOT RUN | NOT RUN | — | SKIPPED: no manifest |

The pending, **unexecuted** verifier command is:

```bash
timeout 300s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py verify \
  --stage "$ROOT/h200_32/stage" --output-dir "$ROOT/h200_32_verification"
```

Machine-readable exact build argv, environment, timestamps and exit: `h200_32/execution_receipt.json`. The later audit used only local stdlib reads/hash assertions and Git `rev-parse HEAD`, `status --porcelain`, `ls-tree` and the minimized `git show` below; stdout/stderr are `h200_32/logs/partial_payload_audit.{stdout,stderr}.log`. No audit script or test infrastructure was added to the repository.

## Source acceptance and failure diagnosis

- Source HEAD before and after: `604385e0447c5d8bbe177ca941439f8b5b8b9a93`; `git status --porcelain` empty before and after.
- All **21** owned source files match the recorded SHA256 and the committed blobs at main `083f1ac1ad0fc629a077234641f3ae2344bab504`.
- Authoritative source manifest: `clean_acceptance02/source_manifest01.json`, SHA256 `d71088d9f655f432b80c88a65f8e5ed301bc30c7d6c7b97055eb4fe8237b8dcc`.
- Existing source gate receipt is `clean_acceptance02/promotion_receipt.json`: 345 PASS / 36 SKIP, clean 77/77 identical fidelity, 519/519 cache inventory equality, comparator exit 0, no provenance findings. These checks were **not rerun** during package preparation.

Observed failure in `logs/build.stderr.log`:

```text
fatal: path 'frontier/cc_backend/backends/collective-sim/.gitignore' exists on disk, but not in '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
subprocess.CalledProcessError: Command '['git', 'show', '604385e0447c5d8bbe177ca941439f8b5b8b9a93:frontier/cc_backend/backends/collective-sim/.gitignore']' returned non-zero exit status 128.
```

Relevant existing code: `frontier/profiling/common/step5_job.py:54–55` copies all `frontier` files, excluding `.git` but not initialized submodule contents; `:90–97` subsequently checks each copied source against the parent commit. The parent tree instead records a Gitlink:

```text
160000 commit 3dac53c544e546574cb6e8078cd14053d0916113 frontier/cc_backend/backends/collective-sim
```

The partial staged `.gitignore` equals its source bytes. The minimized local probe reproduced the exact failure with exit 128:

```bash
git show 604385e0447c5d8bbe177ca941439f8b5b8b9a93:frontier/cc_backend/backends/collective-sim/.gitignore
```

This is a source-layout incompatibility in the existing stager, not an input, Python or GPU failure. No retry, submodule deletion/deinitialization, source-layout substitution, stager change or fallback was attempted. The primary must authorize and own a compatible local source-layout correction, for example a clean same-commit checkout with the optional submodule uninitialized, then provide fresh output roots for the unchanged build/verify. The partial failed directory is retained unchanged as evidence.

## Partial contents and acceptance checks

Partial payload: `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01/h200_32/stage`, **8170 files**, including `frontier`, model configs, the canonical workload, replay/worker/submission sources, offline dependencies, original inputs and native image receipts. The count is an inventory observation, not a successful hash-manifest verification. `profile_plan.json`, generated launcher descriptions and the copied native sources do not make this a complete package.

| Required check | Observed result | Verdict / limit |
| --- | --- | --- |
| Clean source pin604 and exact main083 blobs | HEAD unchanged, pristine; 21/21 hashes match | PASS |
| Original train split | 1 input, 2 source frames, width6129; bytes unchanged | PASS |
| Original heldout split | 2 inputs, 2 frames each, width6129; disjoint IDs; bytes unchanged | PASS |
| EP16 | Existing selected profile topology unchanged | PASS, static |
| 36 train + 72 heldout cells | Expected from existing input/plan; zero actual dry runs | NOT VERIFIED |
| Two actual producer dry runs | 0 executed | SKIPPED / package incomplete |
| 53 native-source pins | Staged listing and full receipt agree; publication files byte-identical | PASS, copied receipt only |
| One H200, step_main, non-preemptible, original timeout | Existing builder describes gpus1; selected plan is H200/step_main/false/14400 seconds | STATIC ONLY; no verified manifest |
| Personal cloud path | Only the existing descriptor for `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_prefill_device_activity_20261101_01` was composed | No cloud access; no destination-absence check |
| Device six-stat and receipt producer | Copied `moe_wrapper.py` equals verified source; min/max/mean/median/std/count and `device_activity_receipt` code present | PASS, source only; no real samples |
| Old diagnostic/archive measurements | No measurements restored, read, merged or reused as package data | PASS for actions performed |
| Frozen manifest and complete verifier | `stage/manifest.json` absent; verification output directory absent | FAIL / SKIPPED |

SHA256 identities:

| Artifact | SHA256 |
| --- | --- |
| Original and staged `moe_inputs_train.json` | `2396ccb60ea785dd5c211007f374febeadea304b6495936ae7a4e05436320ce2` |
| Original and staged `moe_inputs_heldout.json` | `89d1cdf36780c1a6144a7a22f79d2dfbe7f3ec156fc46ea5e6add6bad06a8f89` |
| `installed_source_pins.txt` | `22631c8a194b5f4e91442f82234b8d0ae7a5615eebf6013e9879a012576682a4` |
| `native_installed_sources.json` | `b99bc33b7e17f1256e970a93be5698544a2b52c11ab0683029b2c75e18f87a09` |
| `derivation_manifest.json` | `561c5a87518cd22b02e8ee47ec396860ad0af84548921874c8f3557e170c32ec` |
| Staged `moe_wrapper.py` | `73617eb68f610df09fd6017194676e0f5c0ebb626770973ff5a1b57b34a98893` |
| Generated profile plan | `c1846a80da200942ecc7c2b9950f98eabf83c7b8adbab9b6b749c6a6776cf61d` |
| Stage manifest | **ABSENT — no SHA256** |
| Verifier result | **ABSENT — no SHA256** |

Evidence paths, relative to `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_01/`: `h200_32/execution_receipt.json`, `h200_32/partial_payload_audit.json`, and `h200_32/logs/`. The JSON audit records exact input IDs, resource fields, artifact hashes, the Gitlink and minimized failure output.

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 2｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Source pin / main blobs | PASS | 本次 source-check：pristine604、21/21 hashes |
| Existing package build | FAILED | execution_receipt.json：exit1、manifest absent |
| Existing verify / two dry runs | SKIPPED | build 未产生 manifest，0 dry runs |
| Partial failure diagnosis | PASS | partial_payload_audit.json：gitlink / exact git-show failure |
| Isolated preparation report | PASS | 本文件及 clean worktree 同路径副本 |
| Complete verified H20032 package | TODO | 等待 primary 处理 source-layout prerequisite |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本次 package preparation 开始至失败审计完成｜**当前前沿：** primary source-layout 决策 → fresh build → verify

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅现有 stager 和最小失败审计，无新工具 |
| D2 细节反复重试 | CLEAR | build 仅一次；未改变参数或反复重试 |
| D3 支线问题修补 | CLEAR | 不修改 submodule/core，直接记录 blocker |
| D4 可并行任务停滞 | CLEAR | H20064 由独立 agent 所有；本 agent 不重复调查 |
| D5 超范围镀金 | CLEAR | 无 wrapper/core/flags 新增 |
| D6 分析空转 | CLEAR | 实际 build 后，最小 probe 得到明确 blocker |
| D7 路线违背 | CLEAR | 遵守 CPU-only、source pin、禁止 source edits |

**文档检查：** 当前执行切片中 S1–S6 均未发现明显缺陷；原计划未承诺初始化 submodule 的兼容行为，本次把实际 prerequisite failure 交回 primary，未擅自修改约定。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Primary 决定并授权 compatible same-pin source layout；本 agent 不修改共享 source 或删除 partial stage。
2. Primary 提供 fresh owned output roots 后，复用原 build → verify；完成标志为 manifest SHA256、2 PASS dry runs、36/72 cells 和全部指定 bindings。

## 4. 最值得关注的 3 点

1. Source 仍 pristine604；失败发生在可选 submodule 的父 commit 校验，不是 source gate 失败。
2. Manifest 不存在、0 dry runs，partial launcher 不可提交。
3. CPU preparation 尚未完成；数值、真实 GPU device samples、位置覆盖和准入均未验证。

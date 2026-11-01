# D31.11a H20032 package preparation 02

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Complete unchanged CPU build and verify on the authorized same604 uninitialized-submodule packaging layout; record two producer dry runs, complete manifest and exact provenance. Preserve failed01 evidence. |

## Outcome and scope

Task ID: `D31.11a-package-h20032-02` (continuation of `D31.11a-package-h20032-01`).

**CPU PACKAGE BUILD / VERIFY PASS.** The unchanged existing stager's full committed-source validation succeeds. The unchanged existing verifier validates all 7732 hashed payload files and runs two actual `frontier.profiling.moe.main --dry_run` commands: train36 / heldout72 cells, both PASS. The actual MoE dry-run import path works with the optional collective submodule uninitialized and no submodule files copied.

Only the authorized source layout, output root and run ID changed from01. No stager, source, backend, fallback, validation or wrapper edits occurred. No commits, parent progress edits, delegation or original01 modifications/deletions occurred. The verification worktree remains untouched. H20064 is owned by another agent and was not inspected or changed. GPU/platform/authentication/query/submission/cloud/SSH/network operations: **0**.

This is preparation acceptance only. `native_timing_verified=false` and `admitted=false`; numerical accuracy, actual GPU device activity, position coverage, routing and G/E acceptance remain unverified.

## Exact commands and environment

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package`.

Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, `3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]`. Existing environment only; no installation, network access or conda changes.

```bash
REPO=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package
ROOT=/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02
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
  --run-id item2b_h20032_prefill_device_activity_20261101_02 \
  --output-dir "$ROOT/h200_32"
timeout 300s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py verify \
  --stage "$ROOT/h200_32/stage" --output-dir "$ROOT/h200_32_verification"
```

The two commands ran exactly as listed, through inline local subprocess orchestration, not a new wrapper file. Outer command stdout/stderr were regular local temporary files under `ROOT`, then retained as `h200_32/logs/{build,verify}.{stdout,stderr}.log`. Producer dry-run outputs are regular local files written by the existing verifier in `h200_32_verification/`. Both build and verify stderr logs are empty. Build stdout contains only the existing experimental Step architecture limitation warning and its successful JSON result.

Soft address-space limit observed: `32212254720` bytes (30 GiB), hard limit unlimited. Single-thread variables above remained1. No timeout increase or memory-limit relaxation occurred.

| Operation | Start UTC | End UTC | Seconds | Exit | Observed child peak RSS, KiB |
| --- | --- | --- | --- | --- | --- |
| Existing build | 2026-11-01T09:09:45.953202+00:00 | 2026-11-01T09:09:51.332907+00:00 | 5.379675710108131 | 0 / PASS | 112312 |
| Existing verify | 2026-11-01T09:09:51.333694+00:00 | 2026-11-01T09:09:55.347605+00:00 | 4.013929969165474 | 0 / PASS | 112676 |
| Post-verify artifact audit | completion 2026-11-01T09:10:49.415206+00:00 | same recorded completion | not separately timed | 0 / PASS | not separately measured |

RSS is `RUSAGE_CHILDREN.ru_maxrss`, a cumulative child peak in this execution, not a measured peak virtual-memory figure or a GPU-worker memory estimate. Both timed commands finish well within their existing240/300-second CPU budgets. The planned GPU timeout remains14400 seconds from the existing profile plan.

Exact build/verify argv, times, environment and resource limits: `h200_32/execution_receipt.json`. Exact two producer argv and PASS/cell results: `h200_32_verification/verification.json`. The existing verifier runs them from the frozen stage, with `PYTHONPATH=<stage>`, `VLLM_TARGET_DEVICE=cpu`, `PYTHONDONTWRITEBYTECODE=1`, local `TMPDIR` and single-thread BLAS/OMP.

Each actual producer command is `"$PY" -B -m frontier.profiling.moe.main` with:

```text
--disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview
--num_tensor_parallel_workers 1 --expert_parallel_sizes 16
--num_tokens_list 6129 --max_tokens 6129 --precision BF16
--profile_method cuda_event --device h200 --load_distributions balanced
--num_samples_per_distribution 1 --routing_runtime_path position_cyclic
--output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_prefill_device_activity_20261101_02/<split>/moe
--yes --source_revision 604385e0447c5d8bbe177ca941439f8b5b8b9a93
--model_config_revision 604385e0447c5d8bbe177ca941439f8b5b8b9a93
--routing_input_file profile_artifacts/moe_inputs_<split>.json --dry_run
```

The two literal split values are `train` and `heldout`; the machine-readable verification artifact records both fully expanded commands. These cloud output arguments were only dry-run plan strings: no cloud destination was read or written.

## Source and layout provenance

- Source HEAD before and after: `604385e0447c5d8bbe177ca941439f8b5b8b9a93`; Git status empty before build and after verify.
- All **21/21** accepted owned source files match their recorded SHA256, the same604 committed blobs and main `083f1ac1ad0fc629a077234641f3ae2344bab504` blobs. All21 hashes remain unchanged after verification.
- Source manifest: primary `clean_acceptance02/source_manifest01.json`, SHA256 `d71088d9f655f432b80c88a65f8e5ed301bc30c7d6c7b97055eb4fe8237b8dcc`.
- Optional Gitlink remains `160000 commit 3dac53c544e546574cb6e8078cd14053d0916113 frontier/cc_backend/backends/collective-sim`; its directory has no regular files before or after execution. Staged optional submodule files: **0**.
- Existing build source verification (`stage_package`) checks all **552** copied source/config/workload/test files against same604 committed bytes: frontier510 + data38 + tests4. The unchanged verifier then checks the complete payload file set and all **7732** recorded hashes. The post-verify audit rechecks all7732 payload hashes and confirms the manifest SHA unchanged.
- Existing source acceptance, not rerun here: primary `clean_acceptance02/promotion_receipt.json` records345 PASS /36 SKIP, clean77/77 identical fidelity,519/519 cache inventory equality, comparator exit0 and no provenance findings.

Recovery evidence is primary `gpu_layout_diagnosis01.md`. Observations support its initialized-Gitlink-leaf cause: the unchanged whole-source check and actual MoE dry runs now pass without copied leaves. This does not establish a GPU execution path or Python3.12 worker compatibility.

## Complete frozen payload and bindings

Stage: `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/h200_32/stage`.

Manifest SHA256: **`f6b68ef6b9ef73d24a90994606d3c8e93508634dd55ec9f12ea2cad098d59cf1`**.

Payload: **7732 hashed files**, **7733 total including manifest**, **249373676 logical bytes excluding manifest**. Counts by top-level entry: frontier510, data38, tests4, offline_site7172, profile_artifacts6, submit.sh1, submit_with_env.sh1. The staged offline site is copied unchanged for the Python3.12 worker; the actual CPU dry runs use the current Python3.10 environment, as the existing verifier explicitly records.

The stage contains full existing Frontier sources, model configs, canonical fixed workload, existing replay/worker/submission sources, offline dependencies, original split inputs, the profile plan and native receipts. No old CSV timing data, diagnostic trace or archive was restored or reused as measured input. Only the supplied original input JSON and publication receipts were read from the earlier artifact paths.

| Acceptance item | Observed result | Verdict |
| --- | --- | --- |
| Same pristine source and uninitialized optional Gitlink | source checks above; no source/layout changes by this agent | PASS |
| Train input | 1 original input,2 source frames,width6129, original SHA unchanged | PASS |
| Heldout input | 2 original inputs,2 frames each,width6129, disjoint train IDs, original SHA unchanged | PASS |
| Actual producer dry runs | train36 / heldout72; method CUDA_EVENT, TP1, EP16,352 experts,22 local experts | 2/2 PASS |
| Full source and frozen payload | unchanged committed-source check plus7732 payload hash checks | PASS |
| Native binding |53 exact pins match staged receipt, manifest binding and original publication listing | PASS, recorded image identity only |
| Resource descriptor |1 H200,8 CPU,32 GiB,step_main,preemptible=false,timeout14400 seconds | PASS, static descriptor only |
| Local source mount | stage path mounted at itself through existing local_nfs descriptor | PASS, descriptor only |
| Cloud mount/path | existing `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`; output confined to personal path below | PASS, descriptor only |
| Device producer | six statistics min/max/mean/median/std/count and device_activity_receipt remain in exact staged source | PASS, source only |
| No optional package import requirement | both actual CPU producer imports succeed with0 copied collective submodule files | PASS for dry-run path |
| No GPU/numerical admission | manifest and verifier keep admitted=false/native_timing_verified=false | PASS for limit preservation |

Personal output descriptor: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_prefill_device_activity_20261101_02/{train,heldout}/moe`. No destination-absence, creator, quota, live mount, actual image/source or worker GPU checks were performed; those remain primary-only operations.

SHA256 identities:

| Artifact | SHA256 |
| --- | --- |
| Original and staged train input | `2396ccb60ea785dd5c211007f374febeadea304b6495936ae7a4e05436320ce2` |
| Original and staged heldout input | `89d1cdf36780c1a6144a7a22f79d2dfbe7f3ec156fc46ea5e6add6bad06a8f89` |
| Native53 listing | `22631c8a194b5f4e91442f82234b8d0ae7a5615eebf6013e9879a012576682a4` |
| Full native installed receipt | `b99bc33b7e17f1256e970a93be5698544a2b52c11ab0683029b2c75e18f87a09` |
| Native derivation manifest | `561c5a87518cd22b02e8ee47ec396860ad0af84548921874c8f3557e170c32ec` |
| Staged moe_wrapper.py | `73617eb68f610df09fd6017194676e0f5c0ebb626770973ff5a1b57b34a98893` |
| Generated profile plan | `dc0f367ac9055f5e1e98f62bdb44398771cca496e9616d48b8af1875820e0926` |
| Verification result | `43fcdf38e08a72edd001d5167b262db688b9eda8df67b120b4a475cc146900bc` |
| Train dry-run log | `8b0e8533304e9aea3240a7e5346108c3b5ab24dd04ed1e182084eb38c0bace04` |
| Heldout dry-run log | `6312d32a4232607a87723059aed62371e9021cbe50049c8f9ba197609932ed4d` |
| Existing generated submit.sh | `3df865b739f1a3eb7cdd6695201b2dc52b145319bcae68edc7edda865c40fe99` |
| Existing generated submit_with_env.sh | `51ebbdb9cfe08b6178420379705be86f533986ab1754342252d60bd759d9c9f9` |

Exact selected image remains `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`. The original native listing, full receipt and derivation files are byte-identical to publication originals, not newly queried image evidence.

Evidence under `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/`:

- `h200_32/stage/manifest.json`: complete frozen package identity.
- `h200_32/execution_receipt.json`: exact commands, environment, start/end, exit and source/layout checks.
- `h200_32/package_acceptance.json`: final inventory, all hashes, resource descriptors and dry-run result checks.
- `h200_32/logs/`: regular retained build/verify/audit stdout and stderr.
- `h200_32_verification/verification.json`, `train_cuda_event.log`, `heldout_cuda_event.log`: actual CPU planning evidence.

No preparation blockers remain. Real GPU execution and all resulting numerical/timing/coverage admission are unfinished and outside this subagent's authorization.

## 1. 规划完成情况

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 1｜TODO 0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Authorized same604 source layout | PASS | pristine source、21/21 hashes、stock uninitialized Gitlink |
| Existing build | PASS | execution_receipt.json：exit0、7732 hashed files |
| Existing verify / actual producer dry runs | PASS | verification.json：2 PASS、36/72 cells |
| Manifest/input/native/resource acceptance | PASS | package_acceptance.json：完整hash、53pins、原始split |
| Isolated preparation record | PASS | 本文件及 packaging worktree 同路径副本 |
| GPU execution / numerical acceptance | SKIPPED | primary exclusively owns；本任务仅CPU preparation |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** primary授权layout recovery至本次完整package核对｜**当前前沿：** CPU preparation完成，交回primary

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 原build/verify完成后仅核对指定acceptance，无工具扩展 |
| D2 细节反复重试 | CLEAR | 一次有明确gitlink假设的授权layout recovery，build/verify成功 |
| D3 支线问题修补 | CLEAR | 不修改backend、source、stager或verification工作树 |
| D4 可并行任务停滞 | CLEAR | H20064由另agent独立所有，无重复调查 |
| D5 超范围镀金 | CLEAR | 无新wrapper、flags、fallback或validation机制 |
| D6 分析空转 | CLEAR | 实际manifest和2dryruns完成，报告记录指定证据 |
| D7 路线违背 | CLEAR | fresh02、同604、保留01、GPU等操作0 |

**文档检查：** 当前切片中S1–S6均未发现明显缺陷；明确follow-up授权layout变化，无source或准入变更。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 将完整H20032 manifest、2dryruns和报告交给primary；本CPU准备切片完成，不额外运行或修改package。
2. 后续GPU前置检查、提交、真实samples/cells和数值准入由primary负责；CPU PASS不得升级为实际GPU或numerical acceptance。

## 4. 最值得关注的 3 点

1. 原stager完整source校验与2actualproducerdryruns均PASS，确认本dry-run路径不需optionalcollective源码。
2. 原split、width6129、EP16、53pins、1H200/step_main/nonpreemptible及14400秒计划timeout完全保留。
3. 无GPU/platform/cloud动作；真实device samples、数值和位置覆盖尚未验证。

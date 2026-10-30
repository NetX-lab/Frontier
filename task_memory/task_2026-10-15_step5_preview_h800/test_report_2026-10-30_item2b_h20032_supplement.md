# Item 2b actual H20032 source and supplement stages — October 30, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Preserve complete source coverage, selected native inputs, six original dry runs and the five-package submission list. |

## Result and verification limits

The original H20032 source02 collection is complete. The required three MoE supplement packages passed source/resource checks and six actual CPU dry runs. Their 348 training inputs and 21 held-out inputs produce 13,284 planned operator cells. These are planned observations; no package has been submitted and no native timing row is admitted.

This slice uses the committed selector b8600b8a and the existing stager. The simulator remains clean16d83e797ec6f8d6c2041f97455a94a1e8f3212e. No simulator source, published table, predictor options or routing policy changed. Retained 77/77 fidelity and 519/519 cache equality were not rerun. There is no new G/E calibration result. The original finite BF16 active held-out timing error remains 12.6176%; this stage verification does not replace it.

## Actual inventory and required gaps

The original inventory has 128 formal requests, 917,504 total tokens, 131,072 output tokens and 4,992 forwards. The sole collector completed H20032 coverage at 2026-10-30T10:49:21.971600Z with exit0. Its 129,924 operator queries have 0 supported queries and 9,702 unique missing queries, all missing_native_expert_partition:

| Role / measurement family | Unique missing queries |
| --- | ---: |
| DECODE / KERNEL_ONLY | 9,682 |
| PREFILL / CUDA_EVENT | 16 |
| PREFILL / KERNEL_ONLY | 4 |

Collection PASS means that the complete source demand was inspected. Support remains INSUFFICIENT_EVIDENCE. The existing finite DP4 measurements cannot support these DP2 native partitions. This inventory uses the current balanced-priced schedule; later position-priced schedule coverage and routing acceptance remain separate.

Raw source and coverage remain under `/data/ycfeng/tmp/d31_inventory_20261030/h200_32_source02/` and `h200_32_coverage01/`. Complete summaries and the original collector receipt are retained in `evidence/d31_item2b_h20032_supplement_20261030/{inventory,coverage}/`. Inventory request metrics are diagnostic and do not become formal G/E readings.

## Frozen packages

All stages are under `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/<label>/stage`. Their existing verification outputs are in `stages/<label>_verify01/verification.json`.

| Label | Native method | Train inputs | Held-out inputs | Train cells | Held-out cells | Total cells | Non-exact active candidate ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| prefill_cuda_event | cuda_event / CUDA_EVENT | 1 | 2 | 36 | 72 | 108 | false |
| prefill_kernel_only | record_function / KERNEL_ONLY | 1 | 1 | 36 | 36 | 72 | true |
| decode_kernel_only | record_function / KERNEL_ONLY | 346 | 18 | 12,456 | 648 | 13,104 | false |
| Total | | 348 | 21 | 12,528 | 756 | 13,284 | |

Each package requests 1 H200, 8 CPUs and 32000Mi, step_main, non-preemptible, from the clean source above. Its manifest records 7,731 payload hashes, the pinned f037d958 position-cyclic image and 53 serving source pins. Worker Python3.12 offline dependencies and native constructor use the previously verified owners. CPU verification uses Python3.10.6 and does not prove unexecuted GPU identity.

P CUDA_EVENT and D KERNEL_ONLY lack usable non-exact active count candidates. Retained source-order variants do not prove estimated operator accuracy. Every selection keeps new_observations_admitted=false and canonical_position_schedule_coverage=false; the two unavailable candidate groups keep active_heldout_candidates_ready=false. No selector was changed to create positive evidence.

Exact selected train/held-out JSONs, selection summaries, profile plans, command receipts, original logs and compact manifest identities are retained under the evidence directory. Each of the six selected input JSONs still equals the corresponding frozen stage input and its manifest hash.

Future cloud outputs are confined to `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/`:

- `item2b_h20032_prefill_cuda_event_20261030_01`
- `item2b_h20032_prefill_kernel_only_20261030_01`
- `item2b_h20032_decode_kernel_only_20261030_01`

## Original execution and expectations

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Complete inventory | 128 requests and exact tokens | 128 / 917,504 total / 131,072 output; 4,992 forwards | PASS |
| Actual coverage collection | Inspect all original source queries | 129,924 queries; 9,702 unique gaps; support still absent | PASS for collection; INSUFFICIENT_EVIDENCE for support |
| Actual selection | Source owners selected; no fabricated measurements | 3 exit0 selections; 348 train / 21 held-out inputs | PASS for planning |
| Stage build / verification | Correct source, family, geometry, resources, file set | 3 builds and 3 verifications exit0; 7,731 payload hashes per stage | PASS |
| Actual producer dry runs | Plans match selected input counts | 6 PASS; 36/72, 36/36, 12,456/648 cells | PASS |
| Parent evidence collection | Copies and selected frozen inputs match | 49 retained file hashes, 6 selected input matches, 5 distinct packages | PASS |
| GPU submission | One-time exact task jobs | 0 tools / 0 platform operations / 0 submission receipts | BLOCKED by Pi login |
| Native count / samples / CV <=5% | Actual admitted observations | Uncollected | PENDING |
| Estimated held-out accuracy | Supported native held-outs, limits visible | Unmeasured; two groups lack non-exact active candidates | UNVERIFIED |
| Actual position schedule / routing / clean G/E | Valid input coverage before acceptance | Not run | PENDING |

The original selection ran from the step5-preview worktree at b8600b8a; each stage build and verify ran from clean16d83e79. Exact start/end times and argv are in `selection_commands.json` and `stage_commands.json`. Original orchestration scripts are `select_actual.py` and `build_verify_actual.py` in the supplement root; retained copies accompany the report. No original selection, build or dry run was repeated during parent collection.

Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, version3.10.6. Declared environment: TMPDIR=/data/ycfeng/tmp, PYTHONDONTWRITEBYTECODE=1, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1. Selection uses PYTHONPATH=<step5-preview>; staging uses PYTHONPATH=<clean16d83e79> and the pinned STEP5_POSITION_CYCLIC_IMAGE. Producer CPU checks use the current CPU environment; staged offline_site is for the Python3.12 worker. The stage verifier supplies its recorded source binding and CPU-only native environment. Parent collection used ulimit-v8388608 and timeout60s.

Exact original commands:

```bash
# prefill_cuda_event: selection, exit 0
timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_selection.py --coverage-dir /data/ycfeng/tmp/d31_inventory_20261030/h200_32_coverage01 --role PREFILL --method CUDA_EVENT --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_cuda_event

# prefill_kernel_only: selection, exit 0
timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_selection.py --coverage-dir /data/ycfeng/tmp/d31_inventory_20261030/h200_32_coverage01 --role PREFILL --method KERNEL_ONLY --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_kernel_only

# decode_kernel_only: selection, exit 0
timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_selection.py --coverage-dir /data/ycfeng/tmp/d31_inventory_20261030/h200_32_coverage01 --role DECODE --method KERNEL_ONLY --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/decode_kernel_only

# prefill_cuda_event: build, exit 0
timeout 240s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py build --case h200_32 --role PREFILL --train-inputs /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_cuda_event/train_inputs.json --heldout-inputs /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_cuda_event/heldout_inputs.json --methods cuda_event --profile-plan /data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7/frontier/profiling/step5/h200_profile_plan.json --image-publication /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication --dependency-site /data/ycfeng/tmp/d31_item2b_env_20261029/offline_site --run-id item2b_h20032_prefill_cuda_event_20261030_01 --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_cuda_event

# prefill_cuda_event: verify, exit 0
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py verify --stage /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_cuda_event/stage --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_cuda_event_verify01

# prefill_kernel_only: build, exit 0
timeout 240s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py build --case h200_32 --role PREFILL --train-inputs /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_kernel_only/train_inputs.json --heldout-inputs /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_kernel_only/heldout_inputs.json --methods record_function --profile-plan /data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7/frontier/profiling/step5/h200_profile_plan.json --image-publication /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication --dependency-site /data/ycfeng/tmp/d31_item2b_env_20261029/offline_site --run-id item2b_h20032_prefill_kernel_only_20261030_01 --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_kernel_only

# prefill_kernel_only: verify, exit 0
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py verify --stage /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_kernel_only/stage --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_kernel_only_verify01

# decode_kernel_only: build, exit 0
timeout 240s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py build --case h200_32 --role DECODE --train-inputs /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/decode_kernel_only/train_inputs.json --heldout-inputs /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/decode_kernel_only/heldout_inputs.json --methods record_function --profile-plan /data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7/frontier/profiling/step5/h200_profile_plan.json --image-publication /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication --dependency-site /data/ycfeng/tmp/d31_item2b_env_20261029/offline_site --run-id item2b_h20032_decode_kernel_only_20261030_01 --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/decode_kernel_only

# decode_kernel_only: verify, exit 0
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py verify --stage /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/decode_kernel_only/stage --output-dir /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/decode_kernel_only_verify01
```

## Pi prerequisite and next acceptance

`prepare_pi_ready01.py` was executed once with runtime Python, ulimit-v8388608 and timeout60s; it exited0 and prepared exactly 5 packages: 2 already verified L2 linear stages and these 3 MoE stages, total5 non-preemptible H200. It makes no platform call. Ready list and exact prompt are `pi_ready_packages01.json` and `pi_submit_ready01.md` in the supplement root and retained evidence.

The current Pi session remains `/data/ycfeng/tmp/d31_l2_linear_20261030_01/pi_sessions/2026-10-30T10-33-09-566Z_01a18c5e-dcbe-7424-aa7c-28e6ca3d74ab.jsonl`. Its two prior invocations exited1 before tools; NODE_USE_ENV_PROXY=1 fixed connectivity, then current openai OAuth returned HTTP400 invalid_grant. The current login is still expired. This continuation made no refresh attempt, provider/account replacement or shared configuration change.

Restore the current Pi openai login, then resume this exact session with the prepared prompt. Check submission receipts and exact duplicate/quota state before once-only submission, keep launchers alive, and collect terminal/source/image/device/CSV evidence. Parent accepts actual count/sample/CV <=5% and held-out support, publishes a new input generation, then verifies the actual position-priced schedule before routing and clean G/E. Preserve cadence-off, B unchanged, queue2 and D31.10.

At the original parent snapshot,H20064 source02 PID2247895 and sole collector PID2759170 were active. Before commit,original session26050 completed exit0 with128 requests,917,504 total/131,072 output tokens and4,512 forwards. The sole collector now runs its original H20064 coverage command; complete coverage is still pending. Transition receipt is h20064_transition01.json. No duplicate collector or modification of the hash-bound coverage script occurred. Exact process snapshot is `resume_snapshot01.json` in retained evidence.

# Item 2b PREFILL missing-source stage preparation — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Finalize the report from existing receipts; confirm all three stages remain locally unsubmitted and record the main-thread diagnostic status without repeating stage checks. |
| 2026-10-31 | Prepare three fresh CPU-only stages from the frozen inputs, retain actual CLI dry runs and preserve the auxiliary summary failure. |

## Outcome and scope

Agent: Codex (GPT-6). Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`. This sidecar prepares the three logical inputs selected by `review_2026-10-31_item2b_prefill_admission.md`, using the unchanged task stager and clean source `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`. All three builds, three stage verifications and six actual profiler CLI dry runs passed. The final receipt is `STAGES_VERIFIED`, with 144 planned training cells and 252 planned evaluation-only held-out cells. These are planned cells, not native timing observations.

The assigned sidecar scope is CPU preparation only; GPU operations remain with the main task under the existing user authorization. No GPU, platform, SSH, fitting, producer/core, shared-document or `.pi` operations were performed. No originals were reverified, no broad fixtures/tests/fidelity runs were repeated, and no files were staged or committed. The only repository writes are this report and its specified evidence directory.

## Selected inputs and fresh stages

Temporary root: `/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01`.

| Fresh stage label | Original training input | Source frame physical / live rows | Method | Train / held-out inputs | Train / held-out cells |
| --- | --- | --- | --- | --- | --- |
| `h20032_prefill_cuda_event_source_followup_20261031_01` | `h200_32_prefill_00000` | `[6128,1]` / `[6128,0]` | `cuda_event` | 1 / 2 | 36 / 72 |
| `h20032_prefill_kernel_only_source_followup_20261031_01` | `h200_32_prefill_00001` | `[1,1]` / `[0,0]` | `record_function` (KERNEL_ONLY) | 1 / 1 | 36 / 36 |
| `h20064_prefill_cuda_event_source_followup_20261031_01` | `h200_64_prefill_00000` | `[6128,1,1,1]` / `[6128,0,0,0]` | `cuda_event` | 1 / 2 | 72 / 144 |

Each run ID is `item2b_` followed by its complete stage label. Each stage is under `stages/<label>/stage`; verification is under `verification/<label>/verification.json`. Every new manifest retains 7,731 payload files and 53 installed-serving source pins. The unchanged producer may execute complete operator frames for these supplied inputs, as explicitly allowed; this preparation does not restrict execution to individual rejected rows.

H20032 active CE covers four reviewed exact-row misses. H20032 all-dummy KO supplies the input for the missing qualified BF16 paired gating-linear operator. H20064 active CE covers three exact-row misses and the two keys of the missing qualified BF16 paired routing-topk operator. Preparation does not establish that a future native run will qualify those keys.

## Frozen training and evaluation inputs

Both input files for each selected family were reused directly from the corresponding original stage's `profile_artifacts/moe_inputs_{train,heldout}.json`:

- H20032 CE: `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_cuda_event/stage`.
- H20032 KO: `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_kernel_only/stage`.
- H20064 CE: `/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/prefill_cuda_event/stage`.

All six new staged input files are byte-identical to their original frozen files. Their exact paths, SHA256 values and retained copies are indexed in `evidence/d31_item2b_prefill_source_followup_20261031/frozen_input_references.json`. The original training IDs remain separate from evaluation-only held-out IDs. There was no promotion, input replacement, sample change or CV change. Producer argument arrays are identical after normalizing only the fresh cloud output prefix. The existing 20-sample plan and D31.5 CV <=5% rule remain unchanged; the `--num_samples_per_distribution 1` argument denotes routing-distribution selection, not a replacement for the timer's sample plan.

## Source, image and CPU environment

The build layout matches `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/build_verify_actual.py`: the task driver is read from `step5-preview`, while source, command working directory and `PYTHONPATH` use the clean source checkout `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`. Its HEAD and clean Git status were checked before preparation and during finalization. No files were added to that checkout.

Unchanged driver: `/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py`, SHA256 `9a6b7714c30265acc07ca596962250d354507cb4e859b90e32f8c828a92191e0`.

Pinned image: `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`. Image publication/source listing: `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication`. Dependency site: `/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site`.

CPU interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6. Environment: `PYTHONPATH=<clean checkout>`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `STEP5_POSITION_CYCLIC_IMAGE=<pinned image>`. Build/verify receipts record inherited `ulimit -v 31457280` (30 GiB address-space limit), build `timeout 240s`, and verify `timeout 300s`. Finalization used the same limit with `timeout 60s`.

Actual dry runs used the current CPU Python environment. The staged `offline_site` remains the original dependency payload for the Python 3.12 worker; this CPU check does not establish worker execution or native timer behavior. Prepared resource metadata remains 1 H200, `step_main`, non-preemptible, 8 CPUs and 32 GiB memory per stage, with the original 14,400-second worker timeout. No resources were allocated.

## Verification and preserved failures

Finalization read the existing receipts only; no build, verification or dry run was executed again. The local submission check at `2026-10-31T04:34:28.121300+00:00` found no `ops/submission.json` for any of the three packages. Both submission flags remain false. This is local evidence; no platform query was performed.

| Exact stage label | Build / verify exit codes | Existing CLI dry runs | Train / held-out cells | Local submission state |
| --- | --- | --- | --- | --- |
| `h20032_prefill_cuda_event_source_followup_20261031_01` | 0 / 0 | 2/2 PASS | 36 / 72 | Unsubmitted; receipt absent |
| `h20032_prefill_kernel_only_source_followup_20261031_01` | 0 / 0 | 2/2 PASS | 36 / 36 | Unsubmitted; receipt absent |
| `h20064_prefill_cuda_event_source_followup_20261031_01` | 0 / 0 | 2/2 PASS | 72 / 144 | Unsubmitted; receipt absent |

| Check | Passing condition | Actual result | Verdict |
| --- | --- | --- | --- |
| New build | Successful unchanged stager build for each supplied family | 3/3 exit 0 | PASS |
| New stage verify | Payload verification plus two actual CLI dry runs per stage | 3/3 exit 0, `verification.status=PASS` | PASS |
| Actual profiler CLI dry run | Training and held-out inventory match the frozen family | 6/6 PASS; 144 training and 252 held-out cells | PASS |
| Frozen inputs | Exact original bytes, IDs and train/evaluation usage | 6/6 byte-identical | PASS |
| Source/method/resource contract | Original source and producer arguments; only fresh output/generation changes | 3/3 match | PASS |
| Auxiliary initial aggregate | Summarize successful preparation without rejecting fresh generation | `ready_packages01.json=FAILED`; all three package summaries `FAIL` | FAIL, preserved |
| Corrected final aggregate | Adjust expected generation and consume existing receipts without rerunning | `ready_packages02.json=STAGES_VERIFIED`, finalizer exit 0 | PASS |

The initial driver lookup in the clean checkout raised exactly:

```text
FileNotFoundError: [Errno 2] No such file or directory: '/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7/tests/integration/step5_pd/moe_curve_stage.py'
```

The existing builder already defines the correct split layout, so preparation used its unchanged driver location in `step5-preview`. This lookup failure created no failed stage. A resumed inspection also returned `zsh:1: command not found: python`; subsequent inspection used the pinned interpreter above. Neither error required dependency installation or source changes.

After all actual builds and verifications had exited 0, the preparation wrapper rejected each auxiliary summary with exactly `ValueError: New stage differs from the unchanged original source/method/input contract`. The wrapper had required complete equality of old/new `native_binding`, including `profile_generation`. The fresh run requires a new generation. `finalize_ready02.py` checked the original binding with only `profile_generation` replaced by the fresh run ID, then checked frozen input bytes, source, producer arguments, methods, counts and resources against existing receipts. All checks passed. No build, verification or dry run was repeated. The initial summary, three failed auxiliary receipts, logs and all stage outputs remain intact; `ready_packages01.json` was not overwritten.

## Retained commands and evidence

Evidence directory: `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_prefill_source_followup_20261031/`.

- `ready_packages02.json`: final three-package list with exact prepared commands, working directories and stage references; all submission flags are false.
- `ready_commands.txt`: exact three prepared wrapper commands, explicitly marked unexecuted.
- `exact_build_verify_dryrun_commands.json`: six executed build/verify command arrays, their environments, limits, logs and exit codes, plus six actual profiler dry-run arrays.
- `exact_prepared_producer_commands.json`: unchanged producer arrays and exact prepared submission commands; these were retained, not executed.
- `manifest_verification_references.json`: original/new stage references, new manifest SHA256 values, verification references, source-listing references and payload/pin counts. Full manifests and dependency payloads remain in the temporary stage directories.
- `packages/<label>/`: verification receipt, two actual dry-run logs, unchanged submission wrapper and exact frozen input copies.
- `ready_packages01.json`, `initial_receipts/`, `preparation01.log`, `logs/`: preserved initial failure and successful build/verify evidence.
- `build_verify_source_followup01.py`, `finalize_ready02.py`, `build_verify_actual_reference.py`, `prerequisites01.json`, `finalizer_command.json`, `finalize_ready02.log`: exact preparation/reconciliation procedure and original environment reference.
- `report_finalization_receipt.json`: exact three-stage validation from existing local receipts, dated local submission checks and the user-reported mainline diagnostic update.
- `checkpoint.md`: scoped check-progress self-check, updated at report finalization; submission review and admission remain mainline work.

## Disposition and verification limits

Disposition: three stages prepared and CPU-verified only. `platform_operations=0`, `submission_started=false`, `submission_authorized=false`, `native_timing_verified=false`, `estimated_operator_accuracy_verified=false`, `canonical_position_schedule_coverage=false`, and `admitted=false`.

The user reported on October 31, 2026 that retained trace diagnosis has established the event-versus-kernel noise distinction. The mainline's separate diagnostic using one H200 for event allocation is under Codex review before source retries. The earlier diagnostic update came from the main task session; this stage-preparation sidecar did not independently reproduce or review the trace diagnosis. The three prepared source-follow-up stages remain unsubmitted, and this report grants no submission authority. No fresh timing distributions, CV-qualified rows, paired predictor initialization, fitted caches, numerical admission, position-priced schedule coverage or E/G acceptance were established. Original decode completion remains a mainline obligation; its live state was not inspected here. Reusing the original evaluation-only held-out files adds no non-exact-count evidence, so fitted generalization remains unverified. D31.10 remains in force.

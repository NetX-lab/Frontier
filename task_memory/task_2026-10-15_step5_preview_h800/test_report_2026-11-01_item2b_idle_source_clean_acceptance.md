# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Complete corrected fresh validation: 345 PASS/36 SKIP, clean77/519, comparator exit0; promote only the exact21 tested files as083f1ac1. |
| 2026-11-01 | Update corrected candidate to 604385e0 and launch the second isolated all-suite/fidelity run without overwriting the first failure. |
| 2026-11-01 | Record fresh-suite 339 PASS/36 SKIP/4 checkout failures; restore the exact local submodule pin and verify all four affected real-cluster cases. Qualification correction still blocks source promotion. |
| 2026-11-01 | Start isolated committed-source validation of the complete cause-A core and qualification implementation. |

# D31.11a clean-source acceptance — IN PROGRESS (first candidate run FAILED)

## Candidate and scope

- Verification worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`.
- Branch: `verify/d31-idle-device-pricing`.
- Parent: `ee440e41`; initial candidate: `b0698bbdf69379393353da890aded606ea7a571e`; corrected current candidate: `604385e0447c5d8bbe177ca941439f8b5b8b9a93`.
- Exactly 21 owned source/test/consumer files copied from the primary worktree and committed. P2, P1-preservation and qualification snapshot SHA256 checks pass. Unrelated task records, `.cortexkit/`, `.pi/` and the other owner's `attention_census.py` are not copied or staged.
- The candidate is not promoted to the primary branch and no GPU package is submitted. Parent source edits remain intact.
- Assembly initially stopped because Git required explicit staging of the ignored task-memory consumer. `git add -f -- <exact consumer path>` resolves this; no ignore rule, unrelated index or file is changed.

The source hashes and exact 21-file list are in `/data/ycfeng/tmp/d31_causea_clean_20261101_01/source_manifest01.json`. The candidate's clean Git state and committed bytes match the copied payload. This preparation result is not a completed clean-fidelity verdict.

## Prior evidence and review limits

- Core P2: 10 targeted PASS; 247 unique affected PASS and 36 skips across the original affected run and the corrected fixture-file rerun, **not one fresh full run**.
- Analyzer final P2 confirmation: no actionable defect; existing role binding consistently covers dedup, duration/count identity, requested binding and both selectors. The normalized effective physical-point coverage preserves strict identity and warm-cache checks; legacy/non-position and KERNEL_ONLY behavior remain unchanged.
- Qualification: 123 synthetic CPU tests PASS; primary actual KO consumers pass H20032 36 frames/42 observations and H20064 72/84, with original CSV/receipt SHA unchanged.
- Qualification-only Standards/Spec reviews are separately in progress on the frozen five-file diff.
- Earlier dirty-clone 77/77 and 519/519 results prove numerical/cache-name agreement only and do not substitute for this committed-source run.

## Execution

Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 3.10.6. Workdir is the verification worktree above. Address-space limit 31,457,280 KiB; one-thread BLAS/OMP; all raw logs and temporaries under `/data/ycfeng/tmp/d31_causea_clean_20261101_01`.

Exact supervisor command:

```bash
ulimit -Sv 31457280
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_causea_clean_20261101_01 FRONTIER_TMP_ROOT=/data/ycfeng/tmp/d31_causea_clean_20261101_01 PYTHONDONTWRITEBYTECODE=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_causea_clean_20261101_01/validate01.py > /data/ycfeng/tmp/d31_causea_clean_20261101_01/validation_supervisor01.log 2>&1
```

The supervisor writes command/start/end/exit-code evidence into `validation_state01.json` before each subprocess. All subprocess stdout/stderr goes to retained regular files, not an inherited OpenCode pipe. Notification tool: `sh_1962755160014SWCko4PWN3OZi`. Do not repeat the validation when a notification is lost; inspect original PID and the persisted state first.

1. **Fresh affected suite**, timeout 900 s: the 12 P2/core files from the author command plus `test_step5_moe_curve_analysis.py` and `test_step5_moe_qualified_models.py`; Python `-B -m pytest -q`, `--basetemp=<root>/pytest01`, `-o cache_dir=<root>/pytest_cache`. Exact 14-file command is recorded in the supervisor and receipt. Log: `affected01.log`.
2. **Existing fidelity matrix**, timeout 1800 s: `tests/e2e/refactor_fidelity/run_matrix.py run --repo-root <candidate> --label candidate --output-root <root>/fidelity01 --python-bin <Python> --clean-cache`. This touches only the isolated candidate's task-owned test cache, not the primary or native-training caches. Log: `fidelity_run01.log`.
3. **Existing comparison**, timeout 300 s: same driver `compare --output-root <root>/fidelity01 --baseline-label /data/ycfeng/tmp/d31_gate_physical_fidelity_20261031_01/candidate01 --candidate-label candidate`. Reuses the accepted saved baseline; no baseline rerun. Log: `fidelity_compare01.log`.

## Passing conditions and current results

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Candidate source SHA/Git | 21 owned files match, clean committed source | PASS before launch | PASS preparation |
| Fresh affected suite | Zero failures; report actual passes/skips and reason | 339 PASS, 36 SKIP, 4 FAIL in 373.86 s; missing collective_sim_core checkout | FAIL first candidate |
| Default matrix | 77/77 identical; zero failures/missing evidence | Not yet recorded | PENDING |
| Cache names | 519/519 identical, no missing/unexpected names | Not yet recorded | PENDING |
| Clean provenance | No dirty-source finding; comparator exit 0 | Not yet recorded | PENDING |
| Primary source promotion | Only after the required reviews and validations | Not performed | PENDING |

Native device activity/CV, complete PREFILL package qualification, all 10 cause-A and 19 cause-B keys, actual position coverage, routing admission and clean G/E remain separate gates. This record does not claim measured-price publication or completed task acceptance.

## First-run diagnosis and dependency correction

The supervisor terminates FAILED at 2026-11-01T08:14:57.276607Z, after affected01 exit 1. No fidelity run or comparison was started. The four failures are the offline/online PREFILL/DECODE variants of `test_position_command_prices_exact_plan_through_real_cluster`, all initially `ModuleNotFoundError: collective_sim_core` in `_get_collective_sim_profile_gpus_per_server`. Original logs/state are preserved.

Cheap RED, same candidate/environment and test configuration:

```bash
timeout 120s "$PY" -B -m pytest -q tests/integration/test_step5_measured_main.py -k position_command_prices_exact_plan --basetemp="$ROOT/pytest_collective_red01" -o cache_dir="$ROOT/pytest_cache"
```

Actual: 4 FAIL/68 deselected in 2.63 s. A shared-checkout PYTHONPATH attempt resolves the metadata import but then exposes `CollectiveSimCCBackend._resolve_collective_sim_repo_root` requiring a physical repository checkout. Its auxiliary provenance probe also used `frontier.__file__`, which is None for this namespace package; that probe is replaced with the concrete `frontier.config.parallel_semantics.__file__`, not suppressed. Failed attempt log: `collective_green01.log`.

The candidate submodule directory is confirmed empty. Candidate gitlink and the clean primary checkout both pin `3dac53c544e546574cb6e8078cd14053d0916113`. Exact local-only dependency materialization:

```bash
git clone --shared --quiet /data/ycfeng/Frontier/.worktrees/step5-preview/frontier/cc_backend/backends/collective-sim /data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/frontier/cc_backend/backends/collective-sim
```

The clone's detached HEAD matches the gitlink; both nested checkout and candidate remain clean. No source, backend configuration, Git history, external system or primary checkout is changed. Concrete Frontier/module paths and scenario_profiles/schema SHA256 are verified in `collective_environment01.json`.

GREEN repeats the same four cases after initialization, with PYTHONPATH pointing to the candidate and its own submodule `python/`, and `--basetemp=<root>/pytest_collective_green02`: **4 PASS/68 deselected in 2.24 s**, log `collective_green02.log`. This resolves the environment failures but is not a fresh all-suite PASS or clean 77/519 result. The separate quantize heldout lookup defect still requires a corrected candidate before final acceptance.

## Corrected candidate and second full validation — PASS (CPU/source gate only)

Quantize correction has real CE/KO RED2→GREEN2 and 98 relevant tests PASS in 36.69s. Exactly its two owned files are copied into the candidate and committed as `604385e0` (+64/−2). All other19 owned source hashes remain identical to initial candidate/main source; candidate and pinned submodule are clean. Main source is not promoted.

New root `/data/ycfeng/tmp/d31_causea_clean_20261101_02` retains its own `source_manifest01.json` and byte-identical copy of the original `validate01.py`; original01 state/logs are unchanged. The same 14-file suite now includes the two new quantize regressions. The same saved accepted baseline is reused; no baseline rerun.

Exact supervisor command, from the same verification worktree:

```bash
ulimit -Sv 31457280
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_causea_clean_20261101_02 FRONTIER_TMP_ROOT=/data/ycfeng/tmp/d31_causea_clean_20261101_02 PYTHONDONTWRITEBYTECODE=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_causea_clean_20261101_02/validate01.py > /data/ycfeng/tmp/d31_causea_clean_20261101_02/validation_supervisor01.log 2>&1
```

Sole notification: `sh_196447098001JTIiX5IYszVMTe`; command/time/exit metadata in the new root's `validation_state01.json`. All three commands exit0, terminal COMPLETE at2026-11-01T08:55:19Z:

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Fresh14-file affected suite | No failing affected check | 345 passed,36 skipped in376.09s | PASS for executed checks |
| Saved accepted baseline vs clean604 | Complete77-case equality | 77/77 identical;0 mismatches/failures/missing evidence/definition differences | PASS |
| Predictor cache names | Unchanged clean inventory | 519 baseline,519 candidate;0 differences | PASS |
| Provenance | Clean source and cache population | source_dirty=false,git_dirty_paths="";cache_clean_before_run=true;0 provenance/cache findings;comparator exit0 | PASS |

The36 skips include unavailable local torch/vLLM/native profiling capabilities. They do not validate native device timing or replace the complete worker runs. The corrected qualification Spec replacement reports PASS/no findings; its original rate-limit ERROR remains archived, not relabelled.

### Exact source promotion

Primary asserts an empty Git index, SHA256 equality for all21 owned files in main and tested604, complete command exits/comparison, and `git diff --cached --check`. It stages only those21 paths and commits `083f1ac1ad0fc629a077234641f3ae2344bab504` (`feat(step5): price idle PREFILL sources by paired device activity`). Committed blobs again match all21 tested hashes. No `position_routing`,.pi,.cortexkit,attention_census or unrelated task record is staged or discarded. The clean604 worktree remains the actual verified producer source; the primary083f commit contains exactly the same tested code bytes. Immutable source_manifest01.json still describes the pre-promotion snapshot; a separate promotion receipt records the later action.

Selected evidence: `evidence/d31_idle_source_device_activity_20261101_01/clean_acceptance02/`. This is CPU/source acceptance only. No native price table, actual position coverage, routing switch or G/E is admitted by this result.

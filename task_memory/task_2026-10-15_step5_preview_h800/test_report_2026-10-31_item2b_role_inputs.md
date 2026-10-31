# D31 Item 2b: role-specific profiling input files

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Integrate reviewed359e142a after104 affected checks and complete77/77 fidelity with519/519 cache-name equality. |

## Behavior and scope

Candidate `359e142a` adds `{CLUSTER_TYPE}` substitution to the existing profiling-path resolver. The actual manager, predictor, CPU/communication trainer callers, GDN loader and cross-role Step attention reader pass their existing role. Selected paths containing the token require an explicit role; precedence, empty paths and existing substitutions remain unchanged. This lets the shared CLI configuration select separate original Step MoE files for PREFILL and DECODE. No source identity, estimator, registry, price, routing policy or timing rule changes.

The two qualified original H20064 width4 KERNEL_ONLY `moe_gating_routing_topk` rows have the same native binding but different profile generations. Each is valid separately; their union remains rejected with `Step selected scope mixes installed source receipts`. Independent design review confirmed that only `profile_generation` differs in the native source records; this is not evidence of different installed code.

This is path selection for existing role-aware Step MoE `operator_curves` models. Legacy CPU/send_recv/all_reduce model ownership does not support arbitrary independent role sources, so those inputs remain shared. Their caller changes are still necessary because each resolves the entire tuple, including the MoE path.

## Verification

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Original source diagnosis | Separate original rows pass; combined receipt identity remains rejected | Two rows pass independently, union rejects; no original fit/support repeated | PASS |
| Ordinary design review | Smallest complete caller change | Five core files; accepted P1 missing trainer callers and P2 legacy ownership limits | PASS |
| Affected regression | No code-caused failure; actual role owners select their input | 102 passed initially; two new fixtures omitted existing `cc_backend_config`; repaired fixtures pass2/2, total104 distinct checks | PASS |
| Candidate original-source verification | File selection preserves both original receipts and rejection | Both per-role CSV rows equal the retained rows, source identities unchanged, union rejects | PASS |
| Ordinary code review | No unresolved actionable findings | Codex/Goodall accepts359e142a, Standards0/Spec0 unresolved; optional raw-override field check passes for P and D | PASS |
| Fresh default fidelity | 77/77 identical and519/519 cache names | Candidate359e142a:77/77 identical; no failure, missing evidence, provenance or cache-name difference;519 names on each side | PASS |
| Baseline artifact recovery | Reuse original simulation without weakening evidence checks |48 exact files restored;77 cases have complete evidence;451/451 artifact hashes match;519 cache files exist | PASS |
| Timely cleanup | Remove only finished test fixtures |709 files,170,549,248 allocated bytes removed after pytest completion; original measurements/logs retained | PASS |

The first regression run exited1 after98.48s. Both failures were at the existing communication-backend log statement in the new family-loop test fixture. Adding its required `cc_backend_config` fixed the fixture without a core edit; the two-case rerun passed in1.62s. Two existing test doubles were updated to accept the role keyword. The full original source fits and complete H20032 support were not rerun. The original H20064 support completed separately in frozen16d83e79; its result has its own review and report.

The initial cleanup command's `rm -rf` form was rejected before mutation. `rm -r` on the exact completed task-owned pytest directory succeeded; `pytest_cleanup01.json` records the result. Baseline recovery also retains an exact post-comparison cleanup index, including both links to restored files.

## Commands and evidence

Runtime: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`.
Fidelity: `/data/ycfeng/envs/frontier-py310/bin/python`.
Candidate worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031`.
All commands set `ulimit -Sv 31457280`, `TMPDIR=/data/ycfeng/tmp`, `PYTHONDONTWRITEBYTECODE=1`, and `PYTHONPATH` to that checkout.

```bash
timeout 360s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest \
  tests/unit/test_measurement_path_precedence.py tests/unit/test_step5_attention_input_union.py \
  tests/unit/test_on_demand_prediction_contract.py tests/unit/test_step5_moe_curves_runtime.py \
  -q --basetemp /data/ycfeng/tmp/d31_pytest/role_inputs01 -p no:cacheprovider -p no:logging

timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest \
  tests/unit/test_measurement_path_precedence.py -k manager_training_passes_each_roles_selected_moe_file \
  -q --basetemp /data/ycfeng/tmp/d31_pytest/role_inputs02 -p no:cacheprovider -p no:logging

timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  /data/ycfeng/tmp/d31_input_binding_20261031_01/verify_original_rows01.py

bash /data/ycfeng/tmp/d31_input_binding_20261031_01/run_fidelity01.sh

PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031 \
  timeout 60s /data/ycfeng/envs/frontier-py310/bin/python -B \
  tests/e2e/refactor_fidelity/run_matrix.py compare \
  --output-root /data/ycfeng/tmp/d31_role_inputs_fidelity_20261031_01 \
  --baseline-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/curves_runtime02 \
  --candidate-label candidate01
```

The unchanged original baseline is `27b6609f`, label `/data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/curves_runtime02`; previous source corrections already retained77/77 equality against it. The harness, examples and data are unchanged between that commit and this step's parent5f9940a8. Recovery uses the original archive at `/mnt/codesign-exp/ycfeng/step5_archives/local_space_20261030_01/d31_item2b_e_fidelity_20261030.tar.gz`, accessed through SSH as `/mnt/ws-jfs/ycfeng/...`. No baseline simulation or comparator alteration occurred.

Selected evidence is under `evidence/d31_role_inputs_20261031/`; all command logs are in `/data/ycfeng/tmp/d31_input_binding_20261031_01/`. Recovery details and remaining temporary paths are in `/data/ycfeng/tmp/d31_role_baseline_restore_20261031_01/`.

The first compare invocation omitted `PYTHONPATH` and stopped before comparison with `ModuleNotFoundError: No module named tests`. The corrected existing command completed with exit0; no simulation was repeated or comparator changed. Both Python environments report3.10.6. Main branch fast-forwarded from5f9940a8 to359e142a after the successful comparison.

After comparison, the indexed48 baseline files and48 staging hard links were removed, freeing427,171,840 allocated bytes counted once per inode. All403 pre-existing baseline artifacts, original cloud archive and comparison evidence remain. The retained `restored_baseline_deletion_receipt.json` and deletion index describe exact recovery. The historical baseline READY receipt is no longer its current local state.

## Acceptance limits

This slice admits no new numerical input and supplies no new H20032/64 E2E reading. Qualified source/L2 support, actual position-priced schedule coverage and routing review still precede fresh clean G/E. D31.5 and D31.10 remain unchanged. No GPU operation occurred.

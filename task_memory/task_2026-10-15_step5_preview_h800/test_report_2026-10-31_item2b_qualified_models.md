# D31 Item 2b: models from jointly qualified MoE frames

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify original query reconstruction, explicit unpaired outcomes and the first actual qualified-input fit. |

## Scope

The five exported inputs contain only physical frames whose applicable operator observations satisfy the original20-sample/CV<=5% rule. Their changed observation subsets require new model evidence. `tests/integration/step5_pd/moe_qualified_models.py` uses the production shared manager, full source/layer identity and round-trip CSV parsing, isolated cache copies and unchanged frozen heldout actual/quality fields. No heldout measurement enters training; no original fit or full workload support is repeated.

## Verification

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Import/API against clean core359e142a | Existing production interfaces | CLI imports and help exit0 | PASS |
| Frozen original queries | Preserve all1134 rows and reproduce outcomes exactly |1100 exact predictions,32 identical support errors,2 original unavailable models;60 quality failures retained | PASS |
| Identity-failure handling | Retain actual/quality and mark affected rows UNPAIRED, continue other rows |8 fault tests pass in1.44s | PASS |
| First qualified fit, H20032 PREFILL CUDA_EVENT | Actual normal training/cache and all84 evaluation rows |7/7 fitted,2 exact cache reuses;84 rows,75 quality-qualified,74 supported/qualified | PASS with retained gaps |
| First fit current-evaluator replay | Same results after identity-handler fix, no fit repeat |84/84 rows exactly match; old/new identities checked | PASS |
| Remaining four input fits | All original evaluation rows retained, new numerical evidence | Three additional PREFILL fits complete; sole H20032 DECODE fit ongoing | IN PROGRESS |
| Actual position-priced workload | Complete production operator support | Not run | PENDING |

The first fit has10 unsupported heldout outcomes, including9 quality-rejected observations and1 quality-qualified row. Its maximum qualified relative error is4.189373469868098%: `moe_gating_routing_topk` actual0.0469760000705719ms, predicted0.04500799998641014ms, absolute error0.0019680000841617584ms. Kernel-count mismatches0. These are finite operator outcomes, not a new G/E E2E reading.

## Commands and failures

Runtime Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`,3.10.6. Actual model/query execution uses clean core worktree `/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031` with explicit PYTHONPATH, `ulimit -Sv 31457280`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`.

```bash
# One-off original-query reconstruction; completed, do not repeat.
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/verify_original_queries01.py

# Required fault regression; candidate module imports from the current worktree.
timeout 120s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_step5_moe_qualified_models.py -q --basetemp /data/ycfeng/tmp/d31_pytest/qualified_models02 -p no:cacheprovider -p no:logging

# First actual fit; completed, do not replay over the existing output.
timeout 1800s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_qualified_models.py --input-receipt /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h200_32/prefill/moe.csv.receipt.json --output-dir /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/models01/h200_32/prefill/CUDA_EVENT --training-jobs 4
```

Initial reconstruction failures are retained in original_query_reproduction01.log (`int("0.0")`) and02.log (source_counts returns a mapping). The code now checks integer EP rank values and accesses contiguous expert indices as the existing runtime does;03.log passes. No native measurement or training was involved in these API corrections.

Independent implementation review F001 identified that expected identity failures escaped as AssertionError/FileNotFoundError. The first normal-path fit had just started and was retained as execution verification. The correction uses explicit PairingError at partition/row boundaries, with separate unpaired, unavailable and rejected outcomes. Eight small fault tests exercise old identity conflict, missing old carrier, gating conflict, missing original partition/input, new identity conflict missing qualified training partition and the actual fit entry with a missing original partition. The executed first-fit source is retained as `moe_qualified_models_executed01.py`; `first_fit_evaluation02.json` verifies unchanged results with the corrected evaluator. Independent Codex/Dirac targeted review closes F001 and accepts the current runner for the remaining four fits. The actual fit-entry regression writes both original observations as unpaired without invoking training.

Selected review, validation and first-fit evidence is retained in `evidence/d31_qualified_moe_inputs_20261031/models01/`. All model outputs and raw command logs remain under `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/`. No core source changed, so the verified77/77 default fidelity and519/519 cache-name equality at359e142a remain applicable and are not repeated. D31.10,queue2,cadenceoff and collectiveB remain. Actual support, input assembly, routing review and clean G/E remain pending.

## Verified H20064 combined input and origin selection

Independent Codex/Dirac accepts the generation-binding design and current implementation. Parent closes all prerequisites at11:06:39UTC: existing production consumer validates49 full measurement identities,11431 retained physical frames and12819 applicable observations; original-query reproduction retains1176 selected rows (1008 original non64+168 new64),31 original quality failures,1172 exactly equal predictions and4 identical support errors. No original width64 actual is selected. All49 selected-layer identities match the frozen manifest; no fit was repeated.

The origin extension uses the same runner and shared trainer. Each selected partition resolves its own original summary/model,input geometry and actual/quality rows. Global source hashes remain hard input-integrity checks. A missing or conflicting original partition identity is retained as an explicit pairing error and reaches the shared partition/row boundary. The first assembly implementation repeated F001 before inventory construction; the correction centralizes that rule in `paired_partition`. The actual manifest-loader regression verifies healthy and failed origins together, original actual0.005/0.02 remain, and superseded sentinel999 is excluded.12 tests pass in1.49s, including a cross-generation model swap rejection. No core source changes.

Exact additional commands are in `h20064_assembly01/execution.json`: once each, export379.401s/exit0, existing consumer203.107s/exit0, full-identity comparison0.096s/exit0. Export is1152427928compressed bytes, SHA256 `e584e06e00976cb40204e2fe979f29354199a97976192d984ea846bbdab86f14`; all98 retained CSV fields match their original strings. The source manifest preserves528 train and45 heldout CV rejects across both raw generations, including replaced rows.574 otherwise-qualified observations are omitted by the required whole-frame conjunction. The selected1176-row evaluation preserves31 of those quality failures; no heldout observation enters training.

The new regression command is the same exact pytest invocation above with `--basetemp /data/ycfeng/tmp/d31_pytest/qualified_models05`. Original assembly query proof: `timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/verify_assembly_queries01.py`, using the same clean core/import environment. Both pass. Selected evidence is retained under `evidence/d31_qualified_moe_inputs_20261031/h20064_assembly01/`. One actual49-partition qualified-input fit is next; no claim of new H20064 model accuracy is made yet.

The source/docs whitespace check passes. Byte-exact archived first-fit CSV/log evidence contains original CRLF and logger carriage returns, which the all-path whitespace check flags; those raw bytes are retained with their hashes rather than edited. This does not affect the passing Python/tests or numerical comparisons.

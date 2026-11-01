# Saved-Artifact Admission Verification

## Modification History
| Date | Change |
| --- | --- |
| 2026-11-01 | Record successful independent saved-table verification, auxiliary-reader failures and numerical-admission limits. |

Task ID: `D31.11a-native-admission-confirm02`. Final verification: **PASS**. Recommendation: **CONFIRM both candidates within measured support**.

## Environment and command

CWD: `/data/ycfeng/Frontier/.worktrees/step5-preview` (main may have unrelated modifications). Python `/usr/bin/python3`: 3.10.6, GCC 11.3.0. Only standard-library modules were imported; no conda activation or Frontier import was used. The source identity checks use the saved accepted `604385e0447c5d8bbe177ca941439f8b5b8b9a93` declarations, not main-tree cleanliness.

Final executed verification command, with `$E` denoting the literal evidence path below:

```bash
E=task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/admission_confirm02
(ulimit -Sv 1048576; PYTHONDONTWRITEBYTECODE=1 timeout 60s /usr/bin/python3 -B \
  "$E/verify_saved_artifacts02.py" > "$E/verification05.json" \
  2> /data/ycfeng/tmp/d31_11a_admission_confirm_20261101_01/verification05.stderr)
```

The actual invocation used the full literal paths in place of `$E`. Address-space limit: 1,073,741,824 bytes. UTC start/end: `2026-11-01T10:03:32.138989+00:00` / `2026-11-01T10:03:34.170085+00:00`; elapsed 2.031096 s; exit 0; stderr empty.

| Expectation | Actual | Result |
| --- | --- | --- |
| Same policy, exact selected/raw numerical fields, 20 samples | 126 H32 + 252 H64 observations checked; every verdict/branch matches | PASS |
| Full training-frame admission | H32 36/36; H64 72/72 | PASS |
| Preserve complete native CSV schema and training rows | 123 columns; both exports equal all raw training fields | PASS |
| Target SHA equals receipt and candidate declaration | H32 `15b3918adc91254c8af9bd90dc8dfc8796802c72d33389ecd2ca97174e453108`; H64 `9b0d9a7e59a0f6dfc57c35bdf7e9cc79294c97f25d4dcf0f61573d45148b3a40` | PASS |
| Preserve supported/rejected heldout populations | H32 84/84 qualified/support; H64 167 qualified, 168 supported/retained | PASS |
| Preserve heldout joint-frame qualification | H32 72/72; H64 143/144 | PASS |
| Qualified heldout error <= 10% and exact predicted counts | H32 max 6.703928356%; H64 max 4.569892473%; count mismatches 0 | PASS |
| Seven candidates and paired count files per case | 7 partitions, 14 duration/count files each; no heldout training IDs | PASS |
| Active 1/1 must not be fabricated as measured | Measured source key set exactly `(1,0),(6128,6128)` in each case; completed isolation audits reject 1/1 | PASS |
| Author artifacts remain unchanged | 78 author-owned retained files unchanged across successful verification | PASS |

## Worst qualified operator observations

These are maximum-relative-error observations, not maximum-absolute-error observations. Values are milliseconds; relative errors are percentages.

| Case/operator | Actual | Predicted | Absolute error | Relative error |
| --- | ---: | ---: | ---: | ---: |
| H32 gating | 0.5128639936447144 | 0.5155839920043945 | 0.0027199983596801758 | 0.530354713% |
| H32 topk | 0.0157445 | 0.016800000000000002 | 0.0010555000000000009 | 6.703928356% |
| H32 GEMM | 1.3975200057029724 | 1.4097599983215332 | 0.012239992618560791 | 0.875836666% |
| H32 quantize | 0.0020965000000000003 | 0.0020324999999999996 | 0.00006400000000000069 | 3.052706892% |
| H64 gating | 0.00304 | 0.0030826666666666663 | 0.000042666666666666114 | 1.403508772% |
| H64 topk | 0.04708800092339516 | 0.045104000717401505 | 0.0019840002059936523 | 4.213388054% |
| H64 GEMM | 1.3280959725379944 | 1.3370608661485754 | 0.00896489361058106 | 0.675018507% |
| H64 quantize | 0.001984 | 0.002074666666666667 | 0.00009066666666666685 | 4.569892473% |

H64's rejected active topk remains supported but unqualified: actual 0.04713600128889084 ms, predicted 0.045104000717401505 ms, absolute error 0.002032000571489334 ms, relative error 4.310931169%, CV 13.066789307%, std 0.006346069147219129 ms, 12 kernels. This observation contributes no qualified-accuracy pass. No actual duration is zero; relative error would be undefined for zero actual, never assigned a replacement denominator.

## Final cache audit receipt check

Executed as a separate cheap saved-JSON comparison, not an estimator run:

```python
from pathlib import Path
import json
p = Path('task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02')
r = json.loads((p / 'admission_confirm02/verification05.json').read_text())
a = json.loads((p / 'h200_32/candidate_audit02.json').read_text())
for entry in a['source_target_count_proof']:
    assert r['cases']['h200_32']['candidate_file_sha256'][Path(entry['model_path']).name] == entry['model_sha256']
assert a['original_estimator_state_unchanged'] and a['duration_count_identities_and_prefill_role_verified']
b = json.loads((p / 'h200_64/cache_identity02.json').read_text())
for entry in b:
    assert r['cases']['h200_64']['candidate_file_sha256'][Path(entry['path']).name] == entry['sha256']
c = json.loads((p / 'h200_64/cache_copy_state02.json').read_text())
assert len(c) == 14 and all(e['independently_serialized_attributes_equal'] for e in c)
```

Command: `timeout 60s /usr/bin/python3 -B - <<'PY'` with the code above (actual call used equivalent spacing and printed the result). Exit 0: H32 seven current duration hashes and H64 fourteen current duration/count hashes match final author audit records; saved estimator/identity state checks pass. No pickle loading or model execution. Duration-copy byte differences are allowed by the inspected existing pair writer; state/lookup/support identities, not arbitrary original-pickle byte identity, decide preservation.

## Auxiliary-reader failures and correction

The first three executions of this subtask's optional reader exited 1. Logs are retained as `verification02_failure.log`, `verification03_failure.log`, `verification04_failure.log`; corresponding output JSON files are empty. Each used the same command skeleton above with output labels 02,03,04.

Observed causes: the reader incorrectly required `duration_statistic` and `feature_columns` in default expert measurement identities, then required `frontier_commit` in H64's export receipt. H32 and H64 receipts have different optional extensions; H64 exposes declarations in `export_identity02.json`. These are auxiliary-reader assumptions, not failed measurements, changed native bindings or candidate defects. The expert target is already explicitly median in the candidate partition and the existing trainer uses that default; source identity is explicitly checked in all seven partitions. The corrected reader stopped imposing a new common optional-metadata schema. A separate inspection also hit `KeyError: pricing_partitions` before revealing H64 receipt keys; the subsequent key-only inspection confirmed that field is not part of its export receipt.

`check_progress02.md` identified D2 retry drift before the final check; its correction was applied. No author output, source, policy, cache, fit or candidate admission was modified to accommodate the reader.

## Verification limits

This result verifies saved local artifacts and consumes completed author estimator/support audits plus primary native-integrity/cloud-retention receipts. It is not a fresh inference, source regression, raw-cloud trace replay, full current Simulator coverage, routing acceptance or clean G/E evaluation. Those remain separate downstream work. No core/source/cache changes, parent task-record changes, delegation, commit, GPU/platform/cloud/SSH/network access or runtime publication occurred.

# Qualified DECODE models: saved-result numerical review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete both original saved-result audits without repeating model fitting, predictions or support queries. |

Codex in the current session executed the saved independent-reviewer script against frozen core `359e142a919d0f785e340ccbd30e97a9bbc0be11`. The delegated numerical reviewer exited with HTTP 429; that unavailable execution is not counted as a review pass. The current audit verifies saved arithmetic, original actual/quality retention, complete generation identities, selected cache metadata and unchanged originals. It does not generate new predictions or establish full schedule support.

| Case | All heldout | Quality qualified | Qualified and supported | Maximum relative duration error | Count mismatch | Fitted partitions | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| h200_32 | 756 | 738 | 738 | 4.543968% | 0 | 63 | PASS |
| h200_64 | 1176 | 1145 | 1135 | 7.347796% | 0 | 49 | PASS |

All 1,932 DECODE heldout rows remain, including 49 CV-rejected observations. H20064 uses the selected 1,008 old non-width64 and 168 new-width64 observations; the old width64 actuals do not enter this result. Its ten qualified unavailable/rejected outcomes remain explicit. H20032 has no unsupported qualified heldout. No heldout row enters training, and no original supervisor is restarted.

The original `decode_saved_review.py` failed before emitting results because `int("0.0")` cannot parse the integral decimal spelling retained by pandas in the original CSV rank field. The separately retained `decode_saved_review02.py` accepts only finite integral Decimal values, rejects fractional/non-finite fields, and preserves every evidence field. Both corrected audits complete with status PASS and empty finding lists. Original scripts and failure logs remain in `evidence/d31_qualified_moe_inputs_20261031/decode_review01/`.

Commands, run from `/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031` with runtime Python 3.10.6:

```sh
ulimit -Sv 31457280
export PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031 TMPDIR=/data/ycfeng/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/numerical_review01/decode_saved_review02.py h200_32 > /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/numerical_review01/decode_h200_32_review02.log 2>&1
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/numerical_review01/decode_saved_review02.py h200_64 > /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/numerical_review01/decode_h200_64_review02.log 2>&1
```

The initial commands are the same with `decode_saved_review.py` and `review01.log`, and exit 1 at the recorded conversion. The corrected script is parsed and its accepted/rejected spellings checked before the run. Actual, predicted, absolute and relative errors, row-level origin checks, cache digests and immutability metadata are retained in the two review JSON files. Relative errors are reported only where the saved actual is nonzero.

Together with the already completed four PREFILL reviews, all six unchanged-feature qualified baselines are complete: 2,310 heldout rows, 2,219 qualified and 2,202 qualified/supported; maximum qualified error 7.347796%, count mismatch zero, 138/140 partitions available. This does not admit the physical-gate candidate, actual position-priced schedule or G/E.

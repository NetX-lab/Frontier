# D31 Item 2b candidate support on the recorded balanced schedule — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Close both original support02 runs; review every saved query/group transition and trace removed source keys to whole-frame exclusions. |

Both original support02 runs and the saved-result review are complete. Support remains **INSUFFICIENT_EVIDENCE**. The complete input groups are unchanged, so this result does not admit position routing or a new G/E result. The six candidate numerical reviews and 77/77 fidelity are reused without rerunning them.

## Observed results

| Case | Queries | Previous supported | Candidate supported | Gained queries | Supported to missing | Complete groups before / after | Missing feature keys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H20032 / TP8 DP2 EP16 | 151,578 | 151,142 | 150,925 | 426 | 643 | 3,348 / 3,348 | 19 |
| H20064 / TP8 DP4 EP32 | 292,824 | 291,029 | 289,871 | 1,747 | 2,905 | 2,432 / 2,432 | 10 |

The remaining incomplete groups are261/3609 and1054/3486. No group changed from complete to incomplete or from incomplete to complete. All444,402 query geometries match the saved original evidence; native bindings have zero changes. All138 selected model sources and their symlink targets match the reviewed receipts. Neither audit fitted a model or executed a predictor query.

Every newly supported query is a DECODE KERNEL_ONLY `moe_gating_linear` query. Every supported-to-missing query is `moe_gating_routing_topk` or `moe_input_quantize`: their physical/live feature schema is unchanged. Fourteen H20032 and six H20064 source-key checks show the original exact key exists in the old selected model, is absent from the selected candidate model (or its paired partition is absent), and every matching original physical frame was excluded from the qualified whole-frame export. The review retains each excluded original frame ID, selected old/candidate model identity, export receipt and query count.

This support comparison includes an input change: the previous support used independently admitted operator rows, whereas the candidate consumes the reviewed whole-frame qualified inputs. It is not a code-only A/B comparison. The evidence explains the lost source keys and does not authorize restoring excluded rows, changing CV admission, or treating numerical fit success as schedule coverage.

The missing keys, including PREFILL, width64 live15/live11 and source96 keys, are retained in full. The BF16 live11 direct-accuracy and global all-dummy limitations remain. No closed CV diagnostic, original model fit, original support query, or fidelity baseline is restarted.

## Execution and checks

- Source worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031`, clean `cabcff41ad79be34adff4e971288e26a717f5b36`.
- Runtime: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python3.10.6; scratch in `/data/ycfeng/tmp`; `ulimit -Sv 31457280`.
- Original support wrapper: `/data/ycfeng/tmp/d31_gate_physical_20261031_01/run_support02.py`; original child command and environment are retained in the state and wrapper artifacts. Both children exit0. H20032 finishes at15:44:07.142807Z and H20064 at15:45:15.731782Z on October31. Both original tool sessions88796/25262 have been consumed; their PIDs are no longer live.
- The original first H20064 failure before queries remains in its earlier evidence. The actual generation02 entry changes only the one verified collective-CSV path; both command-relocation receipts pass. No original inventory is edited.
- Review: `/data/ycfeng/tmp/d31_gate_physical_20261031_01/review_support03.py`. The prepared generation02 draft's assumption of unchanged non-gate outcomes was corrected before execution. That draft is not counted as a failed or passing review.

The two saved-result audits run concurrently, once per case:

```bash
ulimit -Sv 31457280
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o noclobber
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B \
  /data/ycfeng/tmp/d31_gate_physical_20261031_01/review_support03.py h200_32 \
  > /data/ycfeng/tmp/d31_gate_physical_20261031_01/saved_support_review03_h200_32.log 2>&1
```

The second command differs only in the final case argument and log basename, both `h200_64`. Both exit0; the reviewer is the current Codex session, and no independent external review is claimed.

| Check | Passing condition | Actual | Result |
| --- | --- | --- | --- |
| Complete source run | COMPLETE, exit0, full query count | Both complete with all151,578/292,824 queries | PASS |
| Saved geometry and binding | Every original query geometry and supported binding retained | 444,402 identities, zero binding changes | PASS |
| Selected model provenance | Every selected model SHA and target match reviewed source | 75 H20032 +63 H20064 | PASS |
| Full group transition review | Every saved group and failure count matches original/candidate queries | 3,609 +3,486 groups; complete sets unchanged | PASS |
| Supported-to-missing attribution | Original exact key exists; no matching original frame remains in qualified export | 20 key checks explain all3,548 queries | PASS |
| Missing-key inventory | Complete counts agree with saved summaries | 19 /10 keys;653 /2,953 missing queries | PASS |
| Canonical position-priced coverage | Actual position-priced schedule fully in domain | Not executed by this support command | PENDING |
| Routing switch and clean G/E | Coverage/review and new clean request metrics | No new reading | PENDING |

## Evidence and next action

`evidence/d31_gate_physical_20261031_01/support_entry03/` retains30 files,6,383,935bytes: both complete compressed query files, every group transition, model/command receipts, exact review source, missing-key records, source-frame exclusions and review logs. `evidence_receipt01.json` verifies content and SHA256 equality for every retained file. Inputs and models are not copied or modified.

The exact-config normal initializer is the current next prerequisite. Its first diagnostic-recording attempt fails before fitting because a wrapper parameter name differs from the production keyword. Both original failures are retained with zero fits. Generation02 uses the correct signature and fresh `normal_init02` output directories for the two cases; it is running through the unmodified normal manager, with four training workers and no hash or model-name override. This generates the needed production cache under the already selected options, rather than repeating standalone finite-model reviews.

After initialization, inspect actual position-priced demand and obtain the routing review before clean G/E. G remains w01_q2 at8/14 for the10% gate; E remains exploratory14/14, maximum5.36%. Queue2 stays adopted, cadence stays off and collective B stays unadmitted. D31.10 remains mandatory: whole-step timing tables are diagnostic only.

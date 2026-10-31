# D31 Item 2b L2 candidate selection review — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Review the persisted 169-observation L2 candidate, preserve sampling and native-source findings, and defer the unused DECODE CUDA_EVENT family issue. |

## Reviewer, scope, and decision

Reviewer: OpenAI Codex, the user-requested independent reviewer for the D31 numerical decision. This record covers the concrete frozen L2 candidate and its filtering script. It does not grant production admission, validate full predictor training, publish prices, switch routing, or review the separate MoE analyses.

**Decision: the candidate freeze is valid for its stated scope.** No unresolved defect was found in the persisted filtering. All 169 retained operator observations are recoverable by the unchanged Step operator selector, with exact row-index and token matches. The 94 CV failures and one additional mixed embedding observation are excluded. Of the 169 candidates, 101 belong to currently observed role/measurement families; 68 DECODE CUDA_EVENT candidates are retained but parked.

The earlier shared-family omission at DECODE CUDA_EVENT width 2 is outside the currently observed calibration path. Park it without a core edit. Complete training and consumed-shape support remain unverified; the candidate alone is insufficient for a new numerical input generation or price publication.

Only this review record is written. No source, candidate, task plan, progress file, or other record is changed. No files are staged or committed. No GPU, platform, authentication, SSH, broad test, training fit, or predictor cache write is performed.

## Requirements and inspected artifacts

Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`.

Task: `task_memory/task_2026-10-15_step5_preview_h800`.

Evidence root: `/data/ycfeng/tmp/d31_direct_profiling_20261031_01`.

Requirements and prior records:

- `requirements.md:107–115`: the October 31 continuation replaces the Pi dependency and requires Codex review at numerical decisions.
- `requirements.md:174–176`, D31.5: within-run CV at most 5%; an independent second median is diagnostic and does not block admission.
- `requirements.md:200–207`, D31.10: operator-derived prediction inputs; no measured whole-step time table may establish prediction accuracy.
- `plan.md:196–202`: preserve original measurements and establish native samples and actual coverage before new inputs, routing, and clean G/E.
- `design_2026-10-29_item2b.md:420–461` and `review_2026-10-30_item2b_l2.md`: eviction inside existing linear repeats; preserve outer embedding/residual setup, measurement boundaries, statistics, and actual duration/count evidence.
- `test_report_2026-10-30_item2b_l2_linear_stage.md`: stages derived from H20032 source widths do not establish complete H20064 or later position-priced schedule demand.

| Artifact relative to evidence root | SHA-256 |
| --- | --- |
| `select_l2_candidates01.py` | `7cbe92b5cd7ae031beb0173bdcfdbb8f235aff630f3bbb264943cb71056bacba` |
| `l2_candidates01/selection.json` | `11bfcc8e9c0ccc516deabe5bbcb1ddb6197b746ee7ecc76ee155e21e87b6f7be` |
| `l2_candidates01/observations.json` | `ffbf8b0979b21f141ded09005230a990dd7f9966393c0c1320f28809f2d37d93` |

| Candidate CSV relative to evidence root | Physical rows | Retained observations | SHA-256 |
| --- | ---: | ---: | --- |
| `l2_candidates01/prefill/linear_op.csv` | 4 | 16 | `dd6ee03e7d0ed26a6c66a016dc88668ca40f95b627395ff343b77a37e7e50c4d` |
| `l2_candidates01/prefill/linear_op_kernel_only.csv` | 4 | 17 | `df2780e577b56dd1bf50e5eab1fb1a7d066b529d424ea9e3dc35d31d988323de` |
| `l2_candidates01/decode/linear_op.csv` | 18 | 68 | `c440f73e57fe980767f3d462960c1097771763ef4f401795e0e4fae1f6e05741` |
| `l2_candidates01/decode/linear_op_kernel_only.csv` | 18 | 68 | `a713cecca5ea4a6ea4bde9b8d8640beb6248f7a5d91682411bd55cc7f33d6b98` |

Corresponding original CSV paths/hashes are in `l2_candidates01/selection.json` and `results/item2b_l2_linear_{prefill,decode}_20261030_01/collection.json`. All four original and candidate hashes were independently recomputed and matched. Also inspected: `l2_quality01.json`; `/data/ycfeng/tmp/d31_l2_linear_20261030_01/{prefill,decode}/stage/manifest.json` and frozen producer/timer/L2 source; and the two original `/data/ycfeng/tmp/d31_inventory_20261030/h200_{32,64}_coverage01/coverage_summary.json` files.

Coverage-summary inspection was limited to role/measurement partition counts and existing status fields. No MoE fitting, support analysis, or evidence collection was repeated.

## Findings and disposition

### F001 — P1 sampling limitation, resolved by candidate exclusion

`frontier/profiling/linear_op/linear_op_impl.py:1162–1178` invokes the same timed embedding once before the repeat loop and again after eviction within every repeat. `linear_op_wrapper.py:80–91` selects 20 internal repeats for RECORD_FUNCTION and one for CUDA_EVENT; `:238–256` executes 20 event-timed forwards after clearing warmup statistics.

Consequently, each of the 11 CUDA_EVENT embedding observations has 40 samples: 20 outer setup calls without an immediately preceding explicit eviction and 20 calls after eviction. Each of the 11 KERNEL_ONLY embedding observations has 21 samples: one outer setup call and 20 calls after eviction. The other 242 operator observations have exactly 20 samples.

`timer_stats_store.py:38–51` and `record_function_tracer.py:164–173` count actual observations. A KERNEL_ONLY `kernel_count` describes one invocation, not the sample count. This difference is not a duplicate collector record and cannot be repaired by changing count or dividing a median by two.

Twenty-one embedding observations fail CV. The remaining PREFILL/KERNEL_ONLY embedding at 6128 tokens has CV 2.2505% but still includes the outer setup call. The candidate excludes all 22, including that extra CV-passing observation. Therefore 170 CV-passing originals become 169 candidates; the union of exclusions is 95, not 94 plus 22 disjoint exclusions.

`select_l2_candidates01.py:24–38` records overlapping reasons and clears rejected statistics. Its exact-20 check is appropriate for these concrete non-embedding samples; it does not establish a new universal D31 admission rule.

Disposition: preserve original measurements and reasons. Do not call mixed embedding summaries uniformly evicted. Future embedding recovery needs actual sample/trace separation or a corrected boundary for consumed shapes; it does not justify rerunning valid operators.

### F002 — Filtering PASS; operator selection is narrower than training

The script verifies original hashes, reads with `float_precision='round_trip'`, blanks all rejected `time_stats.<operator>.*` cells, removes only their typed-contract entries, persists CSVs, and re-reads them through `step5_operator_training_rows` (`select_l2_candidates01.py:18–55`). Independent comparison established:

- All 44 physical rows remain in their original order.
- All 1,452 non-statistic metadata/provenance cells, excluding the intentionally edited typed-contract column, are textually unchanged.
- All 1,099 retained numeric statistic cells equal their original parsed values.
- All 617 excluded statistic cells are blank.
- Each retained typed-contract entry equals its original entry; each rejected entry is absent.
- The 48 recorded operator checks agree with persisted files. Independent selector replay verified exact row indices and tokens, not just totals.

| Role | Measurement | Original observations | Original CV passes | Candidates | Excluded |
| --- | --- | ---: | ---: | ---: | ---: |
| PREFILL | CUDA_EVENT | 24 | 16 | 16 | 8 |
| PREFILL | KERNEL_ONLY | 24 | 18 | 17 | 7 |
| DECODE | CUDA_EVENT | 108 | 68 | 68 | 40 |
| DECODE | KERNEL_ONLY | 108 | 68 | 68 | 40 |
| Total | Both methods | 264 | 170 | 169 | 95 |

The original evidence has 264 positive, finite, internally ordered summaries. All 132 original KERNEL_ONLY observations have positive integral per-call kernel counts. Actual exclusion-reason totals are `cv=94`, `sample_count=22`, and `embedding_outer_setup_not_evicted=22`; none is excluded for invalid duration statistics or kernel counts.

Blanking only a rejected median is insufficient. `step5.py:579–623` selects typed observations and rejects invalid selected durations before generic fit NaN filtering. For explicit stage boundaries, a surviving count or typed entry can also select the rejected row. The candidate removes all sources of accidental selection. The earlier read-only median-only counterexample correctly failed with `Step step5_ffn_merge requires positive finite duration coverage: time_stats.step5_ffn_merge.median`.

CUDA_EVENT kernel-count absence is not a blocker: `step5.py:624–632` requires counts for KERNEL_ONLY and permits event tables without them. The candidate preserves methods and borrows neither counts nor durations across methods.

Disposition: retain `CANDIDATES_FROZEN_NOT_PUBLISHED`. False flags `trainer_consumption_verified`, `price_publication`, and `routing_switch` accurately describe the evidence. Do not replace originals or claim successful training or prediction support from selector success.

### F003 — Native-source identity PASS; L2 execution remains bounded evidence

The earlier bounded review compared all 44 rows' native facts with sealed installed-source receipts: 526 import facts and three Step norm callable facts per row, zero mismatches. Native-source and derivation receipt hashes matched frozen stage files. Runs record H200, the pinned derived image, source revision `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`, and model-config SHA-256 `e535c5c9e6385e5c39d55daf346fc0b42dd93496bf5e540ea442168b2524bb63`.

This continuation rechecked equality of current source, PREFILL stage, and DECODE stage for seven producer/timer/L2/tracer files plus model config: eight of eight matched. Files: `linear_op_impl.py`, `linear_op_wrapper.py`, `device_timer.py`, `cuda_timer.py`, `timer_stats_store.py`, `l2_cache.py`, `record_function_tracer.py`, and the Step model JSON. Candidate provenance cells are unchanged, so filtering introduces no new native identity.

PREFILL fingerprint `9e6ce04f1e0598d6` and DECODE fingerprint `e17ab1ad97d16162` differ because native shared facts include distinct profile generations (`runtime_identity.py:277–290`). No software-stack discrepancy was found.

`profiling/common/l2_cache.py:8–18` allocates a reusable byte buffer twice the actual device L2 size and returns its untimed sum. `GPTModel.forward` submits eviction before each repeated embedding/block invocation. General timer/tracer boundaries exclude eviction from operator statistics. This supports reviewed per-repeat ordering; it does not claim that every subsequent operator begins with independently cold L2.

There is no independent L2 flag in CSVs. Preserve generation, source, manifest, and receipt bindings; do not relabel old measurements or strip provenance. Actual device allocation, eviction effectiveness, and raw GPU trace ordering were not re-observed. Large native provenance and traces were not reread in full during this continuation.

### F004 — P2 shared-family coupling, deferred on the observed path

The shared-family loader selects its initial frame using `share_expert_up_proj` and reuses it (`prediction_family_trainers.py:432–497`; typed filtering at `profiling_dataframe_loaders.py:160–180`). DECODE CUDA_EVENT width 2 has no accepted shared up projection, while shared down projection (CV 3.8897%) and activation (CV 4.4157%) remain accepted. That batch-loading path would omit those two observations.

Original coverage summaries independently confirm actual families by summing `supported + missing` over partitions:

| Original inventory | DECODE KERNEL_ONLY | PREFILL CUDA_EVENT | PREFILL KERNEL_ONLY | DECODE CUDA_EVENT |
| --- | ---: | ---: | ---: | ---: |
| H20032 | 129,816 | 72 | 36 | 0 |
| H20064 | 275,280 | 288 | 72 | 0 |

These are query counts and family-presence evidence, not new support or accuracy results. Both summaries mark canonical position-schedule coverage and price publication false. SHA-256: `07d12f8014f779044dd5799143cc2662faf4244a0beccbb5b62cd7044046b5ea` (H20032), `6fdde9e1cea6080700a217334e7d2d9bf99f2e6daa6b9822bce6e9ac671cc6df` (H20064).

Disposition: park DECODE CUDA_EVENT, including its width-2 shared observations and missing dense down-projection measurements. No core edit or GPU rerun is justified by this omission on the observed path. Its 68 observations remain valid candidates, not verified consumed inputs. Current observed families contain 101 retained candidates (16 + 17 + 68).

## Remaining consumed-family gaps and next action

The table lists excluded measured points within observed role/measurement families. It describes missing accepted observations in this candidate, not a requirement to reprofile every point. A fitted operator model may support a point from other accepted measurements; this has not been verified. Embedding is required only if the proposed path consumes its standalone metric.

PREFILL profiles cover `{1,6128}` tokens; DECODE profiles cover `{1,2,4,8,16,24,32,40,48}`. Replicated memory/norm/merge contracts use TP1; dense/shared FFN use TP8 with effective widths 13824/1536. Preserve these contracts; a matching scalar TP does not authorize mixing families or widths.

| Operator | PREFILL CUDA_EVENT excluded tokens | PREFILL KERNEL_ONLY excluded tokens | DECODE KERNEL_ONLY excluded tokens |
| --- | --- | --- | --- |
| `emb` | 1, 6128 | 1, 6128 | 1, 2, 4, 8, 16, 24, 32, 40, 48 |
| `input_cast` | None | None | 1, 32 |
| `final_residual` | None | None | 1, 2, 8, 24, 40, 48 |
| `input_layernorm` | None | 1 | 1, 2, 4, 8, 40 |
| `post_attention_layernorm` | None | 1 | 1, 2, 4, 8, 40 |
| `step5_ffn_merge` | 1 | 1 | 4, 8, 16, 24, 32 |
| `mlp_act` | 1 | 1 | 24, 40 |
| `mlp_down_proj` | 1 | None | None |
| `share_expert_up_proj` | 1 | None | None |
| `share_expert_down_proj` | 1 | None | None |
| `share_expert_act` | 1 | 1 | 1, 2, 4, 16, 24, 48 |

`mlp_up_proj` has no excluded point in these families. DECODE KERNEL_ONLY dense/shared projections all pass; its other failures concern listed norms, activations, stage operations, merge, and optional embedding.

Remaining blockers to a numerical input generation:

1. **Full training and supported queries.** Selection passed; full family training, cache identity, paired count models, and prediction support were not exercised against filtered inputs. Several PREFILL operators retain only 6128 tokens, so this supplement alone does not establish enough points for existing cross-validation or support for the one-token tail. Use compatible, already accepted operator measurements; do not insert a rejected tail point or change its method to make training pass.
2. **Actual linear physical-width demand.** Family summaries count MoE query partitions and establish method presence, not a complete linear target-shape join. Both L2 manifests derive widths from H20032 and mark canonical position-schedule coverage false. H20064 and a later position-priced schedule need their actual linear physical-width/support check. Do not infer complete coverage from role/method totals or guess a missing linear width from a gathered MoE count.
3. **Only unsupported consumed shapes justify new measurements.** Keep the candidates frozen, park DECODE CUDA_EVENT, and let the main agent finish separate PREFILL evidence and its numerical-generation proposal. Join consumed operator/method/TP/width tuples against accepted inputs and fitted support; identify the smallest unsupported set. Recover retained raw traces for consumed embedding if useful; aggregate event statistics cannot isolate the outer setup call. Reprofile only remaining unsupported consumed shapes when necessary. No blanket L2 rerun, second-median campaign, whole-step table, or unrelated core cleanup is justified.

Separate MoE paired-input/support failures remain owned by the main agent; this report does not review or waive them. Pi authentication and absent CUDA_EVENT kernel counts are not blockers under current decisions/contracts.

## Verification and limits

Audits were read-only Python supplied on stdin. No audit script, cache, raw log, or second report was written. The standard-library audit used `/usr/bin/python3`, `csv.DictReader`, `csv.field_size_limit(64 * 1024 * 1024)`, small contract/ledger JSON parsing, SHA-256, and per-cell assertions for hashes, row order, unchanged provenance/accepted values, cleared exclusions, contract pruning, and totals.

The persisted-selector replay ran from the repository root with the following command and equivalent expanded inline logic:

```bash
env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B - <<'PY'
from pathlib import Path
import json, sys
import pandas as pd
from frontier.config.model_config import BaseModelConfig
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.types import MeasurementType
base = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/l2_candidates01')
selection = json.loads((base / 'selection.json').read_text())
ledger = json.loads((base / 'observations.json').read_text())
config = BaseModelConfig.create_from_name('stepfun-ai/Step-5-Preview')
total = 0
for record in selection['files']:
    path = Path(record['candidate_path'])
    role = path.parent.name.upper()
    method = (MeasurementType.KERNEL_ONLY if 'kernel_only' in path.name
              else MeasurementType.CUDA_EVENT)
    frame = pd.read_csv(path, float_precision='round_trip')
    actual_total = 0
    operators = sorted({row['operator'] for row in ledger
                        if row['role'] == role and row['method'] == method.value})
    for operator in operators:
        expected = sorted((row['row_index'], row['num_tokens']) for row in ledger
                          if row['role'] == role and row['method'] == method.value
                          and row['operator'] == operator and row['candidate'])
        if not expected:
            assert all(operator not in json.loads(value)
                       for value in frame['typed_operator_contracts'])
            continue
        partitions = step5_operator_training_rows(
            operator, frame, dict(step5_generic_compute=config,
                                 cluster_type=role, input_file=str(path)), method)
        actual = sorted((int(index), int(row['num_tokens']))
                        for selected, _ in partitions
                        for index, row in selected.iterrows())
        assert actual == expected, (role, method, operator, actual, expected)
        actual_total += len(actual)
    assert actual_total == record['selected_observations']
    total += actual_total
    print(role, method.value, actual_total)
assert total == 169
print('TOTAL', total, 'Python', sys.version.split()[0], 'pandas', pd.__version__)
PY
```

Expected and observed: PREFILL CUDA_EVENT 16, PREFILL KERNEL_ONLY 17, DECODE CUDA_EVENT 68, DECODE KERNEL_ONLY 68; total 169. **PASS**, exit 0, Python 3.10.6, pandas 2.3.3. The model configuration emitted its existing experimental-Step-profile warning; no selector failed. No fit or cache write occurred. Current/frozen source equality: eight of eight files **PASS**. Partition totals matched all six supplied counts **PASS**.

The producer script was inspected, not executed again; its writes would create or rewrite candidate artifacts. No broad tests ran. This review supplies no new simulation prediction, relative-error result, GPU timing, trace validation, completed price generation, or G/E accuracy verdict.

The first report-writing command was rejected by the shell before execution because its outer heredoc delimiter also appeared in the embedded example. No file was written by that attempt. A distinct outer delimiter resolved the writer error; no measurement or selector check was repeated.

The check-progress self-check covers this bounded continuation only. Candidate comparison, exact selector replay, source equality, observed-family confirmation, and this record advance the requested review. D1–D7 show no execution drift; no scope/acceptance change is required. The next route is the main agent's numerical-generation proposal and consumed-shape/training validation. D31.5 and D31.10 were reread before completion.

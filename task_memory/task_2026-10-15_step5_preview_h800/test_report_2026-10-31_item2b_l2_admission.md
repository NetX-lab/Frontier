# D31 Item 2b L2 candidate admission — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Freeze169 candidates, exclude mixed embedding measurements, and record independent selector review and remaining trainer requirements. |

## Result and review

Candidate selection PASS; full trainer consumption and numerical input publication remain pending. Independent Codex review_2026-10-31_item2b_l2_admission.md accepts the persisted filtering with no unresolved candidate defect. Four original CSV hashes and44 physical rows reconcile;264 operator observations are retained in the ledger. Of170 CV passes, one additional mixed embedding observation is excluded, leaving169 candidates and95 exclusions. All22 embedding observations are excluded: their counts40/21 mix an outer setup invocation with per-repeat calls and cannot supply the reviewed L2-evicted metric.

| Role/family | Candidates | Current observed family |
| --- | ---: | --- |
| PREFILL CUDA_EVENT | 16 | Yes |
| PREFILL KERNEL_ONLY | 17 | Yes |
| DECODE CUDA_EVENT | 68 | No, parked |
| DECODE KERNEL_ONLY | 68 | Yes |

The persisted selector validates169 observations through48 operator/family checks. Rejected operators have every time_stats.<operator>.* field cleared and their typed contract removed; accepted measurements and provenance remain unchanged. Native source identity is preserved. CUDA_EVENT lacks exported kernel counts under the existing linear timer; KERNEL_ONLY requires positive integral counts and132/132 original observations pass that requirement. Families are never combined by borrowing timings or counts.

The shared-family initial-operator filter would omit two accepted DECODE CUDA_EVENT width2 observations. Original H20032/H20064 source demands use zero DECODE CUDA_EVENT queries; the reviewed action is to defer this core change. Only101 candidates belong to observed families. Some PREFILL operators retain only6128 tokens, so supplement selection alone does not establish training or one-token support. Verify unchanged trainer consumption with compatible qualified inputs and actual physical-width demand before a new input generation; measure only remaining unsupported consumed tuples.

## Commands, artifacts, and limits

```bash
ulimit -Sv 31457280
export PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 120s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/select_l2_candidates01.py
```

The original run completed at2026-10-31T04:19:42Z; do not rerun it into the existing immutable directory. Python3.10 runtime, source16d83e79-equivalent. The actual candidate path and source/candidate SHA256 are in evidence/d31_item2b_l2_admission_20261031/selection.json; per-observation accepted/excluded reasons and measured medians are in observations.json. The reviewer independently replays exact row-index/token selection and checks unmodified accepted/provenance cells. No new E2E prediction was run, so this report has no predicted-versus-native E2E values. Full trainer work is separate and pending.

Candidate CSVs are temporary unpublished inputs under /data/ycfeng/tmp/d31_direct_profiling_20261031_01/l2_candidates01/{prefill,decode}. Raw native inputs remain archived at the original personal-cloud profiling paths. No core change, price publication, routing switch or default fidelity rerun occurred.

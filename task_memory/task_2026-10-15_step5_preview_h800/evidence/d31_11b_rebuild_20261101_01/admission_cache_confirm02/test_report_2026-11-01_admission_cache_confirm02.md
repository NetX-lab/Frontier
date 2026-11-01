# Admission/cache confirmation verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record the executed no-fit key/loader and heldout arithmetic checks. |

Task ID: `D31.11b-admission-cache-confirm02`.

The exact commands, Python/package versions, environment, expectations, retained errors, results and limitations are in [`recommendation02.md`, Verification and limits](recommendation02.md#verification-and-limits). The executed scripts and outputs are retained beside this file; `retained_index02.json` records their source paths and SHA256 values.

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| clean604 source | Exact HEAD and empty status | 604385e0447c5d8bbe177ca941439f8b5b8b9a93; empty before/after | PASS |
| Four exact KO partition keys under original options | Equal duration/count names and canonical markers | 4/4 pairs; 8/8 pkl SHA values unchanged | PASS |
| Current load_case | Policy agreement, all original partitions paired, no heldout overlap | 126 partitions, 2058 observations, zero pairing errors/overlap | PASS |
| New single-kernel observations | Exact R2, 20 samples, separate raw/selected populations | 781 rows; 712/69 raw, 567/55 selected; training std max 0.548575 µs | PASS |
| Saved heldout arithmetic | Same actual/prediction/absolute/relative values, no count mismatch | 2058 rows; maximum errors 1.515823%, 4.470881%, 2.596544%, 9.090909%; count mismatch 0 | PASS |
| KO with changed prior normal-init options02 | Determine whether old filenames still match | Four different duration keys; only two input-path fields changed | FAIL for unconditional exact-reuse claim; counterexample verified |
| No-fit/no-write execution | No estimator creation, fits or cache writes | 0/0/0; key check exit 0, 7.480 s, peak RSS 363260 KiB | PASS |
| Cgroup scope availability | Scope starts | System auth required; user bus missing; neither executed Python | UNAVAILABLE |
| Bound small-shard execution | ≤30 GiB, within 60 s | Enforced RLIMIT_AS/ulimit, peak RSS about 355 MiB, 7.480 s | PASS; cgroup enforcement not verified |
| Runtime/coverage/routing/clean G-E | Independent actual evidence required | Not executed in this authorized slice | UNVERIFIED |

Absolute/relative worst-case pairs with units are in `numerical_check03.json`; relative error is undefined for zero actual values (none among these 2058 rows). No prior B workload, full support check, runtime wave or raw CSV hydration was repeated.

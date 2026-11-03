# D31.12 routing effect estimate and balanced clean G/E on the frozen source

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | Addendum: the routing top-k kernels, not compared in this estimate, add about 0.72 ms per step on G and 0.71–0.86 ms on E under `position_cyclic`; the corrected G switch effect is about +2.0% (+2.7% with kernel gaps). C3 still follows. |
| 2026-11-02 | Record the CPU-only routing effect estimate, the ge07 profile failure and the ge08 launch. |
| 2026-11-02 | Record ge08 E (PASS) and G (FAIL, 2/14), the TPOT gap budget, and the native G PREFILL slowdown that overlaps the previous request's KV transfer. |
| 2026-11-02 | Correction: the KV-pull interference inference in the G TTFT section is withdrawn; host-probe measurement shows a PREFILL device backlog (`test_report_2026-11-02_ttft_prefill_wait.md`). |

## Purpose

D31.12 (`requirements.md`): before any source change, estimate how much switching Frontier's
MoE routing from `balanced` to `position_cyclic` would change DECODE TPOT, and compare it with
the G (`h200_64`) `w01_q2` TPOT gap of about 10% (Frontier fast). Decision rule: much smaller
than the gap selects C3 (balanced G/E only); close to 10% makes C1 worth doing, still subject to
YC's go-ahead. In parallel, run the balanced clean G/E on the frozen source `604385e0`.

## Routing effect estimate

Script: `evidence/d31_12_routing_estimate_20261102/estimate01.py`; outputs `h200_64.json` and
`h200_32.json` in the same directory. Command, per case, from the frozen source:

```bash
cd /data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
ulimit -v 31457280
PYTHONPATH=$PWD OMP_NUM_THREADS=1 timeout 2400s \
  /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  /data/ycfeng/tmp/d31_routing_estimate/estimate01.py <case> /data/ycfeng/tmp/d31_routing_estimate/<case>.json
```

Python 3.10.6 (`frontier-runtime-py310-d29-20261025`); about 7 min per case; CPU only.

Method:

1. Decoding set. The native per-token timestamps of the formal and warmup requests of the three
   formal repetitions (`client_requests.jsonl` of `h200_64_sweep02` and `h200_32_sweep03`) give,
   every 25 ms of each formal window, the requests between their first and last token and each
   request's context length (6144 + tokens generated − 1).
2. Expert counts with Frontier's own functions from the frozen source: `position_cyclic_expert_counts`
   over one `TokenInterval(context, 1)` per request; `materialize_expert_token_counts` with uniform
   ratios over the padded gathered width (DP × capture size of the largest lane, round-robin lanes);
   `build_contiguous_expert_ownership` for 352 experts. Per EP rank: number of active local experts.
3. Prices. The measured `position_cyclic` DECODE table (D31.11 `inputs02/decode/moe_kernel_only.csv.gz`)
   gives the median grouped-GEMM time by active local experts; the routed-token count barely
   changes it at a fixed active count. The merged04 table (used by the current balanced profile)
   gives the median grouped-GEMM time by gathered width. Each MoE layer costs its slowest rank;
   85 FP8 layers (3-87) and 3 BF16 layers (88-90).
4. Two differences per sample: **routing only** (both routings priced from the position table, so
   only the counts differ) and **switch** (position counts on the position table minus the
   balanced price from merged04, i.e. what the routing switch and its data change together would do).

Results (mean over samples; percentages of the native TPOT mean):

| Case | Live requests mean / max | Slowest-rank active experts, position (mean; share at full) | Balanced | Routing only, ms per step | Switch, ms per step | Native TPOT mean |
| --- | --- | --- | --- | --- | --- | --- |
| G `h200_64` (EP32, 11 local) | 43.9 / 66 | 10.72; 90.5% | 11.0 | −0.13 (−0.22%) | +0.52 (+0.85%) | 61.26 ms |
| E `h200_32` (EP16, 22 local) | 39.9 / 57 | 19.96; 75.0% | 21.9 | −0.76 (−1.42%) | −0.33 (−0.63%) | 53.30 ms |

5th-95th percentile per step: G routing only −1.42 to 0.00 ms, switch −0.42 to +2.08 ms;
E routing only −4.44 to 0.00 ms, switch −2.62 to +2.64 ms.

Reading:

- Observation: with about 40-66 decoding requests, position routing already makes the slowest rank
  use all or nearly all of its local experts, which is what balanced routing does. The two
  routings therefore price DECODE MoE within about 1% of TPOT, and at full activation the two
  measured tables agree (G FP8: merged04 123.4 µs at 64 tokens; position table 125.6 µs at 11 active).
- Inference: the switch would move G TPOT by about +0.9% at most, against a −10.2% gap. The
  routing switch cannot explain or close the TPOT gap. By the D31.12 rule this selects **C3**.
- Addendum (2026-11-03, `test_report_2026-11-03_nonmoe_device_time.md`): the routing top-k term,
  listed below as not compared, is not small. The `position_cyclic` DECODE rows in `inputs02` run
  12 kernels: 15.05 µs per layer at 16 tokens on EP32, and 14.93–16.54 µs at 16–24 tokens on EP16.
  The merged04 balanced rows run one fused kernel of about 6.8 µs. Over 88 MoE layers the switch
  adds about 0.72 ms per step on G and 0.71–0.86 ms on E. If the kernel-gap price applies once per
  profiled kernel, G gains about 0.42 ms more. Corrected switch effect: G about +1.24 ms (+2.0%),
  or +1.66 ms (+2.7%) with gaps; E about +0.4 to +0.5 ms (+0.7% to +1.0%) before gaps. These
  values remain much smaller than the −10.2% G gap, so C3 still follows from the rule. The
  "+0.9% at most" bound above does not hold.

Limits:

- Measured kernel medians are used for both sides, not Frontier's fitted predictions.
- The schedule comes from native token timestamps; the DP lane split is assumed round robin.
  Position counts do not depend on the lane split; only the balanced padding does.
- Padded rows are not routed in Frontier's position counts; native routing of padding rows is unknown.
- Only the grouped GEMM is compared; gating, top-k, shuffling and input quantization are not.
  PREFILL is not estimated: a 6144-token interval gives every expert at least 139 assignments
  under both routings.
- Each request's first D step (16-token tail) is ignored, 1 of 1024 steps.

## Balanced clean G/E

### ge07: failed on the profile, 49 s

Wrapper `evidence/d31_12_routing_estimate_20261102/ge07/run_ge07.sh` used each case's
`predictor_options02.json` (the w01_q2 profile with the D31.11 `inputs02` MoE files). Both cases
exited 1 after 49 s, before any simulation step:

`ValueError: No moe_gating_routing_topk profiling rows match the requested routing_runtime_path='standard_fused_topk'. Available paths: ['position_cyclic']`

Cause: the `inputs02` MoE files contain only `position_cyclic` rows, so they cannot price
`balanced`. This was my profile choice, not a source defect. Evidence: `ge07/<case>_error.txt`,
`ge07/<case>_exit.json`, `ge07/<case>.launch.json`.

### ge08: started 2026-11-02T02:53Z

`ge08/run_ge08.sh` differs from `run_ge07.sh` only in the root directory and the profile:
`/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_<case>_host.json`,
the accepted `w01_q2` profile. A key-by-key comparison shows it differs from `predictor_options02.json`
only in `moe_input_file` and `moe_kernel_only_input_file` (merged04, `standard_fused_topk` rows).

| Item | Value |
| --- | --- |
| Source | `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify` at `604385e0`, checked clean by the wrapper |
| Command | `frontier_workload.py run --case <case> --measured-collectives --predictor-options <profile> --output-dir /data/ycfeng/tmp/d31_ge08/<case>`, then `compare` at gates 0.3 and 0.1 |
| Limits | `timeout 36000s`, `ulimit -v` 30 GiB, single-thread BLAS/OMP, CPU only |
| Wrapper PIDs | h200_64 483492, h200_32 483493 (this session's process namespace) |
| Receipts | `/data/ycfeng/tmp/d31_ge08/<case>.launch.json` (copied to `ge08/`) |
| Expected wall | about 15 min initialization, then about 17,200 s (G) and 12,500 s (E), from the old balanced runs |

Risk: started inside this Claude Code session (`bwrap --die-with-parent`); the runs end if the
session ends.

Result: E PASS, 14/14 rows within 10%; G FAIL, 2/14 rows within 10%. Details below.

### ge08 E (`h200_32`): PASS, 14/14 rows within 10%

Wrapper exit 0 at about 06:51Z; `wall_s` 14,296.6. Verification:
`/data/ycfeng/tmp/d31_ge08_verify/verify_ge08.py h200_32` (Python 3.10.6, `timeout 300s`, 30 GiB),
archived with all comparison files in `evidence/d31_12_routing_estimate_20261102/ge08/h200_32_results_20261102/`
(`verification.json`). Checks PASS: source commit `604385e0`; 128 request IDs exactly 0-127; every
request 6144 prompt / 1024 output tokens; finite and ordered time fields; summary and both
comparisons rebuilt exactly from `request_metrics.csv`; compare return codes 0/0.

Reference: `evidence/d31_h200_32_sweep03_native_metrics.json`. Relative error = (Frontier − native) / native.

| Metric | Native | w01_q2 | ge08 | w01_q2 error | ge08 error | ge08 at 10% |
| --- | --- | --- | --- | --- | --- | --- |
| TTFT mean (ms) | 912.24 | 940.81 | 906.32 | +3.13% | −0.65% | PASS |
| TTFT p50 | 918.35 | 941.34 | 906.51 | +2.50% | −1.29% | PASS |
| TTFT p90 | 949.97 | 995.77 | 942.21 | +4.82% | −0.82% | PASS |
| TTFT p95 | 957.38 | 1008.70 | 950.31 | +5.36% | −0.74% | PASS |
| TPOT mean (ms) | 53.303 | 51.991 | 50.964 | −2.46% | −4.39% | PASS |
| TPOT p50 | 54.815 | 52.938 | 51.912 | −3.42% | −5.30% | PASS |
| TPOT p90 | 55.233 | 53.665 | 52.749 | −2.84% | −4.50% | PASS |
| TPOT p95 | 55.262 | 53.667 | 52.751 | −2.89% | −4.54% | PASS |
| E2E mean (ms) | 55,440.8 | 54,127.1 | 53,042.3 | −2.37% | −4.33% | PASS |
| E2E p50 | 56,990.0 | 55,127.9 | 54,017.5 | −3.27% | −5.22% | PASS |
| E2E p90 | 57,432.7 | 55,841.1 | 54,856.0 | −2.77% | −4.49% | PASS |
| E2E p95 | 57,455.5 | 55,863.0 | 54,872.4 | −2.77% | −4.50% | PASS |
| Total throughput (tokens/s) | 5,219.8 | 5,217.0 | 5,245.4 | −0.05% | +0.49% | PASS |
| Output throughput (tokens/s) | 745.69 | 745.29 | 749.34 | −0.05% | +0.49% | PASS |

Reading: maximum absolute error 5.30% (TPOT p50). Against w01_q2, TTFT moved about 35 ms
faster and TPOT about 1.03 ms faster per token. The TPOT direction matches the expected
`3f34d6c0` shuffle omission (merged04 MoE rows carry `TritonExperts` / `TritonOrDeepGemmExperts`);
the per-commit split was not measured.

### ge08 G (`h200_64`): FAIL, 2/14 rows within 10%

Wrapper exit 0; `wall_s` 19,435.6. Verification: `verify_ge08.py h200_64` at 08:17Z, same checks
and command as E, all PASS; compare return codes 0 (gate 0.3, 14/14) and 1 (gate 0.1, 2/14).
Archive: `evidence/d31_12_routing_estimate_20261102/ge08/h200_64_results_20261102/` (`verification.json`).
Reference: `evidence/d31_h200_64_sweep02_native_metrics.json`.

| Metric | Native | w01_q2 | ge08 | w01_q2 error | ge08 error | ge08 at 10% |
| --- | --- | --- | --- | --- | --- | --- |
| TTFT mean (ms) | 1,179.88 | 1,085.63 | 1,036.10 | −7.99% | −12.19% | FAIL |
| TTFT p50 | 1,184.37 | 1,090.19 | 1,049.87 | −7.95% | −11.36% | FAIL |
| TTFT p90 | 1,341.27 | 1,162.78 | 1,078.94 | −13.31% | −19.56% | FAIL |
| TTFT p95 | 1,366.97 | 1,173.36 | 1,083.29 | −14.16% | −20.75% | FAIL |
| TPOT mean (ms) | 61.258 | 55.034 | 54.211 | −10.16% | −11.50% | FAIL |
| TPOT p50 | 62.443 | 56.607 | 55.702 | −9.35% | −10.80% | FAIL |
| TPOT p90 | 63.482 | 57.220 | 56.337 | −9.86% | −11.26% | FAIL |
| TPOT p95 | 63.750 | 57.232 | 56.346 | −10.22% | −11.61% | FAIL |
| E2E mean (ms) | 63,847.0 | 57,385.5 | 56,493.9 | −10.12% | −11.52% | FAIL |
| E2E p50 | 65,074.8 | 59,002.9 | 58,056.6 | −9.33% | −10.78% | FAIL |
| E2E p90 | 66,161.7 | 59,606.6 | 58,685.8 | −9.91% | −11.30% | FAIL |
| E2E p95 | 66,354.6 | 59,625.2 | 58,706.8 | −10.14% | −11.53% | FAIL |
| Total throughput (tokens/s) | 4,994.5 | 5,180.0 | 5,190.7 | +3.72% | +3.93% | PASS |
| Output throughput (tokens/s) | 713.50 | 740.01 | 741.53 | +3.72% | +3.93% | PASS |

S5-Q5 (mean ≤ 10%, p95 TTFT/ITL ≤ 15%): w01_q2 failed TPOT mean and E2E mean; ge08 also fails
TTFT mean (−12.2%) and TTFT p95 (−20.8%). TPOT moved 0.82 ms faster per token, as at E.

Frontier per-request decomposition (`ge08/ttft_prefill_overlap/prefill_overlap.json`, means, ms):

| Case, run | PREFILL waiting | PREFILL compute | PREFILL total (= TTFT to prefill end) | KV transfer | Client TTFT |
| --- | --- | --- | --- | --- | --- |
| G w01_q2 | 56.2 (p95 106.9) | 689.7 | 745.9 | 220.5 | 1,085.6 |
| G ge08 | 0.1 (p95 0.2) | 685.3 | 685.4 | 233.2 | 1,036.1 |
| E w01_q2 | 38.7 (p95 85.2) | 597.8 | 636.5 | 188.6 | 940.8 |
| E ge08 | 9.0 (p95 18.1) | 593.4 | 602.4 | 190.2 | 906.3 |

The TTFT change against w01_q2 comes from PREFILL waiting, not from PREFILL compute (−4.4 ms).
Which of the 12 commits removed the waiting was not attributed; the next section shows that
native has no request overlap in PREFILL at either case, so the w01_q2 waiting matched no native
queueing.

## Reading ge08: what it tests and the known TPOT gap budget

CPU-only reading of existing records while ge08 runs; no new measurement.

What ge08 tests:

- The D31.11 `inputs02` data correct two things, both specific to `position_cyclic` routing:
  PREFILL MoE prices of idle DP lanes (1 padded row, 0 live rows; D31.11a) and the MoE row
  admission rule (D31.11b). Balanced routing prices the whole gathered width from merged04 and
  has no idle-lane source key, so C3 neither uses nor needs them. w01_q2 TTFT already passes
  (G −8.0%, E +3.1%).
- ge08 therefore differs from w01_q2 only by the 12 `frontier/` commits `d5b11f63..604385e0`.
  Those that can move DECODE TPOT: `3f34d6c0` (skip `moe_shuffling` when the grouped-GEMM row
  comes from a native experts class; about −0.65 ms per step in the Item 2b estimate, if merged04
  rows carry that scope) and `de385ec7` (stage boundary gaps through final completion).

Distance to acceptance (S5-Q5) at w01_q2: G fails only TPOT mean (−10.2%) and E2E mean (−10.1%);
TTFT p95 −14.2% and TPOT p95 −10.2% are inside 15%. E passes every row.

Known G TPOT gap budget, from the Item 5 native DP4 device timeline
(`test_report_2026-10-29_item5_device_timeline.md`; windows with 9–10 and 12–13 requests per
engine, G averages about 11):

| Per decode step (88 MoE layers) | Native, 36 s window | Native, 48 s window | Frontier sample |
| --- | --- | --- | --- |
| Body | 57.43 ms | 59.35 ms | 50.67 ms |
| DP dispatch, peer-minimum transfer + wait (mean) | 17.26 + 1.87 ms | 18.40 + 1.88 ms | 15.12 ms |
| DP combine, peer-minimum transfer + wait (mean) | 13.15 + 2.37 ms | 13.54 + 3.11 ms | 12.61 ms |
| Idle, tail, TP exit skew | 3.25 ms | 3.00 ms | 1.14 ms |

Per call, against the collective benchmark of 2026-10-29 at b16 DP4
(`evidence/d31_item5_collective_results04/paired_comparisons.csv`, max-rank pass medians):

| Collective | Frontier price | Five back-to-back calls | One isolated call | Native decode, mean including wait |
| --- | --- | --- | --- | --- |
| Dispatch (FP8 for 85 of 88 layers) | 171.8 µs | 171.8–178.2 µs | 237.6–245.6 µs | 217–230 µs |
| Combine | 143.2 µs | 146.1–151.7 µs | 209.0–211.6 µs | 176–189 µs |

Reading:

- Observation: the native in-decode per-call cost lies between the two benchmark statistics.
  Frontier uses the five-call statistic, which explains about 6.4–8.7 ms per step of the DP gap
  (88 × the per-call differences), partly offset in the Item 5 sample by routed experts
  (+1.9–2.1 ms) and TP collectives (+1.45 ms).
- Inference: the price of a DP collective depends on its call context (graph boundaries,
  preceding compute, peer skew). Neither existing benchmark statistic reproduces the decode
  context, which is why the 2026-10-29 diagnostics admitted no price.
- Limits: Item 5 compares native means with one representative Frontier step; DP2 has no
  single-call data; the native windows contain 9–13 requests per engine, not the full G range.

## G TTFT: native PREFILL slows while the previous request's KV transfer runs

CPU only, existing native records. Script and output:
`evidence/d31_12_routing_estimate_20261102/ge08/ttft_prefill_overlap/prefill_overlap.{py,json}`
(`timeout 120s /usr/bin/python3 -B prefill_overlap.py prefill_overlap.json`, Python 3.10.6).

Definitions, all on the proxy host monotonic clock (proxy arrival − client dispatch median 0.35 ms):

- Native PREFILL stage: proxy prefill submit → prefill response, from `proxy_requests.jsonl`.
- Post-prefill phase: prefill response → client first token; KV pull plus the first decode step.
- Overlap: the previously submitted request's first token minus this request's prefill submit;
  positive means the previous request's post-prefill phase is still running when this prefill starts.
- 384 formal requests per case (3 repetitions × 128). Failed proxy records (5 sweep requests at G)
  have no prefill response and are skipped; none is formal.

Observations:

- No two native prefills overlap in time: 377 of 384 G formal requests and 384 of 384 E formal
  requests share their PREFILL interval with no other request. The 7 G exceptions are 3 short
  episodes of adjacent formal requests (r047-r049 of repeat 1, r099-r100 of repeat 2, r025-r026
  of repeat 3), each containing or following a PREFILL longer than 1 s (r047 1,002.0 ms, r048
  1,290.1, r099 1,014.0, r024 1,502.8). Native PREFILL therefore has almost no
  request queueing, as in ge08 (0.1 ms).
- Native PREFILL stage: G mean 812.0 ms (p50 823.6, p95 973.9, min 613.6); E mean 588.3 ms
  (p50 585.6, p95 598.3).
- Split by overlap:

| Case | Group | Requests | Native PREFILL stage mean (p50) | Native client TTFT mean | Frontier ge08 PREFILL / client TTFT |
| --- | --- | --- | --- | --- | --- |
| G | no overlap | 39 | 709.3 (700.3) | 1,028.7 | 685.4 / 1,036.1 |
| G | overlap (mean 200 ms) | 345 | 823.7 (836.5) | 1,197.0 | same |
| E | no overlap | 379 | 587.4 (585.5) | 911.4 | 602.4 / 906.3 |
| E | overlap | 5 | 651.7 (632.5) | 978.8 | same |

- At G the PREFILL stage rises with overlap: 50 ms bins from ≤ −50 ms to ≥ 300 ms give means
  662–718, 753, 780, 808, 838, 824, 882, 846 ms (p50 669–724 up to 889–939 ms).
- Native post-prefill phase: G 365.8 ms, E 321.6 ms (Frontier ge08: 350.7 and 304.0 ms).
  With 1 s spacing, G's ~700 ms PREFILL plus ~366 ms post-prefill exceeds 1 s, so 90% of G
  requests overlap. E's ~586 + ~322 ms fits inside 1 s, so 1% overlap.

Reading:

- For native G requests without overlap, Frontier ge08 client TTFT is within +0.7% of native
  (1,036.1 vs 1,028.7 ms) and its PREFILL compute is within −3.4%. The G TTFT error comes from
  the 90% of requests whose PREFILL overlaps the previous request's post-prefill phase, which
  Frontier models as independent.
- **Correction (2026-11-02, D31.13):** the inference below is withdrawn. Host-probe stamps show the
  prefill's device time is constant (570 ms) whatever the overlap; the slowdown is the PREFILL
  engine's wait for its own GPU to finish the DP wave's 15 dummy forwards (mean 186 ms at G,
  1 ms at E). See `test_report_2026-11-02_ttft_prefill_wait.md`.
- Inference, not measured: the slowdown is interference between the previous request's KV pull
  (NIXL/UCX reads from the PREFILL GPUs) and the next PREFILL forward, for example over the NICs
  that carry the PREFILL EP32 all-to-all across 4 nodes. No native PREFILL device timeline exists
  to confirm the resource. A selection effect is also possible: no-overlap requests follow fast
  previous requests.
- The w01_q2 PREFILL waiting (56 ms at G) had no native counterpart; it partly offset this
  missing slowdown. ge08 removed it, which exposed the gap. At E, where overlap is rare, the
  same removal improved TTFT from +3.1% to −0.6%.

Limits: one native run per case; the overlap split uses the proxy and client clocks only; the
G no-overlap group has 39 requests.

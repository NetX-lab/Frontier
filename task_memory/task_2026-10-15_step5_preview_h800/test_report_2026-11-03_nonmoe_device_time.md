# Test report: D31.13 follow-up 2, non-MoE decode device time, native DP4 vs ge08 Frontier (CPU only)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | Created: per-block attribution of the native DP4 decode critical path, a ge08-configuration Frontier curve, class-by-class reconciliation, TP all-reduce price source, routing price source, attention timing basis and the tracing check. |

## Question and result

Question (YC adopted option 1 of the 2026-11-02 report): why is Frontier's non-MoE decode device time per step 2.4–2.7 ms below the native critical path at DP4 (G, `h200_64`, 9–13 requests per engine)? Compare kernel classes, TP all-reduce time and idle time between kernels with what the ge08 G configuration prices. CPU only; no GPU run, no modeling, no source change.

Result:

1. **The 2.4–2.7 ms figure was too large.**
   - It came from the D31.10 curve (checkout `d5b11f63`), whose pre-dispatch phase is 4.40 ms; ge08 on `604385e0` has 3.51 ms. Corrected with the 2026-11-02 split, the gap is **3.57 / 3.27 ms**.
   - With a per-block split of the native critical path (each interval assigned to its own layer block), it is **1.60 / 1.49 ms** (t036 vs 9 requests / t048 vs 13 requests).
   - The 2026-11-02 split had counted 1.98 / 1.79 ms of MoE-phase idle and kernel time as "other".
   - The device body gap is unchanged by the split: **+7.66 / +9.45 ms**.
2. **The non-MoE gap is the sum of about 3.0 ms that Frontier prices too low and 1.45 ms that it prices too high.**

   | Part | ms per step | Main reason |
   | --- | --- | --- |
   | Routing kernels | +0.92 | The native benchmark uses vLLM's `position_cyclic` routing simulator: 12 kernels, 17.3 µs per layer. Frontier E2E uses `balanced` (D31.9): one fused top-k kernel, 6.8 µs per layer. Priced from the position-routing profile rows, Frontier would charge 15.05 µs, which closes 0.72 ms of the gap. |
   | Idle between kernels | +0.55 / +0.63 | Per-gap price agrees (0.36–0.40 µs native, 0.430 µs proxy). The difference is the count: about 2,850–2,900 native gaps against about 1,180 priced. The routing chain alone adds 11 kernels per layer. |
   | Attention kernels | +0.36 / +0.42 | Frontier prices the amortized one-layer CUDA-event time (36.3 µs for SWA at 16 requests). The traced kernel sum of the same profile (43.8 µs) is close to the native traced kernels (43.3 µs without norm and add). See section 4. |
   | Layer-0 pause | +0.33 / +0.35 | About 325 µs of idle after the embedding all-reduce in 89–96% of steps. Frontier has no such term. Cause not tested. |
   | TP all-reduce exit skew | +0.22 | Ranks leave each TP all-reduce at different times. Frontier has no such term. |
   | Dispatch FP8 quantization | +0.20 | No matching Frontier term found. Not tested whether the measured dispatch row includes it. |
   | Shared expert, router GEMM, norm, add, dense MLP, logits | +0.33 | Small per-kernel differences. |
   | **TP all-reduce** | **−1.45** | Frontier charges 12.21 µs per call, 272 calls per step. Native last-entry duration is 6.5–7.3 µs. Of this, 0.29 ms comes from pooling eager and CUDA Graph rows in the measured backend (section 3). The rest comes from the benchmark statistic. |

3. **Tracing check.**
   - The native windows were captured under Kineto: traced step period 69–71 ms, against 61.7–63.9 ms untraced.
   - The traced device body (57.43 / 59.35 ms) agrees within 0.4 ms with the untraced host-probe forward span (57.82 ms at 9 requests, 59.06 ms at 12).
   - So the trace inflated mainly host time between steps, not the device body. This is supporting evidence, not proof, because the two intervals do not have identical boundaries (section 5).
4. **Correction to the D31.12 routing estimate.**
   - Its "switch" effect (+0.85% G, −0.63% E) included only the grouped GEMM. The position routing kernels add about 0.72 ms per step on G and 0.7–0.86 ms on E.
   - If, as documented, the existing kernel-gap price applies once per profiled kernel, the 12-kernel chain adds about 0.42 ms more on G.
   - Corrected switch effect: G about +2.0% (+2.7% with the gaps); E about +0.7% to +1.0% before gaps. G is still much smaller than the −10.2% G gap, so C3 (keep `balanced`) still follows from the D31.12 rule. The "under 1.5%" wording no longer holds for G.

## Inputs, environment and commands

- Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (3.10.6). cwd `/data/ycfeng/Frontier/.worktrees/step5-preview`, `PYTHONPATH=$PWD`, `ulimit -v 31457280`, a `timeout` on every run. CPU only.
- Frozen simulator source: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify` at `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, clean before and after (`git status --porcelain` empty).
- Native traces (Item 5, G topology D side, DP4/TP8/EP32, FULL_AND_PIECEWISE, `position_cyclic` routing): `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}.json.gz`. Matched decode steps: 27 at 9–10 requests per engine (t036) and 23 at 12–13 (t048).
- Frontier: a short decode curve with the ge08 G command (`options05/predictor_options_h200_64_host.json`, merged04 profiles, measured collectives `data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv`, kernel-gap proxy `evidence/d31_h200_step5_kernel_gap_proxy.csv`). Output `/data/ycfeng/tmp/d31_13_nonmoe/curve_ge08/`; metrics in `.../metrics/stepfun_ai_step_5_preview/online_serving/curve_ge08/`.
- Profile inputs read for prices: `/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/{moe_kernel_only.csv, step5_attention.csv}`; the attention profile traces in `/data/ycfeng/tmp/step5_d31_profiles_20261026/downloads/d31_h200_decode_20261026_03/artifacts/attention/traces`; position-routing rows `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/{h200_64,h200_32}/inputs02/decode/moe_kernel_only.csv.gz`.
- Untraced native reference: host-probe decode steps (`evidence/d31_h200_64_native_decode_steps_20261027.txt`, via `test_report_2026-10-29_item4_w01_reruns.md` section 6).

Scripts (diagnostic only) are in `evidence/d31_13_nonmoe_device_time/`. With `E` = that directory, `N=/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01`, `O=/data/ycfeng/tmp/d31_13_nonmoe`, `R=$O/curve_ge08/metrics/stepfun_ai_step_5_preview/online_serving/curve_ge08`:

```bash
# Frontier curve (checks HEAD 604385e0 and a clean tree; timeout 14400s; 30 GiB)
setsid nohup bash $E/run_curve_ge08.sh $O/curve_ge08
# Native per-block attribution
for t in 036 048; do timeout 900s python -B $E/native_block_attribution.py $N/load_t$t.json.gz --output $O/native/blocks_t$t.json; done
# Native TP all-reduce per call
for t in t036 t048; do timeout 900s python -B $E/tp_all_reduce_durations.py $N/load_$t.json.gz --output $O/native/tp_ar_$t.json; done
# Attention per-kernel comparison
timeout 600s python -B $E/attention_kernel_compare.py /data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/step5_attention.csv \
  /data/ycfeng/tmp/step5_d31_profiles_20261026/downloads/d31_h200_decode_20261026_03/artifacts/attention/traces \
  $O/native/blocks_t036.json $O/native/blocks_t048.json --output $O/attention_compare.json
# Frontier per-step terms
timeout 3000s python -B $E/frontier_step_attribution.py $R --sizes 8 9 10 11 12 13 16 --output $O/frontier_steps.json
# Reconciliation
timeout 600s python -B $E/nonmoe_reconciliation.py \
  --native $O/native/blocks_t036.json $O/native/tp_ar_t036.json --frontier $O/frontier_steps.json 9:no_host_delay \
  --native $O/native/blocks_t048.json $O/native/tp_ar_t048.json --frontier $O/frontier_steps.json 13:no_host_delay \
  --output $O/nonmoe_reconciliation.json
```

All runs exited 0. The curve's `exit` file reads 0. Short read-only queries of profile CSVs and of the frozen source are not listed. They read the files named in this report.

## Method

- **Native per-block attribution.** The script follows the critical path of `engine_phases`: within each step, the last TP rank to enter each of the 274 TP all-reduces. Every interval on that path is tagged with its layer block:
  - `step_start` (excluded from the body) and `embedding`;
  - `attention_swa` ×69 and `attention_dsa` ×23;
  - `dense_mlp`, `shared_expert` ×88, `moe_pre_dispatch`, `moe_dispatch`, `moe_expert`, `moe_combine`, `moe_post_combine`;
  - `tail_logits`.

  Each interval is split into kernel classes, idle gaps (binned by length), TP all-reduce time and TP exit skew. The body equals the `critical02` budget (57.43 / 59.35 ms), with a maximum closure error of 0.007 µs.
- **Frontier per-step terms.** From the stage-batch and EP-wave ledgers of the curve run: FULL decode lane-steps, split into steps with and without a host delay. The reconciliation uses steps without one (host delay −0.04 to +0.08 ms).
- **Reconciliation.** The script maps each native kernel class to the Frontier operator that prices it. Unmatched Frontier terms are 0.005 ms.
- **TP all-reduce source.** The script reads the measured-collective `summary.csv` rows used by ge08 and groups them by size and by `cuda_graph`. It then follows the loading and fitting code of `frontier/cc_backend/backends/measured_cc_backend.py` on the frozen source.

## Results

### 1. Frontier ge08 FULL decode step (no host delay, ms)

| Term | 9 requests | 13 requests |
| --- | --- | --- |
| Stage (attention layers, norms, attention and dense TP all-reduce, gap) | 5.866 | 5.991 |
| Pre-dispatch (gating 0.462, routing top-k 0.601, norm 0.139, shared expert 0.894, shared TP all-reduce 1.075, gap 0.340) | 3.510 | 3.510 |
| Dispatch | 15.120 | 15.120 |
| Routed compute (grouped GEMM 10.919, gap 0.484) | 11.403 | 11.403 |
| Combine | 12.606 | 12.606 |
| Post-combine (MoE TP all-reduce 1.075, merge 0.118, gap 0.076) | 1.268 | 1.268 |
| **Body** | **49.773** | **49.899** |

- Lane-steps with a host delay add 5.92–6.04 ms.
- These are 55–70% of lane-steps, against a native resetting-step share of 45.4% (context only).

### 2. Class reconciliation (ms per step; native t036 vs Frontier 9 requests, native t048 vs Frontier 13 requests)

| Class | Native t036 | Frontier 9 | Diff | Native t048 | Frontier 13 | Diff |
| --- | --- | --- | --- | --- | --- | --- |
| Attention layer kernels | 4.784 | 4.370 | +0.415 | 4.857 | 4.495 | +0.362 |
| Input norm | 0.199 | 0.152 | +0.048 | 0.199 | 0.152 | +0.047 |
| Residual add / FFN merge | 0.150 | 0.118 | +0.032 | 0.150 | 0.118 | +0.032 |
| Shared expert compute | 1.158 | 1.033 | +0.126 | 1.152 | 1.033 | +0.119 |
| Router GEMM | 0.525 | 0.462 | +0.063 | 0.525 | 0.462 | +0.063 |
| Routing chain | 1.523 | 0.601 | +0.923 | 1.525 | 0.601 | +0.925 |
| Dispatch FP8 quantization | 0.201 | 0 | +0.201 | 0.200 | 0 | +0.200 |
| Dense MLP compute | 0.093 | 0.078 | +0.015 | 0.094 | 0.078 | +0.016 |
| Logits tail compute | 0.043 | 0 | +0.043 | 0.043 | 0 | +0.043 |
| TP all-reduce | 1.869 | 3.321 | −1.452 | 1.874 | 3.321 | −1.448 |
| TP exit skew | 0.220 | 0 | +0.220 | 0.224 | 0 | +0.224 |
| Layer-0 pause | 0.334 | 0 | +0.334 | 0.354 | 0 | +0.354 |
| Idle between kernels | 1.135 | 0.506 | +0.629 | 1.058 | 0.506 | +0.552 |
| **Non-MoE total** | **12.235** | **10.640** | **+1.595** | **12.255** | **10.765** | **+1.489** |
| MoE dispatch | 19.817 | 15.120 | +4.697 | 20.824 | 15.120 | +5.704 |
| MoE expert phase | 9.306 | 11.403 | −2.097 | 9.092 | 11.403 | −2.311 |
| MoE combine | 15.969 | 12.606 | +3.363 | 17.071 | 12.606 | +4.465 |
| Device body (with native tail 0.106 / 0.104) | 57.432 | 49.773 | +7.659 | 59.345 | 49.899 | +9.446 |

In this split, native expert-phase time is the critical rank's own expert phase. The late peers' extra expert time appears in the native combine. The 2026-11-02 report showed that Frontier's routed term (the maximum over EP lanes) already covers it. Expert phase plus combine together differ by +1.27 / +2.15 ms.

The same body under the 2026-11-02 split, with ge08 values (corrects that report's table 5):

| Block | Native t036 / t048 | Frontier 9 / 13 | Diff |
| --- | --- | --- | --- |
| Expert phase + combine | 24.10 / 25.04 | 24.01 / 24.01 | +0.09 / +1.03 |
| Dispatch | 19.13 / 20.28 | 15.12 / 15.12 | +4.01 / +5.16 |
| Other device time | 14.21 / 14.04 | 10.64 / 10.77 | +3.57 / +3.27 |
| Device body | 57.43 / 59.35 | 49.77 / 49.90 | +7.66 / +9.45 |

### 3. TP all-reduce

Native per call on the critical path (µs, t036; t048 within 0.2). "Last entry" is the duration on the last rank to enter:

| Call | Last entry | Mean over ranks | Entry spread (mean) |
| --- | --- | --- | --- |
| Attention | 6.49 | 11.36 (median 8.11) | 6.43 (median 2.56) |
| Dense MLP | 6.61 | 7.71 | 1.70 |
| Shared expert | 6.53 | 7.33 | 1.29 |
| Routed expert (post-combine) | 7.29 | 65.5 | 93 |

Frontier price source (frozen `604385e0`, `frontier/cc_backend/backends/measured_cc_backend.py`):

- `_load_curves` keys non-DP rows by `(op, group, group_size)` only (line 163). Only DP keys add `cuda_graph` (line 183). The CUDA Graph rows and the eager rows of the same size therefore fall into one curve.
- `_fit` takes the median over all rows at each size (line 213).
- At 131,072 bytes (16 tokens × 4,096 × 2 bytes; the padded decode size at 9–13 requests), 15 graph rows (`graph_decode_b16`, median 11.15 µs) are pooled with 15 eager rows (`eager_uniform_t16`, median 13.29 µs). The pooled price is 12.21 µs, which is the price Frontier charges per call.
- The same pooling occurs at 262,144 bytes (graph 14.50 / eager 16.68 / pooled 15.32 µs) and 524,288 bytes (21.16 / 22.96 / 21.38). Sizes up to 65,536 bytes have graph rows only.
- All these rows run `flashinfer::trtllm_allreduce_fusion::allreduce_fusion_kernel_oneshot_lamport`, except eager t65 (a device copy plus a custom kernel).

Per step: Frontier charges 272 × 12.21 = 3.321 ms. Graph-only pricing would give 272 × 11.15 = 3.033 ms (−0.29 ms). Native is 1.869 ms, or 2.089 ms with the exit skew. The remaining difference (about 0.95–1.16 ms) is the benchmark statistic: back-to-back calls, per-call time = maximum over ranks. An earlier record (`plan.md`, D31.10 fix B, not re-checked here) gives a fastest-rank statistic of 7.67 µs at b16. 272 × 7.67 = 2.09 ms, close to native last entry plus exit skew. The 2026-10-29 Item 5 review kept that statistic as a diagnostic.

### 4. Routing chain and attention

**Routing.**

- The merged04 MoE profile (used by ge08) has only `routing_runtime_path = standard_fused_topk` rows (`biased_score_topk`, `sigmoid_renorm_scaled`, 340 rows). Their `moe_gating_routing_topk` kernel count is 1, and they cost 5.9–8.6 µs over 1–1024 tokens on EP32 (6.75 µs at 16 tokens).
- For the Step-5 routed group, the profiler builds `SigmoidBiasGatingNetwork` (`frontier/profiling/moe/moe_wrapper.py:222-235`). With `standard_fused_topk`, its forward runs `_fused_topk_bias` (`frontier/profiling/moe/moe_impl.py:352-360`).
- With `position_cyclic`, the profiler runs the native vLLM `Simulated` router (`moe_impl.py:294-312,348-351`).
- The D31.11 `inputs02` DECODE rows are `position_cyclic`. Each has 12 kernels. G (EP32): 14.4–15.1 µs at 1–16 tokens, 16.5–16.8 µs at 24–32. E (EP16): 14.4–14.9 µs at 1–16, 16.5–17.9 µs at 24–48.
- Native per layer: 12 `at::native` kernels, 17.3 µs.
- At 16 tokens, 88 × (15.05 − 6.83) µs = 0.72 ms of the 0.92 ms routing difference comes from the routing policy. 0.20 ms (2.3 µs per layer) remains. It is a traced-vs-traced comparison, because KERNEL_ONLY rows come from traced kernel sums.

**Idle gaps.** Native gaps up to 5 µs in the non-MoE blocks (per step, t036 / t048):

| Block | Gaps | Idle (ms) | µs per gap |
| --- | --- | --- | --- |
| SWA attention | 740 / 726 | 0.273 / 0.257 | 0.37 / 0.35 |
| DSA attention | 312 / 303 | 0.123 / 0.115 | 0.40 / 0.38 |
| Pre-dispatch (router, routing chain, FP8 quantization) | 1,307 / 1,300 | 0.518 / 0.479 | 0.40 / 0.37 |
| Shared expert | 509 / 494 | 0.190 / 0.180 | 0.37 / 0.36 |
| Dense MLP and tail | 30 / 29 | 0.018 / 0.018 | — |

- Frontier charges kernel gaps at 0.430 µs each: 0.089 ms in the stage, 0.340 ms in pre-dispatch (about 9 gaps per layer) and 0.076 ms in post-combine.
- Native pre-dispatch plus shared expert has about 20.6 gaps per layer; the difference, about 11.6 per layer, matches the 11 extra kernels of the routing chain.
- Attention gap difference: 0.396 / 0.372 ms native against 0.089 ms Frontier. The attention price comes from a profile whose traced gaps are about 0 (span − sum = 0.16 µs per layer).

**Attention timing basis** (SWA, 16 requests, context 6144, µs per layer):

| Basis | Value |
| --- | --- |
| Profile Kineto span / kernel sum (9 kernels) | 44.00 / 43.84 |
| Profile single-replay CUDA event | 38.46 |
| Profile amortized `step5_layer_e2e` (the Frontier price) | 36.33 |
| Native kernels without norm (2.17), add (1.64) and copies | about 43.26, including `prepare_varlen_num_blocks_kernel` 2.45, which the profile lacks |

- Per kernel, profile vs native t036:

  | Kernel | Profile | Native t036 |
  | --- | --- | --- |
  | FlashAttention forward | 12.45 | 9.70 |
  | nvjet splitK | 8.22 | 8.12 |
  | nvjet | 7.26 | 7.24 |
  | nvjet splitK TNN | 4.10 | 4.20 |
  | FlashAttention combine | 3.71 | 2.65 |
  | cuBLASLt splitK reduce | 3.36 | 3.50 |
  | qknorm_rope_cache | 3.04 | 3.35 |
  | headwise sigmoid gate | 1.70 | 2.00 |

  So, comparing traced values on both sides, the profile kernels are equal to or above native, except for the missing `prepare_varlen` (0.169 ms per step).
- DSA, 16 requests, context 6144: amortized 77.55, single replay 79.30, Kineto sum 79.90. Native is about 78.2 (82.03 − 2.07 − 1.63 − 0.09).

### 5. Tracing check

| Quantity | t036 (9–10 requests) | t048 (12–13 requests) |
| --- | --- | --- |
| Traced step period, rank (0,0), median (ms) | 69.07 | 70.56 |
| Traced kernel-busy time, rank (0,0), median (ms) | 58.36 | 61.23 |
| Kernels per step, rank (0,0) | 4,493 | 4,589 |
| Traced critical-path body (ms) | 57.43 | 59.35 |
| Untraced host-probe period p50 (ms) | 61.71 (9 requests) | 63.89 (12 requests) |
| Untraced host-probe forward span p50 (ms) | 57.82 (9 requests) | 59.06 (12 requests) |

- The traced period is 7 ms above the untraced period, but the traced device body is within 0.4 ms of the untraced forward span.
- In the attention profile, the traced kernel sum (43.84 µs) exceeds the untraced single-replay CUDA event (38.46 µs). Possible causes are inflated kernel durations under tracing, or kernel overlap (PDL) that occurs only without tracing.

## Observations and inferences

Observations (measured):

- The tables above.
- The TP all-reduce curve pools CUDA Graph and eager rows (code lines and row medians in section 3).
- The ge08 MoE routing price is a single fused top-k kernel; the native workload runs the 12-kernel `position_cyclic` simulator chain, and the position-routing profile rows reproduce that chain (12 kernels, 15.05 µs at 16 tokens on EP32).
- The 2026-11-02 reconciliation used D31.10-curve Frontier values (pre-dispatch 4.40 ms); ge08 has 3.51 ms.

Inferences (not tested):

- **About 1.1 ms per step of the non-MoE gap comes from the routing policy difference.** It is 0.72 ms of kernels, plus about 0.37 ms of gaps for the 11 extra kernels per layer. In a deployment with the real router this time would not exist. The native benchmark has it because the routing simulator replaces the router.
- **Tracing did not inflate the native device body materially.** The evidence is the agreement of the traced body with the untraced forward span. The two intervals start at different points (device embedding all-reduce vs host forward start), so this does not prove it.
- **Pricing TP all-reduce with graph rows only and a last-entry-like statistic would remove about 1.2–1.45 ms of overprice.** That alone would increase the non-MoE gap to about 2.8–3.0 ms, because the underpriced parts would remain.
- **The attention difference is mostly the timing basis.** The amortized CUDA-event price (36.3 µs) is below the traced kernel sum (43.8 µs). The traced sum matches native traced kernels except `prepare_varlen`. Whether native untraced attention is closer to 36 or to 43 µs is open.

## Verification limits

- Two Kineto windows of one workload (50 steps); Frontier is one deterministic curve run.
- The per-block split follows one critical rank per TP all-reduce; mean-over-rank values differ (section 3).
- The layer-0 pause and the FP8 quantization coverage were not traced to their causes.
- The tracing check compares intervals with different boundaries.
- The D31.12 correction uses medians at 16 (G) and 16–24 (E) tokens, not the full decode-set distribution of that estimate. The kernel-gap addition assumes the documented once-per-kernel rule (`AGENTS.md`, profiling section) applies to the routing op. Neither was run through the Simulator.
- No simulator source, measurement table or profile changed, so the 77-case fidelity matrix was not rerun.

## Next options (each needs YC's decision)

1. **TP all-reduce price basis:** key the non-DP curves by `cuda_graph` (graph-only prices), and optionally use a last-entry-like statistic from the raw measurements. This is a source change in the measured backend; it would make G TPOT about 1.2–1.45 ms faster, which moves G away from native unless the other parts are fixed with it.
2. **Routing kernels:** price the native `position_cyclic` routing chain (the C1 line, parked by C3), or record it as a benchmark-specific difference of about 1.1 ms per step.
3. **Attention timing basis:** decide between amortized and single-replay or traced prices. This needs an untraced native layer reference.
4. **Tracing check on GPU:** an untraced native device timeline would settle the tracing question; it needs a GPU run.
5. **Dispatch-side synchronization term** (option 2 of the 2026-11-02 report; 4.0–5.2 ms per step), which is still the largest single part of the body gap.
6. **Accept** the remaining G TPOT gap as a documented limitation.

## Evidence files

- Scripts: `evidence/d31_13_nonmoe_device_time/{native_block_attribution.py, frontier_step_attribution.py, attention_kernel_compare.py, tp_all_reduce_durations.py, nonmoe_reconciliation.py, run_curve_ge08.sh, build_curve_ge08.py}`.
- Outputs: `evidence/d31_13_nonmoe_device_time/outputs/` (reconciliation JSON/text, TP all-reduce JSON/logs, attention comparison, Frontier step table and JSON, TP all-reduce curve points, native per-block JSON (gzip) and logs, kernel classes, large gaps, step period, routing prices).
- Scratch: `/data/ycfeng/tmp/d31_13_nonmoe/` (uncompressed `native/blocks_t0{36,48}.json`; the curve run in `curve_ge08/`, not copied).

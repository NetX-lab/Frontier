# Test report: D31.13 follow-up, native DP4 decode DP-collective wait decomposition (CPU only)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | Corrected the Frontier source: the step terms came from the D31.10 curve (`d5b11f63`, pre-dispatch 4.40 ms), not from ge08 on `604385e0` (3.51 ms). With ge08 values, other device time is +3.57 / +3.27 ms and the body +7.66 / +9.45 ms. The per-block split (+1.60 / +1.49 ms) is in `test_report_2026-11-03_nonmoe_device_time.md`. |
| 2026-11-02 | Created: decomposition of the native DP4 decode DP-collective time into transport, slowest-rail excess and peer waits; step-start vs per-layer attribution; expert-phase late-peer kernels; reconciliation with Frontier's G step. |

## Question and result

Question (YC, 2026-11-02): where does the native DP collective time above P1 come from (about 4.6 ms per step at DP4 b16: native 34.8 ms, P1 30.2 ms)? Is it host skew left at the start of each step, or variation that arises in every layer? No GPU run and no modeling.

Result:

1. **Step start contributes little.** Engines start the first collective of a step 7–10 ms apart. The dense prefix absorbs almost all of that before the first DP collective. The remaining layer-0 dispatch wait on the critical rank is 0.4–0.5 ms per step (median) and 0.7–1.25 ms (mean, raised by single steps up to 7 ms). P1 shows 0.6 ms for the same quantity.
2. **The rest arises in every layer**, in three parts (t036 / t048 means per step):
   - **Slowest of the 8 TP rails:** 3.1 / 4.5 ms. Per-rail transport sums are equal over a step, but which rail is slowest changes from layer to layer. The TP all-reduce after the combine waits for the slowest rail.
   - **Expert-phase (combine) wait:** 2.5 / 3.2 ms. In each step, one DP peer per rail is late by about 17 µs in every layer. Almost all of that is kernel time in the routed-expert GEMMs and the EP gather/scatter (17.0 of 17.3 µs; idle 0.4 µs). The late peer changes from step to step.
   - **Attention-phase (dispatch, layers 1–87) wait:** 0.6 / 1.2 ms. This is engine-wide.
3. **Reconciliation with Frontier:** Frontier's routed term already contains the expert-phase imbalance. Its per-layer maximum over EP lanes (11.40 ms per step) matches the native per-layer maximum over the 32 ranks (11.6 ms). The native combine wait is the same effect, booked in a different place. Frontier is short on the native critical path in two places, by these amounts:
   - **The dispatch block:** 4.0 / 5.2 ms (slowest-rail excess, dispatch-side waits and a small transport difference).
   - **Non-MoE device time:** 3.6 / 3.3 ms (corrected on 2026-11-03 from 2.7 / 2.4 ms; 1.6 / 1.5 ms with a per-block split, see `test_report_2026-11-03_nonmoe_device_time.md`).

   The expert phase plus combine block agrees within 0.1 / 1.0 ms.

## Inputs, environment and commands

- Python: local `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (3.10.6), cwd `/data/ycfeng/Frontier/.worktrees/step5-preview`, `PYTHONPATH=$PWD`, `ulimit -v 31457280`, `timeout 900s` per run. CPU only.
- Native traces (Item 5, G topology D side, DP4/TP8/EP32, QPS 1, 128 requests of 6144/1024, FULL_AND_PIECEWISE):
  - Compact exports `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}.json.gz`. They hold all kernels of every rank.
  - Matched decode steps: 27 at 9–10 requests per engine (t036) and 23 at 12–13 (t048).
  - Per-engine critical-path budgets: `load_t0{36,48}_critical02.json` (per-step closure error ≤ 0.007 µs).
- P1 profiled replays: `/data/ycfeng/tmp/d31_13_p1_20261102/downloads/d31_13_p1_dp4_20261102a/collectives/sequence_profiled.jsonl`, case `graph_decode_b16:spin=1:expert=1`, 5 replays.
- Frontier G step terms: `/data/ycfeng/tmp/d31_diag/dp4_tpot/curve_analyze_window.txt`, FULL graph rows. Corrected on 2026-11-03: this file comes from the D31.10 curve run (2026-10-27, checkout `d5b11f63`, `h200_64_w01_q2` command), not from the ge08 configuration on frozen source `604385e0`. Table 5 now uses the ge08-configuration curve `/data/ycfeng/tmp/d31_13_nonmoe/curve_ge08/` (frozen `604385e0`).
- Scripts (diagnostic only) in `evidence/d31_13_dp4_wait_decomposition/`:

```bash
S=evidence/d31_13_dp4_wait_decomposition; M=data/config/models/stepfun-ai__Step-5-Preview.json
N=/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01; O=/data/ycfeng/tmp/d31_13_wait/v2
python -B $S/dp_wait_decomposition.py profiled <sequence_profiled.jsonl> --scenario graph_decode_b16 --model-config $M --output $O/p1_b16.json
python -B $S/dp_wait_decomposition.py native $N/load_t036.json.gz --model-config $M --output $O/native_t036.json
python -B $S/dp_wait_decomposition.py native $N/load_t048.json.gz --model-config $M --output $O/native_t048.json
python -B $S/lateness_structure.py $O/p1_b16.json $O/native_t036.json $O/native_t048.json
python -B $S/rail_and_end_probe.py $N/load_t0{36,48}.json.gz        # one window per call
python -B $S/expert_phase_kernels.py $N/load_t0{36,48}.json.gz      # one window per call
```

All runs exited 0. Outputs and logs are copied to `evidence/d31_13_dp4_wait_decomposition/outputs/`.

## Method

- **Step layout.** One native decode step has 450 collectives:
  - 9 dense-prefix TP all-reduces;
  - 88 MoE layers, each with dispatch (AllGather RING_LL; 85 FP8 + 3 BF16), combine (ReduceScatter RING_LL) and 3 one-shot TP all-reduces;
  - the logits gather.

  The script checks this layout on every rank.
- **Estimators.** On each TP rail, the 4 DP peers of a dispatch or combine are assumed to finish at the same instant. On each rank's own clock, this gives:
  - **Transport:** the shortest peer kernel (the last peer to arrive).
  - **Wait of a peer:** its duration minus the transport.
  - **Lateness of a peer:** the mean peer duration minus its own duration.
- **Critical rank (native rule, as in the P1 analyzer).** For each engine and layer, the rank with the latest start of the first TP all-reduce after the combine.
  - **Critical-rail excess:** that rank's transport minus the mean transport over the 8 rails.
- **Split of the mean wait (layers 1–87).** The sum over layers of (max − mean lateness) equals the measured mean wait exactly. It is split into two parts:
  - **Systematic:** layers × (largest per-peer mean lateness − mean).
  - **Per-layer variation:** the remainder.

  The first version of the script used gaps from the previous collective's end. That split did not close (dispatch 0.98 vs 0.48 ms), because dispatch ends depend on arrival order. It was replaced by the clock-free lateness above.
- **Clock alignment** is used only for checks: the start skew, the end spread, and the end deviation by arrival order. The per-rank offset is the median of DP collective end differences.

## Results

### 1. DP collective time per step on the critical rank (ms)

| Quantity | P1 b16 (5 replays) | Native t036 (27 steps) | Native t048 (23 steps) |
| --- | --- | --- | --- |
| Total, mean (median) | 30.42 (30.23) | 34.79 (34.20) | 37.07 (36.40) |
| Transport, mean over rails (dispatch + combine) | 26.99 (14.60 + 12.39) | 27.35 (15.41 + 11.94) | 27.47 (15.59 + 11.87) |
| Critical-rail excess (dispatch + combine) | 1.36 (0.68 + 0.68) | 3.08 (1.85 + 1.23) | 4.50 (2.81 + 1.69) |
| Wait: layer-0 dispatch, mean (median) | 0.58 (0.61) | 1.25 (0.50) | 0.72 (0.41) |
| Wait: dispatch layers 1–87 | 0.38 | 0.62 | 1.16 |
| Wait: combine | 1.10 | 2.49 | 3.23 |

- The parts add up to the total exactly (the identity check prints 0.000).
- Frontier's DP price at b16 is 27.73 ms (FP8 172.9 × 85 + BF16 141.9 × 3 + combine 143.2 × 88 µs), close to the native mean-rail transport (27.35 / 27.47 ms).
- The P1 report's 30.16 ms was computed from per-call prices; it differs from the per-replay mean here by 0.26 ms.

Native minus P1, per step (t036 / t048):

| Part | ms |
| --- | --- |
| Total | +4.37 / +6.65 |
| Transport | +0.36 / +0.48 |
| Rail excess | +1.72 / +3.14 |
| Layer-0 wait | +0.67 / +0.14 |
| Dispatch wait | +0.24 / +0.78 |
| Combine wait | +1.39 / +2.13 |

Heavy tail: the critical dispatch duration ranges 15.9–30.7 ms per step (t036) and 16.3–26.3 ms (t048). The slow steps carry most of the rail excess (mean 3.1 / 4.5 ms vs median 1.8 / 3.3 ms).

### 2. Step start vs per layer

- The first collective of a step (the first prefix TP all-reduce) starts 8.4 / 7.4 ms apart across the DP peers of a rail (median per step, aligned clocks). The dense-prefix length differs by 8.1 / 7.5 ms in the opposite direction, so the first dispatch starts almost together.
- This skew is outside the critical-path body; `prefix_idle` is 8.3 / 8.6 ms in `critical02`.
- The residual layer-0 wait is in table 1: 0.4–0.5 ms median.
- P1 has a start skew of 0.8 ms and a layer-0 wait of 0.6 ms.

### 3. Structure of the per-layer wait

| Quantity | P1 b16 | Native t036 | Native t048 |
| --- | --- | --- | --- |
| **Dispatch (attention phase), layers 1–87** | | | |
| Mean wait over rails (ms) | 0.35 | 0.56 | 0.87 |
| Systematic / per-layer variation (ms) | 0.08 / 0.27 | 0.27 / 0.29 | 0.48 / 0.39 |
| Engine share of the lateness variance (median) | 0.69 | 0.95 | 0.95 |
| Correlation with the engine's request count | – | −0.07 | 0.15 |
| **Combine (expert phase)** | | | |
| Mean wait over rails (ms) | 0.65 | 1.83 | 2.00 |
| Systematic / per-layer variation (ms) | 0.20 / 0.46 | 1.61 / 0.22 | 1.77 / 0.23 |
| Late peer above the peer mean, per call within a step (µs) | 2.3 | 18.5 | 20.4 |
| Engine share of the lateness variance (median) | 0.35 | 0.19 | 0.07 |
| Same late peer in the next step (random choice: 0.25) | 0.47 | 0.36 | 0.33 |
| Late peer's lateness averaged over the whole window, per rail (µs) | 0.6–3.0 | 1.4–5.1 | 1.1–7.1 |
| **Rails** | | | |
| Per-rail transport sum, dispatch (ms) | – | 15.0–15.2 | 14.95–15.23 |
| Per-rail transport sum, combine (ms) | – | 11.7–12.0 | 11.3–12.3 |
| Sum over layers of (max − mean) rail transport, dispatch, median (mean) (ms) | – | 1.63 (2.19) | 2.19 (3.14) |
| Sum over layers of (max − mean) rail transport, combine, median (mean) (ms) | – | 1.25 (1.81) | 1.97 (2.40) |
| Aligned end deviation, first / last arriver, dispatch (µs) | – | −3.3 / +4.7 | −2.7 / +4.3 |
| Aligned end deviation, first / last arriver, combine (µs) | – | −0.2 / −0.2 | +1.2 / −1.0 |

Reading:

- **Attention phase:** the late engine is late on all 8 rails (engine share 0.95). Its lateness is not explained by its request count.
- **Expert phase:**
  - A single rank, not a whole engine, is late across all layers of a step.
  - The late rank changes between steps; averaged over a window it is late by only 1–7 µs.
  - So the cause is not a fixed slow GPU.
- **Rails:** no rail is slow over a whole step; the slowest rail changes by layer.

### 4. Expert phase of the late peer

The expert phase runs from the end of the dispatch to the start of the combine, on the rank's own clock. Values are per layer, over 216 / 184 rail-steps:

| Quantity | t036 | t048 |
| --- | --- | --- |
| Late peer's phase length, mean (µs) | 122.1 | 126.1 |
| Excess over the peer mean (µs) | 17.3 | 17.7 |
| ...of which kernel busy time (µs) | 17.0 | 17.3 |
| ...of which idle time (µs) | 0.4 | 0.4 |
| Busy excess: DeepGEMM FP8 gate/up (3072×4096) (µs) | 7.9 | 8.4 |
| Busy excess: DeepGEMM FP8 down (4096×1536) (µs) | 4.2 | 4.1 |
| Busy excess: `_fwd_kernel_ep_gather` (µs) | 2.1 | 1.9 |
| Busy excess: `_fwd_kernel_ep_scatter_2` (µs) | 1.6 | 1.4 |
| Busy excess: `fused_moe_kernel` (µs) | 1.1 | 1.2 |
| Per step: sum over layers of the mean over 32 ranks (ms) | 9.22 | 9.54 |
| Per step: sum over layers of the max over 32 ranks (ms) | 11.64 | 11.59 |
| Per step: sum over layers of the max over 32 ranks, busy time only (ms) | 10.77 | 10.79 |
| Critical rank's own routed-expert time (`critical02`) (ms) | 8.58 | 8.39 |
| Frontier routed term, max over EP lanes (ms) | 11.40 | 11.40 |

### 5. Reconciliation with Frontier's step (ms per step)

Native values are the `critical02` critical-path means. Frontier values are the ge08-configuration curve rows at 9 and 13 requests per engine (corrected on 2026-11-03; the D31.10 curve gave other 11.53 / 11.66 ms and body 50.66 / 50.78 ms).

| Block | Native t036 | Native t048 | Frontier t036 / t048 | Native − Frontier t036 / t048 |
| --- | --- | --- | --- | --- |
| Expert phase + combine: critical rank's routed time + combine transport on its rail + combine wait | 8.58 + 13.15 + 2.37 = 24.10 | 8.39 + 13.54 + 3.11 = 25.04 | routed 11.40 + combine 12.61 = 24.01 | +0.09 / +1.03 |
| Dispatch: transport on the critical rail + wait | 17.26 + 1.87 = 19.13 | 18.40 + 1.88 = 20.28 | 15.12 | +4.01 / +5.16 |
| Other device time on the critical path | 14.21 | 14.04 | stage + pre-dispatch + post-combine: 10.64 / 10.77 | +3.57 / +3.27 |
| Device body | 57.43 | 59.35 | 49.77 / 49.90 | +7.66 / +9.45 |

Native "other device time" for t036:
- Compute 9.10 ms: attention 1.75, dense GEMM 3.23, DSA indexer 0.66, FFN activation 0.56, norm 0.38, router 0.53, other 1.99.
- TP collectives 1.87 ms.
- Idle between kernels 2.92 ms.
- TP exit skew 0.22 ms and tail 0.11 ms.

## Observations and inferences

Observations (measured):

- The tables above.
- The native combine wait comes from one late rank per rail and step, and the late rank's extra time is kernel time in the routed-expert path.
- Frontier's routed term per step (11.40 ms) is within 0.25 ms of the native sum of per-layer maxima over the 32 ranks (11.64 / 11.59 ms).

Inferences (not tested):

- **The expert-phase lateness is routed-token load imbalance.** In that step, the late rank's experts receive more tokens, so its grouped GEMMs and gather/scatter run longer.
  - Evidence for: the excess sits in the token-dependent kernels, it is not engine-wide, and it changes between steps.
  - Not tested: the traces carry no routing data. A step-long slowdown of one GPU would show the same kernel pattern.
- **Frontier already charges this imbalance, through the per-layer maximum over EP lanes.** A DP wait term for the combine on top of it would count the same time twice.
- **What Frontier lacks on the DP side:**
  - the slowest-of-8-rails transport;
  - the attention-phase and step-start waits at the dispatch.

  Together these are 4.0 / 5.2 ms per step at these loads. P1 (collective-only, launch jitter only) reproduces 1.4 ms of rail excess and 1.0 ms of dispatch-side wait.
- **The heavy tail of the rail excess (slow steps) may come from network traffic sharing the D NICs,** for example NIXL KV pulls. The DP collectives cross nodes on the same rails.
  - Not tested: the D `server.log` reports KV transfers only as 10-second aggregates (for example `Num successful transfers=120, Avg xfer time (ms)=13.546`), with no per-transfer timing; Kineto has no NIXL annotations.
- **Frontier's non-MoE device time is 3.3–3.6 ms below the native critical path in this split, and 1.5–1.6 ms in a per-block split (corrected on 2026-11-03).** This was previously masked by reading Frontier's routed term as 2.8 ms too high. The native critical path includes 2.9 ms of idle between kernels. Corrected on 2026-11-03: ge08 prices kernel gaps from `evidence/d31_h200_step5_kernel_gap_proxy.csv` (0.430 µs per gap). The class breakdown is in `test_report_2026-11-03_nonmoe_device_time.md`.

## Verification limits

- **Equal-end assumption.**
  - Aligned end spread: p50 11–12 µs, p99 up to 55–101 µs.
  - Dispatch ends depend on arrival order by −3.3 to +4.7 µs, so per-call dispatch lateness carries a bias of that size. Over 87 layers this makes the dispatch systematic part uncertain by about ±0.35 ms.
  - Combine end deviations are within ±1.2 µs.
- **Transport is a min-peer estimate,** the last arriver's kernel duration including its own launch latency; it is not an operator profile.
- **Coverage.** Two windows (50 steps) of one workload, captured under Kineto profiling. The Frontier side uses the existing ge08 curve and was not rerun.
- **No routing data.** The load-imbalance inference rests on kernel names and durations only.
- **Mean vs median.** The `critical02` budget and this script use different reductions: critical-path means vs per-layer critical-rank sums. They agree to 0.1–0.2 ms on the DP total (34.64 vs 34.79 ms at t036).

## Next options (each needs YC's decision)

1. **CPU only (recommended first):** find why Frontier's non-MoE device time is 2.4–2.7 ms below native. Compare per-kernel classes and the 2.9 ms of idle between kernels with what the ge08 G run prices. No GPU and no modeling.
2. **Modeling:** a dispatch-side synchronization term (slowest-of-8-rails transport plus attention-phase spread), about 4.0–5.2 ms per step at these loads. It must not add a combine wait, which would double count the routed maximum. This needs a design and has a fitting risk (one workload).
3. **GPU:** test whether the slow steps coincide with KV pulls, with per-transfer timing.
4. **Accept** the G TPOT gap as a documented limitation.

## Evidence files

- Scripts: `evidence/d31_13_dp4_wait_decomposition/{dp_wait_decomposition.py, lateness_structure.py, rail_and_end_probe.py, expert_phase_kernels.py}`.
- Outputs: `evidence/d31_13_dp4_wait_decomposition/outputs/` (`p1_b16.json`, `native_t0{36,48}.json` with per-step and per-rail records, and all logs).
- Scratch copies: `/data/ycfeng/tmp/d31_13_wait/v2/`. The first-version outputs with the replaced gap split are kept in `/data/ycfeng/tmp/d31_13_wait/`.

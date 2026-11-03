# Test report: D31.13 follow-up 3, dispatch-side synchronization at DP4 (CPU only)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | Created: per-rail decomposition of the native DP4 dispatch AllGather time against Frontier's dispatch price, rare transport stalls and single-rank late launches, TP all-reduce null result, P1 DP4 and DP2 replays, KV-pull timing check and layer-0 engine arrival. |

## Question and result

Question (YC adopted option 5 of the follow-up 2 report): on the G topology (`h200_64` D side, DP4/TP8/EP32, 9–13 requests per engine), the native dispatch AllGather time on the critical path is **4.01 / 5.16 ms per step** above Frontier's dispatch price (t036 / t048). Split this into parts that follow from the configuration and parts tied to identifiable events. CPU only, from the existing Item 5 native traces and P1 replays. No GPU run, no modeling, no source change.

The earlier per-block figure (+4.70 / +5.70 ms) also counted the idle time just before each dispatch kernel on the critical path (0.69 / 0.55 ms). Most of that idle time is the normal launch gap before the NCCL kernel: 88 gaps of about 5 µs, 0.46 / 0.45 ms. Multi-millisecond gaps add 0.23 / 0.09 ms. This report covers only the time spent inside the dispatch kernel.

Result:

1. **The 4.01 / 5.16 ms splits into four parts (ms per step):**

   | Part | t036 | t048 | What it is |
   | --- | --- | --- | --- |
   | Typical transport above Frontier's price | +0.29 | +0.47 | Mean over the 8 rails of the AllGather transport (15.41 / 15.59) minus Frontier's 15.12. |
   | Rare events | 1.85 | 1.82 | In-kernel transport stalls longer than 1 ms, and single-GPU NCCL kernel starts delayed by more than 1 ms. |
   | Structural synchronization | 1.25 | 2.21 | Waiting for the slowest of 8 rails in ordinary layers (0.63 / 1.26), plus ordinary waits for the latest DP engine in layers 1–87 (0.62 / 0.95). |
   | Engine arrival at layer 0 | 0.62 | 0.66 | Engines reach the first MoE dispatch at different times. This follows the host time between steps. |
   | **Total** | **4.01** | **5.16** | Closes exactly. |

2. **Rare events are not rare per step.**
   - About 1 in 1,250 dispatch calls per rail stalls (28 of 35,200), but there are 88 × 8 such calls per step. At least half of the steps contain a rare event: the per-step value has median 1.00 / 1.28 ms, 90th percentile 4.40 / 4.91 ms and maximum 11.6 / 7.0 ms.
   - Two kinds of event appear, both only on the inter-node DP collectives:
     - **In-kernel stalls:** all DP peers enter the AllGather within 19–57 µs (median start spread), and one rail's transport then takes 1.4–12.3 ms longer than its median. t036: 16 calls in 11 of 27 steps, 7 of them at layer 0. t048: 12 calls in 11 of 23 steps, 5 at layer 0.
     - **Single-GPU late launches:** on one GPU, the routing and FP8 quantization kernels before the dispatch run back to back (gaps of 0.1–0.7 µs), and then the AllGather kernel starts 1.5–9.6 ms late. Its 3 DP peers wait inside their AllGather for that time. t036: 5 cases, all at layer 0 (9.58, 5.65, 5.15, 1.80, 1.74 ms). t048: 3 cases, at layers 0, 1 and 5 (2.87, 1.70, 1.45 ms).
   - The TP all-reduce (flashinfer one-shot, inside one node) never stalls. Across 29,484 / 25,116 calls, the largest value above the median is 4.1 / 3.3 µs.
3. **P1 replays show the structural part without the rare events.**
   - P1 DP4 at 8–32 tokens per engine: structural part 0.85–1.17 ms per step. In 35 replays there is 1 stall (b32, 1.37 ms), no late launch, and no launch gap above 200 µs.
   - P1 DP2: 0.27–0.45 ms per step, 1 late launch in 35 replays.
   - So the structural cost grows with the DP size, as expected for "slowest of N peers per layer". Native DP4 is above P1 DP4 (b8–b16) by about 0.2–0.3 ms (t036) and 1.15–1.3 ms (t048). In t048, one rail is elevated for 32–34 consecutive layers in some steps.
4. **KV pulls do not explain the structural part.**
   - Steps that overlap a decode-side KV pull have the same structural values as other steps. t036: mean diffuse rail excess 0.76 vs 0.57 ms, medians 0.42 vs 0.32. t048: 1.33 vs 1.21, medians 0.86 vs 0.93. The layer 1–87 wait is 0.68 vs 0.59 and 0.93 vs 0.95.
   - 6 of the 8 late launches fall in steps that overlap a pull. If they were independent of pulls, about 2.9 would be expected. But the late GPU is never on the engine that receives the KV. This is a timing correlation only, with 8 events.
5. **The layer-0 engine arrival follows the host time between steps.**
   - In 4 steps the previous step ended only about 0.9 ms earlier. There, the 4 engines reach the layer-0 dispatch within 0.06 ms of each other.
   - In the other 45 steps the host time between steps is 9–30 ms under tracing. There, the latest engine arrives 0.1–6.3 ms after the earliest (mean 1.37 / 1.12 ms; the dispatch wait it causes is 0.62 / 0.66 ms per step). The 7 ms difference between the traced and untraced step periods suggests that tracing lengthens these intervals.
   - The number of input-preparation kernels does not decide which engine is late. Of the 49 steps, the late engine had more of these kernels than the early one in 12, fewer in 10, and the same number in 27.

## Inputs, environment and commands

- Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (3.10.6). cwd `/data/ycfeng/Frontier/.worktrees/step5-preview`, `PYTHONPATH=$PWD`, `ulimit -v 31457280`, a `timeout` on every run. CPU only.
- Frozen simulator source `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify` at `604385e0`: not read by these scripts; clean after the work (`git status --short` empty).
- Native traces (Item 5, G topology D side, DP4/TP8/EP32, FULL_AND_PIECEWISE, `position_cyclic` routing): `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}.json.gz`. Matched decode steps: 27 at 9–10 requests per engine (t036) and 23 at 12–13 (t048). Steps that also run a prefill (KV joins) are excluded by `match_steps`.
- P1 replays: `/data/ycfeng/tmp/d31_13_p1_20261102/downloads/d31_13_p1_{dp4,dp2}_20261102a/collectives/sequence_profiled.jsonl`; cases `graph_decode_b{1,2,4,8,16,24,32}:spin=1:expert=1`, 5 replays each.
- Frontier dispatch price: 15.120 ms per step (88 layers), from the ge08-configuration curve of follow-up 2 (`test_report_2026-11-03_nonmoe_device_time.md`, section 1).
- KV pull windows (seconds from the trace window start; decode submit to join): t036 `0.355–0.629` (to dp2) and `1.405–1.644` (to dp3); t048 `0.297–1.247` (to dp3), `1.429–1.671` (to dp0) and `2.478–2.730` (to dp1). Window starts: epoch 1793270343.61 (t036) and 1793270356.548 (t048).

Scripts (diagnostic only) are in `evidence/d31_13_dispatch_sync/`. With `S` = that directory, `O=/data/ycfeng/tmp/d31_13_dispatch`, `N=/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01`, `P=/data/ycfeng/tmp/d31_13_p1_20261102/downloads`, `M=data/config/models/stepfun-ai__Step-5-Preview.json`:

```bash
for t in t036 t048; do
  timeout 900s python -B $S/dispatch_rail_structure.py native $N/load_$t.json.gz --model-config $M \
    --base-time-ns 1790857026000000000 --elevated-threshold-us 20 --stall-threshold-us 1000 --output $O/rails_$t.json
done
timeout 900s python -B $S/dispatch_rail_structure.py profiled $P/d31_13_p1_dp4_20261102a/collectives/sequence_profiled.jsonl \
  --model-config $M --elevated-threshold-us 20 --stall-threshold-us 1000 --output $O/rails_p1.json
timeout 900s python -B $S/dispatch_rail_structure.py profiled $P/d31_13_p1_dp2_20261102a/collectives/sequence_profiled.jsonl \
  --model-config $M --elevated-threshold-us 20 --stall-threshold-us 1000 --output $O/rails_p1_dp2.json
timeout 120s python -B $S/step_context.py $O/rails_t036.json --window-start-s 1793270343.61 \
  --pull 0.355:0.629 --pull 1.405:1.644 --step-period-s 0.07
timeout 120s python -B $S/step_context.py $O/rails_t048.json --window-start-s 1793270356.548 \
  --pull 0.297:1.247 --pull 1.429:1.671 --pull 2.478:2.73 --step-period-s 0.07
```

All runs exited 0. The kernel listings around late launches, the traced body distribution and the P1 DP4/DP2 table come from short read-only Python queries of these JSON outputs and the trace files. Their outputs are saved in `outputs/`.

## Method

- **Layout check.** Per rank and step, the script checks the expected decode sequence: 9 dense-prefix TP all-reduces, then per MoE layer a dispatch AllGather, a combine ReduceScatter and 3 TP all-reduces, then the logits all-gather. A step that does not match raises an error.
- **Clocks.** Each rail (TP rank index) has 4 DP peers on 4 nodes. Per-rank clock offsets are the median difference of collective end times against the rail's first peer; the largest accepted offset is 6 ms.
- **Transport** of a call on a rail is the shortest DP-peer duration: the peer that arrives last waits least, so its duration is closest to the pure transfer.
- **Critical rank** per engine and layer: the rank that starts the first TP all-reduce after the combine last (the rule of the 2026-11-02 report).
  - **Critical-rail excess** is the transport on the critical rail minus the mean transport over the 8 rails, averaged over engines.
  - **Critical wait** is the critical rank's dispatch duration minus its transport.
  - Mean transport + critical-rail excess + critical wait = the critical-path dispatch time per layer. The sum over 88 layers minus 15.12 ms is the native − Frontier difference.
- **Stall:** a rail's transport exceeds that rail's median by more than 1 ms. **Late launch:** on one rank, the NCCL kernel starts more than 1 ms after the latest end of all earlier kernels of the step.
- The **rare-event** part is the critical-rail excess in stall layers, plus the critical wait in late-launch layers, plus the layer 1–87 wait in stall layers. The **structural** part is the critical-rail excess in all other layers, plus the remaining layer 1–87 wait. **Engine arrival** is the layer-0 wait without late launches.
- **Layer-0 interval** per engine: from the end of the previous step's last combine (a collective, so all peers end together) to the layer-0 dispatch start. This difference does not depend on clock offsets. It is split into busy time (union of kernel intervals) and idle time.

## Results

### 1. Native dispatch ledger (ms per step)

| Term | t036 | t048 |
| --- | --- | --- |
| Critical-path dispatch kernel time | 19.13 | 20.28 |
| Frontier dispatch price | 15.12 | 15.12 |
| **Difference** | **+4.01** | **+5.16** |
| Mean-rail transport − Frontier | +0.29 | +0.47 |
| Critical-rail excess, total | 1.85 | 2.81 |
| … in stall layers | 1.22 | 1.55 |
| … ordinary layers | 0.63 | 1.26 |
| Layer-0 wait, total | 1.25 | 0.72 |
| … single-GPU late launches | 0.63 | 0.06 |
| … engine arrival | 0.62 | 0.66 |
| Layer 1–87 wait, total | 0.62 | 1.16 |
| … late-launch layers | 0.00 | 0.15 |
| … stall layers | 0.00 | 0.06 |
| … ordinary | 0.62 | 0.95 |

The combine ReduceScatter was decomposed by the same script but is outside this question. Its typical transport is 11.94 / 11.87 ms, below Frontier's 12.61 ms. The layer 1–87 wait inside the combine kernel is 2.43 / 3.18 ms. The 2026-11-02 report attributes this wait to expert-phase imbalance, which Frontier's routed maximum already carries.

### 2. Rare events

Dispatch stalls (one rail's transport above that rail's median, ms):

- t036: 12.27, 6.16, 4.44, 3.92, 3.21, 1.70, 1.54, 1.51, and 8 more between 1 and 1.5. Median start spread of the DP peers: 19 µs.
- t048: 7.68, 5.90, 5.13, 5.02, 3.80, 2.54, 2.28, 2.28, and 4 more. Median start spread: 57 µs.
- Combine: 3 stalls per window (4.27, 2.54, 2.24 and 2.85, 1.71, 1.43 ms).

Late-launch example (`outputs/late_launch_kernel_dump.txt`), t036 step 8. Times are µs after the end of the 9th TP all-reduce:

| Kernel | rank (dp1, rail 5), late | rank (dp1, rail 0), on time |
| --- | --- | --- |
| `fp32_router_gemm_kernel` | start −5.2 | start −5.9 |
| 14 routing and copy kernels | 6.6 to 28.8, gaps 0.4–0.7 | 6.6 to 30.0, gaps 0.4–0.6 |
| `per_token_group_quant_8bit_register_kernel` | 30.3 | 31.3 |
| `ncclDevKernel_AllGather_RING_LL` | **9616.1** (gap 9583.5), 330 µs | 42.9 (gap 9.2), 467 µs |

Nothing else runs on the late GPU during the gap. No other GPU of that step has a late launch over 1 ms. The late GPU's DP peers on rail 5 wait inside their AllGather until it arrives.

### 3. P1 replays (ms per step, dispatch)

| Case (tokens per engine) | DP4 transport | DP4 structural | DP2 transport | DP2 structural |
| --- | --- | --- | --- | --- |
| b1 | 6.96 | 1.10 | 4.34 | 0.28 |
| b2 | 7.14 | 1.11 | 4.37 | 0.45 |
| b4 | 9.99 | 1.15 | 4.41 | 0.27 |
| b8 | 14.01 | 0.94 | 5.90 | 0.35 |
| b16 | 14.60 | 1.06 | 7.70 | 0.43 |
| b24 | 14.62 | 0.85 | 7.95 | 0.40 |
| b32 | 14.95 | 1.17 | 8.16 | 0.41 |

Structural = critical-rail excess + layer 1–87 wait. P1 layer-0 waits are replay launch skew between ranks, not a step boundary, so they are not compared. Rare events in P1:

- DP4: 1 stall (b32, 1.37 ms) and no late launch.
- DP2: 1 late launch (b2) and no stall.
- TP all-reduce: largest value above the median 1.5–4.5 µs.

### 4. KV pulls

Output: `outputs/step_context_t0{36,48}.txt`. A step is counted as overlapping a pull when it starts no earlier than one traced step period (0.07 s) before the pull begins and no later than the join.

| Window | Steps in / out | Diffuse rail excess, mean (in / out) | Layer 1–87 ordinary wait (in / out) | Steps with stall (in / out) | Steps with late launch (in / out) |
| --- | --- | --- | --- | --- | --- |
| t036 | 8 / 19 | 0.76 / 0.57 | 0.68 / 0.59 | 4 / 7 | 4 / 1 |
| t048 | 11 / 12 | 1.33 / 1.21 | 0.93 / 0.95 | 6 / 5 | 2 / 1 |

Late-launch GPU vs receiving engine:

- t036: dp3 and dp1 during the pull to dp2; dp1 twice during the pull to dp3.
- t048: dp3 and dp2 during the pull to dp1.

### 5. Layer-0 engine arrival

Output: `outputs/step_context_t0{36,48}.txt` (section `layer0`) and `outputs/layer0_table.txt`.

- Engine spread at layer 0 (latest minus earliest arrival), mean over steps: 1.22 / 1.07 ms. Of this, 0.95 / 0.54 ms is busy time and 0.27 / 0.55 ms is idle time.
- Late-engine counts: t036 {dp0: 8, dp1: 5, dp2: 5, dp3: 8}; t048 {dp0: 5, dp1: 5, dp2: 2, dp3: 11}.
- Steps whose host time between steps is about 0.9 ms (t036 steps 1, 13 and 16; t048 step 10) have a spread of 0.04–0.06 ms. All their engines also have the short 105-kernel input preparation.
- Large spreads, ms:

  | Step | Spread | Busy | Idle | Late engines |
  | --- | --- | --- | --- | --- |
  | t036 step 5 | 3.75 | 0.27 | 3.52 | dp0, dp1 |
  | t036 step 12 | 4.01 | 1.59 | 2.45 | staggered over all 4 |
  | t036 step 23 | 6.34 | 2.85 | 3.50 | dp1 |
  | t048 step 4 | 2.82 | −0.03 | 2.88 | dp3 |
  | t048 step 13 | 2.82 | 3.14 | −0.34 | dp1 |

### 6. Tracing and the untraced reference

- The traced device body per engine-step has mean 57.43 / 59.35 ms, median 57.57 / 58.69 ms and 90th percentile 59.44 / 64.33 ms (`outputs/traced_body_distribution.txt`).
- The untraced host-probe forward span at 9 / 12 requests has median 57.82 / 59.06 ms and mean 60.18 / 61.99 ms (`evidence/d31_h200_64_native_decode_steps_20261027.txt`). So the untraced run also has a right tail.
- The median traced step has 1.0–1.3 ms of rare events in its dispatch time. The untraced median is not lower than the traced one. This does **not** show that the untraced run is free of these events. The two intervals have different boundaries: the untraced span runs from host forward start to forward end. So the comparison cannot settle the question.

## Observations and inferences

- **Observation:** every rare event is on an inter-node NCCL collective (dispatch or combine). None is on the in-node flashinfer TP all-reduce.
- **Observation:** a late launch is a delay on one GPU between on-time preceding kernels and the NCCL kernel. Nothing else runs on that GPU in the gap.
- **Inference (unverified):** both event kinds come from host-side delays. Graph-captured NCCL network collectives depend on a host thread: a host callback before the kernel, or the network proxy thread during the transfer. The flashinfer all-reduce has no such dependency. Kineto/CUPTI tracing adds host load, so tracing may make these events more frequent. This was not tested.
- **Observation:** the structural part grows with the DP size (P1: about 1.0 ms at DP4, about 0.4 ms at DP2). Frontier prices a typical transport per layer, with no slowest-of-N term. In native DP4 it is 1.25 / 2.21 ms, against 0.85–1.17 in P1 DP4.
- **Inference:** the extra structural time in t048 (about 1.15–1.3 ms above P1) comes from persistent per-rail slowdowns over tens of layers. It is not tied to KV pulls.
- **Observation:** engine arrival spread at layer 0 is close to 0 when the host time between steps is short. It is 0.1–6.3 ms when that time is 9–30 ms under tracing.

## Verification limits

- Native data is traced (Kineto/CUPTI). Rare-event frequency and the host time between steps may differ without tracing. The trace export also blocked the engine at the start of t048.
- Only 2 windows (50 steps) at one load point per window; 8 late launches and 28 dispatch stalls in total.
- Steps that also run a prefill (KV joins) are excluded, so the effect of a join step itself is not measured.
- P1 layer-0 waits are launch skew between ranks in the replay, not comparable to native step boundaries.
- Side observation, not examined: P1 DP4 b16 combine transport is 12.39 ms against 5.45–6.12 ms at b8, b24 and b32.
- The KV-pull comparison uses step start times and coarse pull windows (decode submit to join), not the measured transfer intervals.

## Next options (each needs YC's decision)

1. **Record the rare events as an environment effect.** About 1.8 ms per step; host-side, inter-node collectives only. Document as a limitation with the tracing caveat. No code change.
2. **Model a DP synchronization term (slowest of N peers per layer).** Price it from P1: about 1.0 ms per step at DP4 (8–32 tokens per engine) and about 0.4 ms at DP2. G TPOT would move up by about 1.0 ms out of the 7.1 ms gap. E would move up by about 0.4 ms; its ge08 rows must be rechecked. This is Frontier modeling plus a source change.
3. **Untraced GPU check.** One native DP4 decode run with lightweight timing (no Kineto): measure whether the stalls, late launches and the layer-0 engine spread persist. Needs a GPU allocation and approval.
4. **Deferred option 1 (TP all-reduce price basis).** It makes G TPOT 1.2–1.45 ms faster. Done alone, it widens the G gap. Done together with option 2, the two roughly cancel, but each component then follows its measurement.
5. **Accept** the remaining G TPOT gap as a documented limitation.

Recommendation: option 1 now, plus option 2 together with option 4 as one modeling change (both are P1- or measurement-based component corrections; net G TPOT change about −0.2 to −0.45 ms). Then the remaining G gap is stated as rare events (about 1.8 ms), routing kernels specific to the native benchmark (about 1.1 ms), engine arrival at layer 0 (about 0.6 ms) and the combine side.

## Evidence files

`evidence/d31_13_dispatch_sync/`:

- `dispatch_rail_structure.py`, `step_context.py` (diagnostic only).
- `outputs/rails_{t036,t048,p1,p1_dp2}.json.gz` and `.log`: per-step and per-case results.
- `outputs/summary_all.txt`: summaries for both windows and P1 DP4.
- `outputs/step_context_t0{36,48}.txt`: KV-pull table and layer-0 engine table.
- `outputs/late_launch_kernel_dump.txt`: kernels around the late launches.
- `outputs/layer0_table.txt`: per-engine layer-0 intervals.
- `outputs/p1_dp4_dp2_structural.txt`: the P1 DP4/DP2 table.
- `outputs/traced_body_distribution.txt`: traced body and rare-event distribution.

# Test report: what slows native G PREFILL (TTFT measurement design and result, D31.13)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-02 | First version: measurement design, CPU result from the existing host-probe runs, optional GPU follow-up. |

## 1. Question

ge08 G fails TTFT (mean −12.19%, p95 −20.75%). Native G PREFILL stage (proxy submit → prefill response) averages 812 ms against 588 ms at E, and in `prefill_overlap.py` it was longer when the previous request's post-prefill phase (KV pull plus first decode step) overlapped it. The ge08 record inferred an interference between the KV pull and PREFILL. YC asked for a design that measures this interference only (no modeling; GPU use needs separate approval).

## 2. Measurement design

Three explanations predict different measurements on the PREFILL engines:

| Hypothesis | Mechanism | Prediction |
| --- | --- | --- |
| H1 network | The KV READ out of P shares NICs/PCIe/HBM with the prefill's EP collectives | The prefill step's device time grows with the overlap |
| H2 wave | A request whose KV is still held on P keeps the P DP wave running, so more dummy forwards run | DP waves last longer than 16 forwards and end after the previous request's first token |
| H3 backlog | The P GPUs are still running earlier queued work (the DP wave's dummy forwards) when the next prefill arrives | The host waits for its own GPU before launching the prefill; the prefill's device time stays constant |

The native host-probe runs already hold the needed stamps for every PREFILL engine and every step: host entry, the first side-storage `.tolist()` (entry, return, and whether the previous step's device work was still pending), DP sync ordinal, launch, and CUDA-event device span. The runs use the same workload and engine settings as the reference runs:

- G: `h200_64_hostprobe01` (job `exp-1027-141317-610373`), probe perturbation PASS (TTFT +1.64 ms, within the clean repeat range of 9.73 ms).
- E: `h200_32_hostprobe03`, perturbation `PERTURBED` (TTFT bias small; used only as the contrast case).

So the first stage needs no GPU. Two CPU scripts (`evidence/d31_13_ttft_prefill_wait/`):

1. `prefill_stage_decomposition.py`: per formal request, the proxy record names the PREFILL DP engine (`remote_engine_id`); the request's 6128-token step on that engine (TP rank 0) splits the stage into `to_entry` (submit → step entry), `device_wait` (the `.tolist()` wait for the engine's own pending GPU work), `host_rest` (rest of entry → launch), `span` (device time of the prefill step) and `after_device` (device end → response). It also measures how much of the previous request's post-prefill phase falls inside this prefill's device span.
2. `prefill_wave_steps.py`: joins the four engines by DP sync ordinal; counts the forwards between consecutive prefills, finds where each DP wave ends (all hosts idle > 50 ms), the device time of the wave's dummy forwards, and the host time of the wave end against the previous request's prefill response and first token.

Clocks: the proxy, client and PREFILL engine 0 share one node and its monotonic clock; other engines are mapped through wall time. Check: the smallest `to_entry` is 6.1 ms and the smallest `after_device` is 3.7 ms, both positive, so the cross-node error is below a few ms. The five parts add up to the stage exactly (residual < 1e-6 ms).

Commands (local host, `/usr/bin/python3` 3.x, CPU only, `ulimit -v 31457280`, `timeout 600s`/`900s`), run in `/data/ycfeng/tmp/d31_ttft_design/`:

```bash
python3 prefill_stage_decomposition.py /data/ycfeng/tmp/step5_d31_workload_20261027/h200_64_hostprobe01/stage g_hostprobe01_decomposition.json
python3 prefill_wave_steps.py /data/ycfeng/tmp/step5_d31_workload_20261027/h200_64_hostprobe01/stage g_hostprobe01_waves.json
python3 prefill_stage_decomposition.py /data/ycfeng/tmp/step5_d31_workload_20261027/h200_32_hostprobe03/stage e_h200_32_hostprobe03_decomposition.json
python3 prefill_wave_steps.py /data/ycfeng/tmp/step5_d31_workload_20261027/h200_32_hostprobe03/stage e_h200_32_hostprobe03_waves.json
```

All four exit 0; 384/384 formal requests matched in both runs.

## 3. Results

PREFILL stage split, mean (p10–p90), ms:

| Part | G (DP4) | E (DP2) |
| --- | --- | --- |
| Stage (submit → response) | 817.9 (656.3–970.2) | 589.2 |
| `to_entry` | 14.5 | 11.9 |
| `device_wait` | **185.9 (22.6–340.3)** | **1.0 (0–0)** |
| `host_rest` | 30.6 | 29.2 |
| `span` (prefill device time) | **570.0 (564.6–577.2)** | 529.9 (529.6 p50, 532.1 p90) |
| `after_device` | 16.8 | 17.1 |
| Stage − `device_wait` | 632.0 (620.8–642.5) | 588.2 |

- At G the stage correlates with `device_wait` at r = 0.97; without it the stage is nearly constant at 632 ms.

Overlap with the previous request's post-prefill phase (G):

| Group | n | Stage | `device_wait` | `span` |
| --- | --- | --- | --- | --- |
| Previous phase inside this span ≤ 10 ms | 277 | 857.7 | 226.9 | 570.0 |
| Previous phase inside this span > 100 ms | 76 | 697.1 | 61.8 | 571.0 |

- Slope of `span` against the overlap inside the span: 0.005 ms per ms (r = 0.04).

DP waves on the PREFILL engines:

| Item | G | E |
| --- | --- | --- |
| Consecutive prefills 16 forwards apart | 238 of 384 | 382 of 384 |
| Wave length when it ends before the next prefill | 16 forwards in 188 of 262; shorter in 74; never longer | 16 in 382 of 383 |
| Next prefill joined a running wave | 122 | 1 |
| Device time of an all-dummy forward, p50 (mean) | 31.2 (32.6) ms | 24.5 (24.6) ms |
| Wave end (host) after the previous prefill response, mean | 64.0 ms | 59.0 ms |
| Previous request's first token after the wave end, mean | 294.6 ms | 263.1 ms |
| Device work per request (paired forward + 15 dummy forwards), p50 | 589.3 + 472.9 = **1,062 ms** | 552.8 + 367.4 = **920 ms** |

## 4. Conclusions

1. **H1 is rejected at about 1 ms resolution.** The prefill's own device time does not change when the previous request's KV pull and first decode step overlap it (570.0 vs 571.0 ms).
2. **H2 is rejected.** The P DP wave ends on the host 59–64 ms after the previous prefill response, about 260–295 ms before that request's first token, and never runs longer than 16 forwards. A request whose KV is still being pulled does not keep the wave running.
3. **H3 is confirmed.** The whole G variation is the time the prefill waits for its own GPU to finish queued work: the 15 dummy forwards that every DP wave runs after a prefill (the 16-forward wave of calibration item 4). The host issues them every ~5.6 ms, but each takes about 31 ms on the GPU at DP4. One request at QPS 1 brings about 1,062 ms of P device work at G, more than the 1,000 ms between arrivals, so a backlog builds until a request joins a running wave and shortens it (sawtooth). At E the same work is 920 ms, so no backlog.
4. The earlier ge08 inference "KV-pull and PREFILL interference" is withdrawn. The overlap correlation came from timing: a request arriving soon after the previous prefill response meets the most backlog, and that is also when the previous request's post-prefill phase overlaps it most.
5. For later modeling work (not done now): Frontier ge08 has no PREFILL wait (0.1 ms) and a 685.3 ms prefill, against native about 186 ms of backlog wait plus 632 ms of other PREFILL time. The 31 ms all-dummy forward at DP4 is the decode collective pattern at width 1, the same measurement family as P1.

## 5. GPU follow-up (optional; needs YC approval; not recommended now)

The CPU result already measures the phenomenon. A GPU run would only confirm causality:

- Native G (64 H200, same image and settings, host probe on), arrival interval 1.15 s instead of 1 s. Prediction: `device_wait` near 0 and stage near 632 ms, because device work per request (1,062 ms) fits.
- Cost: about 45–60 minutes on 64 H200, after P1 (P1 holds 48 of the 64-GPU cap).

## 6. Limits

- One host-probe run per case; probes perturb timing (G within the clean repeat range).
- Step stamps from TP rank 0 of each engine; TP-rank spread not checked.
- The previous request's KV pull is bracketed by its prefill response and first token, not timed per NIXL READ.

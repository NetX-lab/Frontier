# D31 Item2b operator run: Failed

- Run ID: `item2b_curves_decode_dp4_20261029_02`
- Exact RJob: **`exp-1030-033947-735249` — Failed**
- Replica: `exp-1030-033947-735249-cfcd2084` — Failed, container **exit 1**, restart count **0**.
- Launcher PID `2612366` naturally terminated with **exit 1** at `2026-10-29T19:51:36.497329+00:00`. Its terminal receipt and log are collected.
- Submitted **once** locally through personal Python RJobBackend as `i-fengyicheng`, `STEPMIND_BACKEND=rjob`; `step_main`, non-preemptible, **1 replica × 1 H200**, 8 CPUs. The unchanged SDK memory request is `mem_gb=32`, observed platform request/limit **32000Mi**.
- NFS: `100.96.128.195:/data/ycfeng/tmp/step5_item2b_curves_20261029_02/stage:/data/ycfeng/tmp/step5_item2b_curves_20261029_02/stage`. Platform-added tenant mount was not accessed; all cloud output reads/writes stayed under the authorized personal directory.
- Image: `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`
- Source: `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-a0833ac` at `a0833acf0761121da358be50b0836480c6dc8576`; clean source worktree and all **3441** sealed stage hashes reverified. No repository, staged source, task docs, or predictors changed.

## Failure and timeline (UTC)

The first `train_cuda_event` invocation failed at **2026-10-29T19:51:29.358976+00:00**:

```text
ValueError: Position profiling requires a resolved Step routed group at MoE-TP1/EP16
```

The actual YAML/command requested MoE-TP1/**EP32**. The sealed runtime wrapper at `frontier/profiling/moe/moe_wrapper.py:199-202` explicitly rejects `expert_parallel_size != 16` in the `position_cyclic` path. This is an actual workload/runtime validation failure, not submission/authentication failure or an auxiliary analysis error. Progress remained **0/864**. The four earlier dry-run receipts were planning-only and did not establish runtime execution success.

Container execution was `2026-10-29T19:50:53Z` to `2026-10-29T19:51:30Z`. Platform finish was `2026-10-29T19:51:32Z`; the native launcher emitted `Job Stop` cleanup at `2026-10-29T19:51:35.559Z`, **after** the worker exception and failure. No operator stop was requested and the launcher was not killed. No resubmission was attempted.

## Artifacts and row counts

Exact cloud output: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_02`. Read-only collection via personal `shai-ycfeng` mapping `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_02`; both collected files match remote SHA256.

| Invocation | State | Log | CSV rows / expected |
|---|---|---|---|
| train cuda_event | Failed before first cell | collected | 0 / 864 |
| train record_function | Not started | missing | 0 / 864 |
| heldout cuda_event | Not started | missing | 0 / 288 |
| heldout record_function | Not started | missing | 0 / 288 |

**2 cloud files collected, 1 of 4 logs, 0 CSVs, 0 of 2304 timing rows.** Split paths were preserved; no held-out data was produced or merged.

- `artifacts/train_cuda_event_worker.log` — 172955 bytes.
- `artifacts/train/moe/compute/h200/moe_config.yaml` — 966 bytes; configuration metadata only, not numerical result metadata.
- `artifacts/_operator_evidence/native_source_preflight.json` and `worker_identity.json` are explicitly derived operator evidence, not additional cloud results.
- Missing CSVs and all three unstarted-producer logs are enumerated in `result.json`. Per-result native facts/selected callables were **not produced**; no empty results are represented as PASS.

## Worker/native identity

Node `gpu-h200-0714.lgcm.sh.istep.fun`; `nvidia-smi` showed one NVIDIA H200. Host driver **570.124.06**; effective libcuda `/usr/local/cuda-13.0/compat/libcuda.so.580.82.07`; torch **2.13.0+cu130**; vLLM **0.1.dev22912+g8224bb82f** from `/usr/local/lib/python3.12/dist-packages/vllm`. Python **3.12** is supported by native import origins; exact interpreter/patch version is **UNKNOWN**, not printed.

Offline dependencies were ready (`pandas 3.0.5`); no `WORKER_INSTALL` appeared. Native-source preflight completed once and matched all **53** installed source pins, the pinned image, model-config SHA256 `e535c5c9e6385e5c39d55daf346fc0b42dd93496bf5e540ea442168b2524bb63`, adapter `step5_position_cyclic`, and this generation. Callable facts were empty because native measurement did not reach result production. No NCCL values were changed; none were exposed in selected job/replica specs, and actual inherited worker values remain UNKNOWN without an environment dump.

## RCA coverage and limitations

Bundled personal Python collector completed **8/8 reads successfully**, bound to exact RJob UID `ece7f41a-66c9-4287-9c14-68dd8e18b69f`, replica UID `94632bea-ca5f-4ce5-9c8e-944b355db4d9`, verified ownership, node and incident window:

- live Events: RJob **3**, replica **6**; all pages;
- historical Events: RJob **3**, replica **1**; all pages; empty returned `involvedObject` fields retained without fabrication;
- incident logs: **130 / limit 500**, `2026-10-29T19:49:30Z`–`2026-10-29T19:52:30Z`;
- all-operation audits: RJob **16**, replica **1**, complete; create/update only, returned changed-data fields null;
- existing DeepScan: **0** flows, complete.

No positive preemption/eviction/OOM evidence appears in these returned records or container state. This is not an exhaustive node/cgroup exclusion. Initiating manual-stop actor/reason/request-time remain **UNKNOWN**; the system-stop reason and later launcher cleanup are not substituted for initiating evidence. Deeper Sherlock reads were unnecessary for the explicit timestamped application exception and were not performed.

All native timing rows, CV, kernel counts, held-out latency, per-result native bindings and runtime coverage remain unverified. **No timing admitted; no predictors published or changed.** Parent owns source repair, integration and numerical admission. No further GPU campaign was started.

Evidence: `submission.json`, `status_latest.json`, `status_history.jsonl`, `launcher.log`, `launcher_terminal.json`, `cloud_inventory.json`, `first_worker_traceback.txt`, `rca/`, `rca_summary.json`, `final_integrity.json`, and `result.json`.

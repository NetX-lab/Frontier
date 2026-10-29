# Test report: D31 Item 5 native DP4 device timeline

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record offline preparation and Pi execution assignment; native results pending. |

## Scope and expectations

Attribute the 7–9 ms DP4 decode device-body gap at 9–16 requests per engine. Reuse existing `canonical_stage.py` and native timeline analysis. No whole-step time table enters prediction. This diagnostic is never a native calibration reference. Expected native result: one non-preemptible 64-H200 `step_main` job; three complete workload repeats; three profiler windows on all four decode nodes; traces permit phase attribution at the intended load. Auxiliary checks remain soft gates.

## Environment and inputs

- Clean source: `/data/ycfeng/Frontier/.worktrees/step5-d31-native-f111e1c`, detached `f111e1c38a6764b03241d3e5357fc8829af22bc8`.
- Build/verify: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (Python 3.10.6); dry run: `/data/ycfeng/tmp/stepmind-env/bin/python`.
- `TMPDIR=/data/ycfeng/tmp`, `PYTHONDONTWRITEBYTECODE=1`, `ulimit -v 31457280`, each offline command under `timeout 60s`.
- New workspace: `/data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01`; cloud output `/mnt/codesign-exp/ycfeng/frontier/step5_native_pd/d31_h200_64_devtl01_20261029`.
- Input and receipts retained in `evidence/d31_item5_devtl_20261029/`.

## Commands

From the clean source directory, with the environment above:

```bash
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python tests/integration/step5_pd/canonical_stage.py build \
  --run-definition /data/ycfeng/tmp/d31_item5_20261029/run_input.json \
  --stage-dir /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage \
  --workspace /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01 \
  --output-dir /mnt/codesign-exp/ycfeng/frontier/step5_native_pd/d31_h200_64_devtl01_20261029 \
  --model-dir /data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/reference_inputs \
  --image-source-hashes /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication/installed_source_sha256.txt \
  --probe-dir /data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage \
  --runtime-source-root /data/ycfeng/tmp/d29_published_sources01/source \
  --launcher-scope /data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage/launcher_scope.py \
  --case h200_64 --kind device_timeline --job-tag d31h20064devtl1029a
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python tests/integration/step5_pd/canonical_stage.py verify --stage-dir /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python tests/integration/step5_pd/submit_native_pd.py --config /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage/config.json --launcher-scope /data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage/launcher_scope.py --dry-run
bash /data/ycfeng/codex-home/skills/ds4-exec/scripts/run_ds4.sh d31-h20064-devtl-submit-1029a /data/ycfeng/Frontier/.worktrees/step5-d31-native-f111e1c /data/ycfeng/tmp/ds4_runs/prompts/d31-h20064-devtl-submit-1029a.md
```

## Observations

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Existing host-probe load at 36/48/60 s | 9–16 requests/engine | 9–10 / 12–13 / 14–15 over the first 2 s of each window, all four engines | PASS |
| Offline stage verification | Exact staged inputs; correct native geometry | 37 files; TP8/DP4/EP32 per role | PASS |
| StepMind dry run | 64 H200, non-preemptible, step_main, local source | 8×8 H200, false, step_main, new workspace | PASS |
| Warm-up | Complete 780 s length sweep configured | duration_s=780, 2 long requests/lane, lane interval 0.1 s | PASS (configuration only) |
| Formal inputs | Diagnostic exemption | NOT_REQUIRED from formal_release.validate | PASS |
| Pi executor | Existing HOST service, expected route | session b84f1974-bfba-4033-97c9-4a054bdb9d21, custom/deepseek-v4.1-flash-sys, high | PASS |
| Native execution and phase attribution | Terminal business evidence and traces | Pending | NOT RUN |

## Verification limits

No simulator source or measurement table changed, so this preparation does not rerun the 77-case fidelity matrix. The previous verified 77/77 remains the current evidence. The selected windows are supported by previous native observations; actual profiled request counts must still be checked. No new E2E prediction or accuracy acceptance is claimed.

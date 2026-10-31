# D31 Item 2b qualified input-path and initialization preflight — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify all six required role/family paths and the normal initializer's first changed cache key; preserve the first mapping error. |

The input-path preflight passes for both H200 topologies. The normal initializer remains incomplete: it reaches a real new cache key and an auxiliary preflight hook stops before estimator creation. No model is fitted, relabeled or predicted. No routing or E2E result is admitted.

## Execution and evidence

- Frozen source: `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031`, clean `cabcff41ad79be34adff4e971288e26a717f5b36`.
- Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`; `3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]`.
- Entry: `/data/ycfeng/tmp/d31_input_integration_20261031_01/init_preflight02.py`; the compressed exact source and its first generation are retained in `evidence/d31_input_integration_20261031_01/`.
- New options: `/data/ycfeng/tmp/d31_input_integration_20261031_01/{h200_32,h200_64}/predictor_options02.json`. The only option changes are `moe_input_file` and `moe_kernel_only_input_file`. The diagnostic command also selects position_cyclic and relocates the collective CSV to the identical candidate-worktree file; the original balanced command remains retained.
- Exact argv, source command SHA, options SHA, resolved paths and exception are in `{case}_preflight02_result.json`, `{case}_preflight02_command.json` and `{case}_preflight02_exception.txt`. `evidence_receipt01.json` binds all 26 copied/compressed artifacts.

Exact execution, once per case:

```bash
ulimit -Sv 31457280
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B \
/data/ycfeng/tmp/d31_input_integration_20261031_01/init_preflight02.py h200_32
```

The second command differs only in its final case argument, `h200_64`. Actual launcher output is saved in each case's `init_preflight02.log`; both commands exit 0 because the entry reports its incomplete initializer as a diagnostic result, not a successful initialization.

## Expected and observed results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Actual CLI configuration | Normal SimulationConfig accepts each saved case and new inputs | Both parse; source/candidate collective CSV SHA matches | PASS |
| Role substitution | Use the actual str(ClusterType) spelling | `prefill` / `decode`, from BaseIntEnum.__str__ and normal path resolution | PASS |
| Required MoE families | P CUDA_EVENT + KERNEL_ONLY; D KERNEL_ONLY | All six required paths exist and resolve to original qualified gzip files | PASS |
| Independent attention families | Preserve CUDA_EVENT attention requirements without inventing D MoE rows | D manager family union includes KERNEL_ONLY and CUDA_EVENT; D generic/MoE families require KERNEL_ONLY only | PASS |
| First normal cache request | Detect the effect of changed options using the same frame and layer contract | 40-row input_layernorm CUDA_EVENT; both new keys differ from existing original-options key | PASS |
| Original cache presence | Keep original key and artifact intact | input_layernorm_5d28ce9b.pkl exists in both original inventory caches | PASS |
| No duplicate fit | Stop before estimator creation at first real cache miss | 0 estimator fits, 0 new pickle files, no model-name or hash mutation | PASS |
| Full normal initialization | All required models loaded/created | Auxiliary hook stops at first cache miss | INCOMPLETE |
| Actual position-priced schedule / routing / G/E | Must follow complete support/input prerequisites | Not executed or admitted | PENDING |

| Topology | Prior-options key | New-options key | Selected frame rows | Full initializer |
| --- | --- | --- | ---: | --- |
| H20032 / DP2 | `5d28ce9b` | `5a5ee2af` | 40 | NEW_CACHE_REQUIRED |
| H20064 / DP4 | `5d28ce9b` | `6faa27cf` | 40 | NEW_CACHE_REQUIRED |

## Original failure and limits

The first mapping followed an incorrect handoff assumption that str(ClusterType) was uppercase. The normal initializer resolves lowercase paths. All first-generation options, resolved missing paths, cache requests and logs remain unchanged in evidence. Generation02 changes the directory mapping only and confirms all required paths exist. The original design's lowercase example was correct; its history now records the executable verification.

This inspection tests the actual configuration and normal model-manager initializer only up to its first cache miss. The auxiliary hook raises NewCacheRequired from estimator creation; it does not substitute values or override a cache key. It does not establish all later cache keys, later source validation, final initialization or a position-priced workload. Input content hashes and original CV/heldout outcomes are reused from the completed export and six numerical reviews; large gzip contents are not reaudited. The existing six models and 77/77 fidelity are not rerun. Original PREFILL/source96/L2 limitations remain, and no closed CV diagnostic is retried.

Next: consume both original support02 terminal outputs and complete-group transitions; then resolve production cache generation under the exact selected input configuration, actual position-priced coverage and routing review before new clean G/E. D31.10 and the 10% gate remain unchanged.

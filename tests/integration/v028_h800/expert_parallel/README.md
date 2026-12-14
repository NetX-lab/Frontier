# Qwen3 expert-parallel semantics on vLLM 0.28.0

The `tests/integration/v028_h800` directory and `cache/v028_h800_t01` cache name serve both H200 and H800. Pass the selected device to each submission entry point; the shared table in `tests/fixtures/v028_gpu_devices.py` supplies the platform tag, charged group, expected GPU name, artifact root, Frontier device names and experiment ID.

Ticket 01 dry-run example:

```bash
python tests/integration/v028_h800/submit_t01.py --device h200 --dry-run
```

Ticket 16 prints the complete single-node plan without importing the StepMind SDK or calling the platform. It reads the pinned image, resource defaults, cloud-volume mount and dummy-model directory from Ticket 01:

```bash
python tests/integration/v028_h800/expert_parallel/plan.py --device h200 --dry-run
```

Use `--device h800` to select H800. `plan.py --submit` takes the same required device argument. The selected device is passed to the worker through `FRONTIER_V028_DEVICE` in the job environment.

The worker runs TP2/EP2, TP4/EP4 and TP8/EP8 sequentially on one 8-GPU node of the selected device. For every layout it runs two separate servers:

- `clean`: D2 defaults, explicit dummy weights, prefix caching off, DP 1 and expert parallel enabled. It captures one profiler window for prefill, one for a mixed prefill/decode interval and one for pure decode with vLLM 0.28.0 `profiler_config`. Profiler writes go to a worker-local temporary directory; completed phase traces are archived to the durable `clean/traces` directory, and shutdown or partial-failure files are archived after server cleanup.
- `diagnostic`: the same request sequence with `--enforce-eager`. `sitecustomize.py` installs the observer only when `FRONTIER_EXPERT_ROUTING_OUTPUT` is set. It copies router-selected expert IDs after selection without changing them or choosing a routing distribution.

All durable files go under `<artifact-root>/expert_parallel/<run-id>/`, where the shared device table selects the artifact root. The worker prints the run ID and writes `summary.json`. After the RJob ends, run one CPU analysis command for all three layouts:

```bash
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python \
  tests/integration/v028_h800/expert_parallel/trace.py analyze-run \
  --run-root <artifact-root>/expert_parallel/<run-id> \
  --experiment-config tests/integration/v028_h800/expert_parallel/experiment.json \
  --model-config data/config/models/qwen3-a3b-30b-moe.json \
  --output <artifact-root>/expert_parallel/<run-id>/analysis.json
```

The output is written to `analysis.json` on the cloud volume. The trace report includes per-trace and combined SHA-256 hashes; logged parallel configuration; collective kernel names, operation, process group, participant count, payload and implementation classification; all-to-all and dispatch/combine evidence; and graph evidence for each phase. Missing trace metadata is `unknown`. The routing report includes the observed local expert map for each layer, per-step expert counts when the EP ranks recorded the same route matrix, per-rank EP loads and max-to-mean imbalance, and total-variation-distance comparisons against Frontier's existing `balanced` and `random` implementations. Partial rank coverage or differing route matrices remain explicit in the report.

## Source expectations to verify against native output

At vLLM v0.28.0, `FusedMoEParallelConfig.use_all2all_kernels` checks EP together with DP, PCP and sequence parallel sizes at `vllm/model_executor/layers/fused_moe/config.py:1056-1059`; its EP layout construction sets MoE TP to 1 and derives EP size from input TP at `1208-1254`. `ParallelConfig` defaults expert placement to `linear` at `vllm/config/parallel.py:178`; `determine_expert_map` assigns contiguous expert ranges at `vllm/model_executor/layers/fused_moe/expert_map_manager.py:22-80`, and the manager logs the effective map at `243-255`. `FusedMoERouter.select_experts` returns selected IDs and documents that they are global logical IDs when EPLB is off at `vllm/model_executor/layers/fused_moe/router/fused_moe_router.py:45-81`. `MoERunner` gates dispatch/combine on DP or sequence parallelism and PCP collectives on PCP size at `vllm/model_executor/layers/fused_moe/runner/moe_runner.py:776-823`. `FULL_AND_PIECEWISE` maps to FULL decode and PIECEWISE mixed modes at `vllm/config/compilation.py:59-69,630-634`. These are source expectations only; the native trace and engine logs supply the reported results.

The routing hook is expected to run with the planned D2 defaults. `KernelConfig.moe_backend` defaults to `auto` (`vllm/config/kernel.py:176`); on Hopper, the unquantized backend order places Triton before FlashInfer (`vllm/model_executor/layers/fused_moe/oracle/unquantized.py:62-73,284-291`). `TritonExperts` is modular (`vllm/model_executor/layers/fused_moe/experts/triton_moe.py:59-83`), and `MoERunner._apply_quant_method` calls `router.select_experts` on its modular path (`vllm/model_executor/layers/fused_moe/runner/moe_runner.py:534-555`). The run must still confirm the chosen backend in its engine log and produce route records; no routes makes the diagnostic run fail.

The routing observer wraps the v0.28.0 `MoERunner.forward` and `FusedMoERouter.select_experts` APIs. It requires the diagnostic run to use eager execution because copying selected IDs to CPU during graph capture would alter capture behavior. The clean run retains D2's graph defaults. Diagnostic timings are not used as clean performance evidence.

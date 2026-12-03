# Step-5-Preview collective measurements

The [vLLM collective benchmark](../../frontier/profiling/collectives/vllm_collective_benchmark.py) measures calls on the native vLLM TP and DP groups. The [forward description](../../frontier/profiling/collectives/vllm_forward_collectives.py) derives the payloads from model geometry, parallelism and the per-lane token vectors. For the measured inputs shipped with the simulator, see the [Step-5-Preview version document](../general/vllm-step-5-preview.md#measured-data-in-the-repository).

## Inspect the measurement plan without GPUs

Run from a clean, committed checkout using the simulator's Python environment. The [package builder](../../tests/integration/step5_comm/prepare.py) records the commit and input hashes and requires a new stage directory inside the checkout. The commands below write under `outputs/`. They list the calls and inspect the staged launch configuration without constructing a platform client or submitting a job.

```bash
export PYTHONPATH="$PWD"
plan=s0  # Choose s0, s1 or s2.
stage="$PWD/outputs/step5-collectives/$plan"
python tests/integration/step5_comm/prepare.py \
  --definition "tests/integration/step5_comm/${plan}_run.json" \
  --stage-dir "$stage" --run-id "$plan"
python -m frontier.profiling.collectives.vllm_collective_benchmark \
  --vllm_version step-5-preview --config "$stage/benchmark.json" --list-cases
python tests/integration/step5_comm/submit.py \
  --config "$stage/job.json" --dry-run > "$stage/launch-plan.json"
```

S0 covers ten scenarios with ten calls each, one shuffled pass, five repeats and five calls per repeat. The stage definitions describe the original measurements. The plan lists shapes and call multiplicities; only a native run produces timings. For native profiling, use the version document's pinned runtime and a launch configuration for your own hardware, mounts and storage.

| H800 plan | GPUs per role | TP / DP / EP | Scenarios | Passes × calls per pass | Kernel rows |
| --- | ---: | --- | ---: | ---: | ---: |
| S0 (one node) | 8 | 4 / 2 / 8 | 10 | 1 × 100 | 100 |
| S1 | 32 | 8 / 4 / 32 | 50 | 3 × 500 | 500 |
| S2 | 16 | 8 / 2 / 16 | 46 | 3 × 460 | 460 |

S0 is a one-node diagnostic. Each device DP group is `[k,k+4]`; the isolated rail uses `[0,4]`. At TP8 the normal DP calls use eight rails, with ranks `[k,k+8,k+16,k+24]` for S1 and `[k,k+8]` for S2. Host synchronization uses rail zero and is excluded from device totals. In idle scenarios, a lane can contribute dummy or graph-padded tokens without producing logits. The larger grids include graph decode, uneven and uniform eager prefill, idle lanes and isolated rails. The 64/65 and 8192/8193 token pairs probe backend boundaries: confirm the actual backend from kernel evidence before assigning a cost.

## Check native measurements

Keep the plan, measurements, kernel records, summary and forward totals together with the native dispatch probe and transport observations. Check the actual group ranks, tensor types and columns, useful and padded tokens, active rails and timing domain. The native router/expert probe checks an FP8 layer and a layer excluded from weight quantization: the expected gathered rows, including scales where applicable, are 4,288 and 8,256 bytes. Probe timing does not price the forward. A multi-node run also needs evidence of the selected data channel on each node; IB initialization or bootstrap sockets alone do not identify that channel.

For device timings the collector measures the CPU enqueue window and uses twice the maximum across participating ranks to budget the GPU sleep. A repeat counts as held when the CUDA begin event is still pending after all calls and the end event have been enqueued. Check for `queue_held_fraction=1` or a median shift below 1% when unheld repeats are excluded. Preserve failed cells and the original repeats. A held queue by itself does not guarantee low variance.

In the corrected H800 S0 measurement, all 90 device cells passed the held check, but the worst cell still had a 52.05% coefficient of variation. The first S1 and S2 measurements passed payload, group and native probe checks; 9 of 1,350 and 15 of 1,242 device cells, respectively, failed the strict queue check. These observations do not establish stable curves for a serving workload or qualify a different topology.

## Inspect a local copy of the results

Set `RUN` to a copied run directory containing the worker manifest and `collectives/` results. The [analyzer](../../tests/integration/step5_comm/analyze_result.py) and [candidate exporter](../../tests/integration/step5_comm/export_costs.py) accept compressed or plain measurement JSONL. Both commands operate on local files:

```bash
python tests/integration/step5_comm/analyze_result.py "$RUN" --output-dir "$RUN/analysis"
python tests/integration/step5_comm/export_costs.py "$RUN" --output-dir "$RUN/costs"
```

`observations.csv` retains the pass, call, token vectors, typed payloads, rails, backend and queue verdict. `curves.csv` groups matching contexts; the five TP all-reduce callsites share a payload and their multiplicities sum to 273 per forward. Repeating the measurement three times does not triple that multiplicity. The exporter uses milliseconds, and reports endpoint bytes: per-rank input for uniform all-reduce and all-gather, full input before sharding for reduce-scatter. These bytes do not measure wire traffic. A scalar byte count cannot represent uneven vectors, multiple concurrent rails or the host synchronization.

The default export retains variance and failed observations; it does not select rows for training. Use the [measured communication contract](../general/measured-communication.md) and the version's measured-data inventory to determine what Frontier can read.

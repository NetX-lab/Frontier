# Scheduling and expert parallelism

The global and cluster schedulers place requests. Replica schedulers form
batches, and replica stage schedulers request execution times. For a shared
MoE layer, [EP wave planning](utils/ep_wave.py) gathers the source batches,
materializes the routed work and computes when the next stage can run.

## Sharing predictions within one wave

[Lane batches](utils/batch_builders.py) represent each local expert with a
synthetic `Request(0.0, 0, num_tokens)`. Each row carries the expert's token
count and consumes a request ID, including when the count is zero, so later
IDs, `Batch` properties and trace references stay aligned while lazy
per-cluster lifecycle tables on `Request` remain unallocated until scheduled.

[Lane prediction](utils/expert_parallel.py) keeps a separate lane for every
participant, including lanes with zero routed tokens. Within the same ordinary
wave, lanes can share a prediction and its five validated durations when both
their ordered local expert counts and effective pre-routing token counts match.
For example, loads `(2, 1)` and `(1, 2)` have the same sum but different keys.
DP ranks that contribute different pre-routing widths also need separate keys.

Native routing supplies physical rows per lane and bypasses this reuse.
DeepSeek V4 has separate source-batch rules. No prediction from this lookup
survives into another wave.

The dispatch barrier adds the maximum pre-dispatch time to the maximum
dispatch time. The combine barrier does the same for routed compute and
combine. The last phase adds the maximum post-combine time. Different lanes
can determine each maximum. Keep workload logs and any requested lane timing
records in participant order even when a prediction is reused.

See the [stage reporting tests](../../tests/unit/test_stage_reporting_contract.py)
and the [paired timing guide](../../tests/performance/README.md).

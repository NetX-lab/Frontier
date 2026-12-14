# Stage and request metrics

[MetricsStore](metrics_store.py) records simulated request timings and stage
execution. In a full `frontier_stage_batch_ledger.jsonl` row, use
`request_ids`, `request_runtime_epochs` and `request_num_tokens` to compare
batch membership. Check cluster, replica, stage, start and end timestamps to
verify placement and order. The execution breakdown uses milliseconds.
Stage timestamps are in simulated seconds.

## Component accounting

[StageExecutionTime](../entities/stage_execution_time.py) keeps a finalized
record for each layer and a separate owner for once-per-stage work. Count
scheduling, pipeline communication and other stage-owned costs once. The
component sum must agree with the stage total. Diagnostic costs have their
own reconciliation against the diagnostic total.

A stage expanded from one numerical layer by `from_execution_time` has
distinct layer IDs with identical costs. The metrics store can build the
component map once in that case. It still adds the rounded values in layer
order and rounds the final sum. A stage assembled from individual layer
predictions can have different values even within one attention family.
Project those layers separately. DeepSeek V4 uses its own component ledger.

## Utilization and MFU

Each cluster role has an [MFU calculator](../utils/mfu_calculator.py).
It counts MLP parameters per device once when first needed. Every sample
uses the current batch's tokens and the requests' context lengths.

`PREFILL` and `MONOLITHIC` count both attention and MLP work.
`DECODE_ATTN` counts attention and `DECODE_FFN` counts MLP work.
The calculator divides this work by the stage duration and reports a
percentage of the device's FP16 peak. A zero-duration stage reports zero.

Use the [paired timing guide](../../tests/performance/README.md) to measure
host execution. Keep metrics enabled on both sides when evaluating the cost
of collecting and writing results.

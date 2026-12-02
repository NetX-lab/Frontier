# Measured NIXL read input

`--kv_cache_transfer_config_type measured` prices each PDD NIXL READ from a measured table. The table gives the time from the READ start to the destination's GPU-ready point, in milliseconds, for an exact prompt prefix and per-TP-rank payload. The attention family still sizes the transferred pages, and the analytical transfer stays the default.

`--measured_kv_cache_transfer_config_nixl_read_profile` names the table. The default is `./data/profiling/vllm/{VLLM_VERSION}/network/{NETWORK_DEVICE}/{MODEL}/nixl_read_cost.json`; the placeholders resolve from the PREFILL replica. The table loads on the first transfer, and a missing file stops the run. The measured transfer reads NIXL tables only, so its `kv_connector` must stay `nixl`.

## JSON contract

`frontier/kv_cache_transfer/nixl_read_cost.py` reads a document with two fields:

| Field | Required value |
| --- | --- |
| `schema` | `nixl_read_cost.v2` |
| `entries` | Nonempty list of measured entries below; no two entries may describe the same setup |

Each entry describes one measured setup:

| Field | Required value |
| --- | --- |
| `model_architecture_profile` | Existing model registry profile ID |
| `profile_identity` | Nonempty identity of the frozen supplied profile |
| `source_device`, `target_device` | Exact replica device labels |
| `source_topology`, `target_topology` | `attention_tp`, `attention_dp`, `moe_ep` and `pipeline_stages` of the PREFILL and DECODE replicas, each a positive integer |
| `duration_scope` | `read_to_gpu_ready` |
| `cache_capacity` | JSON serialization of the existing `AttentionKVCacheCapacity` dataclass, including components and groups |
| `measurements` | Nonempty list of unique prompt-length records below |

Each measurement contains `num_prefill_tokens`, `num_computed_tokens`, `transfer_bytes_per_rank`, and `time_ms`. The computed prefix must be nonempty, shorter than the prompt, and aligned to the declared cache block size. Payload bytes are a positive integer; duration is positive and finite. Multiple raw repetitions must be judged and aggregated by their producer before creating a unique cost record.

A run selects the entry whose architecture, devices, both topologies and full static cache layout equal its own, then the row whose prompt length equals the request's. The existing reservation-backed payload must match the recorded per-rank byte count before time is returned. An unknown setup or prompt length, an incomplete readiness scope, and missing input raise errors that list the covered entries or prompt lengths. No interpolation or bandwidth substitute is used.

## Ownership and evidence

`MeasuredKVCacheTransferPredictor` owns the table and answers the NIXL coverage and time queries of the transfer events. The transfer event and scheduler retain ownership of reservation, readiness, source release, tail recomputation and emitted-output counting. The PREFILL replica selects the measured prefix as its compute target only under this predictor.

Schema validity is a consumable-input contract, not native qualification. A profile identity string alone proves neither measurement quality nor provenance. Formal canonical comparison still requires the case-bound profile/native receipts described by the task and `tests/comparison/e2e_gate/client_metrics.md`. CPU contract fixtures must be identified as fixtures; they cannot be published as qualified H200 observations.

## Checked-in Step table

`data/profiling/vllm/step-5-preview/network/h200_dgx/stepfun-ai/Step-5-Preview/nixl_read_cost.json` is the default table of Step-5 H200 runs. It holds two entries, TP8 DP2 EP16 and TP8 DP4 EP32, converted from the two schema v1 documents of the Step D31 native workloads. `nixl_read_cost_provenance.json` beside it records each source document, its job and the deployment record that supplies both topologies.

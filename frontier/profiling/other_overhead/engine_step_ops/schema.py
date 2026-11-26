"""Step owners in the existing integer-layer replay record format.

The reserved layer -1 means the whole runner step; real layer IDs are >= 0.
Readers must test both fields, so malformed owners never disappear silently.
"""
from __future__ import annotations

STEP_LAYER_ID = -1
ZERO_SCOPE = "kv_cache_block_zero"
WRITE_SCOPE = "dsv4_block_table_write"
INPUT_SCOPE = "dsv4_input_preparation"
SAMPLING_SCOPE = "dsv4_sampling"
LOGITS_SCOPE = "dsv4_compute_logits"
STEP_SCOPES = (ZERO_SCOPE, WRITE_SCOPE, INPUT_SCOPE, SAMPLING_SCOPE, LOGITS_SCOPE)


KV_CACHE_BLOCKS_TABLE = "kv_cache_blocks_kernel_only.csv"
INPUT_PREPARATION_TABLE = "input_preparation_kernel_only.csv"
SAMPLING_TABLE = "sampling_kernel_only.csv"
PREPARATION_COLUMNS = (
    "phase", "graph_runtime_mode", "padded_rows", "dispatch_num_requests", "batch_size",
    "num_prefill_seqs", "num_decode_seqs", "total_tokens",
)
ACTIVITY_COLUMNS = ("kernel_count", "memcpy_count", "memset_count")
NEW_ROW_ENTRIES = "new_row_entries"
SAMPLING_COLUMNS = ("needs_logits_processing", "b")
LOGITS_PROCESSING_OFF, LOGITS_PROCESSING_ON = 0, 1


def is_step_scope(row):
    scope, layer = row.get("scope"), row.get("global_layer_id")
    if scope in STEP_SCOPES or layer == STEP_LAYER_ID:
        if scope not in STEP_SCOPES or layer != STEP_LAYER_ID:
            raise ValueError(f"Step scope requires owner ({STEP_LAYER_ID}, step scope), got {(layer, scope)!r}")
        return True
    return False


def attention_owned(row):
    return row.get("scope") is not None and not is_step_scope(row)

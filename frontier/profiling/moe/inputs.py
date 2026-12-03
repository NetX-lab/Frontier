"""Explicit source-local positions and physical gathered MoE profiling cells."""

import json
from pathlib import Path

from frontier.measurement_contracts.moe_routing import (
    SCHEMA_VERSION,
    MoERoutingProfileCell,
    MoERoutingProfileInput,
    MoESourceFrame,
    routing_profile_cell,
)


def source_frame_tensors(frame: MoESourceFrame, *, device):
    """Return (signed int64 positions, bool is_padding), once before native timing.

    Padding positions are inert storage, never logical position-zero requests.
    Both the profiler adapter and native dispatch probe consume this interface.
    """
    import torch
    if not isinstance(frame, MoESourceFrame):
        raise ValueError("source_frame_tensors requires a validated MoESourceFrame")
    positions = torch.zeros(frame.physical_rows, dtype=torch.int64, device=device)
    is_padding = torch.ones(frame.physical_rows, dtype=torch.bool, device=device)
    offset = 0
    for context, query in zip(frame.context_lens, frame.query_lens):
        positions[offset:offset + query] = torch.arange(context, context + query, dtype=torch.int64, device=device)
        is_padding[offset:offset + query] = False
        offset += query
    return positions, is_padding


def read_routing_profile_inputs(path):
    payload = json.loads(Path(path).read_text())
    if payload["schema_version"] != SCHEMA_VERSION or payload["routing_runtime_path"] != "position_cyclic":
        raise ValueError("routing input schema/policy mismatch")
    inputs = tuple(MoERoutingProfileInput(
        item["moe_input_id"], tuple(MoESourceFrame(**frame) for frame in item["source_frames"]),
        item["gathered_physical_rows"], item.get("moe_prediction_coverage"),
    ) for item in payload["inputs"])
    if not inputs or len({item.moe_input_id for item in inputs}) != len(inputs):
        raise ValueError("routing inputs must retain distinct census/forward identities")
    return inputs

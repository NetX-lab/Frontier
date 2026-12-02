"""Pure-CPU MoE routing source frames, cells, and rank-class columns."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from frontier.moe_gating_runtime import validate_moe_gating_runtime_context
from frontier.moe_load_imbalance import require_operator_curves
from frontier.moe_routing_policy import TokenInterval

SCHEMA_VERSION = "moe.position_cyclic.inputs.v1"

CLASS_COLUMNS = (
    "local_routed_rows",
    "local_experts_with_extra_row",
    "base_rows_per_expert",
)


@dataclass(frozen=True)
class MoESourceFrame:
    """Validated query/context intervals and physical width for one DP source lane."""

    source_lane_id: int
    query_lens: tuple[int, ...]
    context_lens: tuple[int, ...]
    physical_rows: int
    gating_runtime_context: str

    def __post_init__(self) -> None:
        if type(self.source_lane_id) is not int or self.source_lane_id < 0:
            raise ValueError("source_lane_id must be a non-negative int")
        queries, contexts = tuple(self.query_lens), tuple(self.context_lens)
        if len(queries) != len(contexts):
            raise ValueError("source query/context arrays must be aligned")
        for context, query in zip(contexts, queries):
            TokenInterval(context, query)
        if (
            type(self.physical_rows) is not int
            or self.physical_rows <= 0
            or sum(queries) > self.physical_rows
        ):
            raise ValueError("source physical_rows must be positive and contain all live queries")
        validate_moe_gating_runtime_context(self.gating_runtime_context)
        object.__setattr__(self, "query_lens", queries)
        object.__setattr__(self, "context_lens", contexts)

    @property
    def live_rows(self) -> int:
        """Return total non-padding token rows in this lane."""
        return sum(self.query_lens)


@dataclass(frozen=True)
class MoERoutingProfileInput:
    """Validated multi-lane DP wave input descriptor for position-cyclic MoE."""

    moe_input_id: str
    source_frames: tuple[MoESourceFrame, ...]
    gathered_physical_rows: int
    moe_prediction_coverage: str | None = None

    def __post_init__(self) -> None:
        if self.moe_prediction_coverage is not None:
            require_operator_curves(self.moe_prediction_coverage)
        if not isinstance(self.moe_input_id, str) or not self.moe_input_id.strip():
            raise ValueError("moe_input_id must retain a nonblank census/forward identity")
        frames = tuple(self.source_frames)
        if not frames or any(not isinstance(frame, MoESourceFrame) for frame in frames):
            raise ValueError("source_frames must contain explicit MoESourceFrame values")
        if tuple(frame.source_lane_id for frame in frames) != tuple(range(len(frames))):
            raise ValueError("source frames must be in contiguous DP order")
        if (
            type(self.gathered_physical_rows) is not int
            or self.gathered_physical_rows != sum(frame.physical_rows for frame in frames)
        ):
            raise ValueError("gathered_physical_rows must equal the supplied source widths")
        object.__setattr__(self, "source_frames", frames)

    def to_json(self) -> dict:
        """Serialize the routing input into a JSON-ready dictionary."""
        result = asdict(self)
        if self.moe_prediction_coverage is None:
            result.pop("moe_prediction_coverage")
        return result


@dataclass(frozen=True)
class MoERoutingProfileCell:
    """Validated source-local or DP-gathered MoE cell descriptor."""

    routing_input: MoERoutingProfileInput
    moe_frame_scope: str
    source_lane_id: int
    ep_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.routing_input, MoERoutingProfileInput):
            raise ValueError("cell requires an explicit routing input")
        if (
            type(self.source_lane_id) is not int
            or not 0 <= self.source_lane_id < len(self.routing_input.source_frames)
        ):
            raise ValueError("cell source lane is outside its input")
        if self.moe_frame_scope == "source_local":
            if self.ep_id is not None:
                raise ValueError("source_local cells cannot declare an EP owner")
        elif self.moe_frame_scope == "dp_gathered":
            if type(self.ep_id) is not int or self.ep_id < 0:
                raise ValueError("dp_gathered cells require an explicit EP owner")
        else:
            raise ValueError("cell scope must be source_local or dp_gathered")

    def to_json(self) -> dict:
        """Serialize the routing cell into a JSON-ready dictionary."""
        return {**asdict(self), "routing_input": self.routing_input.to_json()}


def routing_profile_cell(value) -> MoERoutingProfileCell:
    """Reconstruct the same immutable cell at executor serialization boundaries."""
    if isinstance(value, MoERoutingProfileCell):
        return value
    record = dict(value)
    source = dict(record.pop("routing_input"))
    source["source_frames"] = tuple(
        MoESourceFrame(**frame) for frame in source["source_frames"]
    )
    return MoERoutingProfileCell(MoERoutingProfileInput(**source), **record)


__all__ = [
    "CLASS_COLUMNS",
    "MoERoutingProfileCell",
    "MoERoutingProfileInput",
    "MoESourceFrame",
    "SCHEMA_VERSION",
    "routing_profile_cell",
]

"""Bind admitted DP lanes before their first predictor call; timing stays in events."""

from dataclasses import dataclass, replace

from frontier.attention.step5_inputs import MRv2DummyDescriptor
from frontier.config import global_vars
from frontier.config.graph_policy import GRAPH_MODE_ORDER, graph_policy
from frontier.config.vllm_versions import ModelRunner, STEP_V2
from frontier.entities.batch import DecodeCudaGraphMetadata, DummyForwardBatch


@dataclass(frozen=True)
class ForwardStartDescriptor:
    group_id: int
    graph_mode: str
    num_tokens: int
    num_reqs: int | None
    uniform_token_count: int | None
    max_query_len: int | None


@dataclass(frozen=True)
class ForwardDispatch:
    """One engine's graph manager. A scheduled batch retains its local decision across PP stages."""

    runner: ModelRunner
    mode: str
    capture_sizes: tuple
    request_capacity: int
    decode_width: int = 1
    measured_step: bool = False

    def dispatch(self, tokens, uniform, max_mode="FULL"):
        return graph_policy(self.mode).dispatch(
            tokens,
            self.capture_sizes,
            uniform,
            self.request_capacity,
            self.runner,
            max_mode=max_mode,
            decode_width=self.decode_width,
        )

    def snapshot(self, batch):
        if isinstance(batch, DummyForwardBatch):
            rows = [True]
        else:
            drafts = (
                batch.spec_decode_metadata.planned_draft_tokens_per_request
                if batch.spec_decode_metadata
                else [0] * batch.size
            )
            rows = []
            for req, context, tokens, draft in zip(
                batch.requests, batch.num_context_tokens, batch.num_tokens, drafts
            ):
                target = req.num_processed_tokens if req.is_recomputing else req.num_prefill_tokens
                rows.append(
                    self.runner.row_rule == "query_length"
                    or context >= target
                    or (
                        self.runner.row_rule == "allow_one_token_prompt_extension"
                        and context > 0
                        and tokens - draft == 1
                    )
                )
        uniform = (
            self.decode_width
            if all(rows) and all(q == self.decode_width for q in batch.num_tokens)
            else None
        )
        mode, width = self.dispatch(batch.total_num_tokens, uniform)
        decode_rows = (
            sum(batch.request_is_decoding)
            if self.runner.name == "V1" and not isinstance(batch, DummyForwardBatch)
            else sum(rows)
        )
        metadata = DecodeCudaGraphMetadata(
            self.mode,
            mode,
            uniform is None,
            batch.total_num_tokens,
            width,
            decode_rows,
            decode_rows + (width // self.decode_width - batch.size if mode == "FULL" else 0),
        )
        batch.forward_dispatch = self
        batch.local_forward_metadata = metadata
        return metadata


def _resolve_vllm_version_label(*, vllm_version: str | None = None, vllm_spec=None) -> str | None:
    if vllm_version is not None and vllm_spec is not None and str(vllm_version) != vllm_spec.label:
        raise ValueError(
            f"Conflicting vLLM version arguments: vllm_version={vllm_version!r} vs vllm_spec={vllm_spec.label!r}"
        )
    if vllm_version is not None:
        return str(vllm_version)
    if vllm_spec is not None:
        return vllm_spec.label
    return None


def validate_forward_dispatch(
    dispatch: ForwardDispatch,
    *,
    vllm_version: str | None = None,
    vllm_spec=None,
) -> ForwardDispatch:
    """Reject measured-Step graph modes whose engine built no capture sizes."""
    if dispatch.measured_step and dispatch.mode != "none" and not dispatch.capture_sizes:
        version_label = _resolve_vllm_version_label(
            vllm_version=vllm_version, vllm_spec=vllm_spec
        )
        resolved_version = (
            version_label
            if version_label is not None
            else global_vars.get_vllm_version()
        )
        raise ValueError(
            "The DP forward-start agreement needs CUDA graph capture sizes, and vLLM "
            f"{resolved_version} builds none for this engine; set "
            "cudagraph_capture_sizes with at least one size within max_tokens_in_batch"
        )
    return dispatch


def bind_forward_start(
    batches,
    *,
    group_id,
    request_capacity=None,
    capture_sizes=None,
    vllm_version: str | None = None,
    vllm_spec=None,
):
    """Bind the lowest mode. V2 exchanges raw counts; modern V1 exchanges padded counts."""
    version_label = _resolve_vllm_version_label(
        vllm_version=vllm_version, vllm_spec=vllm_spec
    )
    local = []
    for batch in batches:
        if request_capacity is not None:
            # Standalone measured-Step pricing has no engine to take the snapshot.
            dispatch = validate_forward_dispatch(
                ForwardDispatch(
                    STEP_V2,
                    global_vars.get_decode_cuda_graph_mode(),
                    tuple(capture_sizes or ()),
                    request_capacity,
                    measured_step=True,
                ),
                vllm_version=version_label,
            )
            metadata = dispatch.snapshot(batch)
        else:
            dispatch = batch.forward_dispatch
            metadata = batch.local_forward_metadata
        local.append((batch, dispatch, metadata))
    lowest = min((m.runtime_mode for _, _, m in local), key=GRAPH_MODE_ORDER.__getitem__)
    widest = max(
        m.original_total_tokens if d.runner.name == "V2" else m.padded_total_tokens
        for _, d, m in local
    )
    uniforms = {None if m.is_mixed_batch else d.decode_width for _, d, m in local}
    uniform = uniforms.pop() if len(uniforms) == 1 else None
    bindings = []
    for batch, dispatch, metadata in local:
        mode = lowest
        if mode == "NONE":
            width = (
                metadata.original_total_tokens
                if dispatch.runner.name == "V2"
                else metadata.padded_total_tokens
            )
        else:
            # V1 redispatches within the voted mode. V2 only vetoes capture
            # on NONE, then queries its graph manager again at the shared width
            # (v1/worker/gpu/dp_utils.py:80-90 upstream, 181-195 on Step).
            ceiling = lowest if dispatch.runner.name == "V1" else "FULL"
            mode, width = dispatch.dispatch(widest, uniform, ceiling)
        requests = width // dispatch.decode_width if mode == "FULL" else batch.size
        descriptor = ForwardStartDescriptor(
            group_id,
            mode,
            width,
            None if mode == "PIECEWISE" else requests,
            uniform if mode == "FULL" else None,
            None,
        )
        dummy = None
        if dispatch.measured_step and isinstance(batch, DummyForwardBatch):
            dummy = MRv2DummyDescriptor(
                width,
                descriptor.num_reqs,
                mode.lower(),
                None,
                "MRv2 gpu/dp_utils.py:155-210; gpu/model_runner.py execute_dummy_batch InputBatch",
                descriptor.uniform_token_count,
            )
        bindings.append(
            (
                batch,
                descriptor,
                dummy,
                replace(
                    metadata,
                    runtime_mode=mode,
                    padded_total_tokens=width,
                    padded_decode_batch_size=(
                        metadata.original_decode_batch_size + requests - batch.size
                    ),
                ),
            )
        )
    for batch, descriptor, dummy, metadata in bindings:
        batch.forward_start_descriptor = descriptor
        batch.mrv2_dummy_descriptor = dummy
        batch.decode_cuda_graph_metadata = metadata

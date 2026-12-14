"""CUDA graph families, the capture sizes of each vLLM version and the token capture resolver."""

from dataclasses import dataclass

from frontier.config import global_vars
from frontier.config.vllm_versions import registered_variant


@dataclass(frozen=True)
class GraphPolicy:
    uniform_decode: str
    other: str

    def resolve_capture(self, total_tokens, capture_sizes, *, uniform_decode, request_capacity):
        """Select a no-MTP graph whose token and request dimensions were captured."""
        candidates = (self.uniform_decode, self.other) if uniform_decode else (self.other,)
        for mode in candidates:
            if mode == "NONE":
                continue
            sizes = (size for size in capture_sizes if mode != "FULL" or size <= request_capacity)
            hit, width = resolve_capture_size(total_tokens, sizes)
            if hit:
                return mode, width
        return "NONE", int(total_tokens)


GRAPH_POLICIES = {
    "none": GraphPolicy("NONE", "NONE"),
    "full_decode_only": GraphPolicy("FULL", "NONE"),
    "piecewise": GraphPolicy("PIECEWISE", "PIECEWISE"),
    "full_and_piecewise": GraphPolicy("FULL", "PIECEWISE"),
}
GRAPH_MODE_ORDER = {"NONE": 0, "PIECEWISE": 1, "FULL": 2}


def graph_policy(mode):
    try:
        return GRAPH_POLICIES[mode]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unsupported CUDA graph policy: {mode!r}") from exc


def resolve_capture_size(total_tokens, capture_sizes):
    for size in sorted(capture_sizes):
        if total_tokens <= size:
            return True, int(size)
    return False, int(total_tokens)


def _token_grid(ceiling):
    """vLLM's default capture grid: 1, 2, 4, then steps of 8 below 256 and 16 from 256."""
    return (
        [size for size in (1, 2, 4) if size <= ceiling]
        + list(range(8, min(ceiling + 1, 256), 8))
        + list(range(256, ceiling + 1, 16))
    )


def _explicit_only_capture_sizes(explicit, **_engine):
    """Keep an explicit list as given and build no list without one (vLLM v0.10.2).

    Without one the scheduler derives the sizes for each batch from its
    running-request cap, so there is no list to build here.
    """
    return None if explicit is None else list(explicit)


def _token_grid_capture_sizes(
    explicit, *, max_num_seqs, max_num_batched_tokens, num_speculative_tokens,
    default_max_graph_size,
):
    """VllmConfig._set_cudagraph_sizes of vLLM v0.28.0 (vllm/config/vllm.py).

    Inputs Frontier has no field for keep their vLLM defaults: no
    max_cudagraph_capture_size, no interactivity performance mode and no
    compilation sequence parallelism. The V1 model runner's later rounding to
    multiples of the decode query length under speculative decoding with FULL
    decode graphs is left out: Frontier prices decode graphs with speculative
    decoding only under the diagnostic opt-in.
    """
    if explicit is not None:
        return sorted({size for size in explicit if size <= max_num_batched_tokens})
    ceiling = min(
        max_num_seqs * (1 + num_speculative_tokens) * 2,
        default_max_graph_size,
        max_num_batched_tokens,
    )
    sizes = _token_grid(ceiling)
    if max_num_batched_tokens <= ceiling:
        sizes.append(max_num_batched_tokens)
    return sorted(set(sizes))


def _token_grid_and_decode_widths_capture_sizes(
    explicit, *, max_num_seqs, max_num_batched_tokens, num_speculative_tokens,
    default_max_graph_size,
):
    """VllmConfig._set_cudagraph_sizes of the Step-5 preview image.

    The token-grid sizes plus the widths of uniform decode batches: the request
    grid scaled by the decode query length, or max_num_seqs itself without
    speculative tokens, within the ceiling before the token budget clamps it.
    Dynamic speculative decoding tiers are out of scope: Frontier has no field
    for them, so the single tier is the image's default.
    """
    sizes = _token_grid_capture_sizes(
        explicit, max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_speculative_tokens=num_speculative_tokens,
        default_max_graph_size=default_max_graph_size,
    )
    if explicit is not None:
        return sizes
    decode_query_len = 1 + num_speculative_tokens
    ceiling = min(max_num_seqs * decode_query_len * 2, default_max_graph_size)
    if decode_query_len > 1:
        max_reqs = min(max_num_seqs, default_max_graph_size)
        decode_sizes = {
            count * decode_query_len
            for count in set(_token_grid(max_reqs)) | {max_reqs}
            if count * decode_query_len <= ceiling
        }
    else:
        decode_sizes = {max_num_seqs} if max_num_seqs <= ceiling else set()
    return sorted(
        set(sizes) | {size for size in decode_sizes if size <= max_num_batched_tokens}
    )


#: Capture-size rule of each ``cudagraph_capture_sizes`` variant.
CAPTURE_SIZE_RULES = {
    "explicit_only": _explicit_only_capture_sizes,
    "token_grid": _token_grid_capture_sizes,
    "token_grid_and_decode_widths": _token_grid_and_decode_widths_capture_sizes,
}


def engine_capture_sizes(replica_config, scheduler_config, num_speculative_tokens, vllm_spec=None):
    """Return the capture sizes the simulated vLLM version builds for one engine.

    vLLM builds them once at engine start from the engine's scheduler limits.
    None means the ``explicit_only`` rule without an explicit list.
    """
    spec = (
        vllm_spec
        if vllm_spec is not None
        else getattr(scheduler_config, "_vllm_spec", None)
        or getattr(replica_config, "_vllm_spec", None)
    )
    variant = (
        spec.variant("cudagraph_capture_sizes")
        if spec is not None
        else global_vars.get_vllm_variant("cudagraph_capture_sizes")
    )
    rule = registered_variant(
        "cudagraph_capture_sizes",
        variant,
        CAPTURE_SIZE_RULES,
    )
    return rule(
        global_vars.get_cudagraph_capture_sizes(),
        max_num_seqs=scheduler_config.batch_size_cap,
        max_num_batched_tokens=scheduler_config.max_tokens_in_batch,
        num_speculative_tokens=num_speculative_tokens,
        default_max_graph_size=(
            replica_config.device_config.default_max_cudagraph_capture_size
        ),
    )

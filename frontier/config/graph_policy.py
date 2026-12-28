"""CUDA graph families, the capture sizes of each vLLM version and the token capture resolver."""

from dataclasses import dataclass

from frontier.config import global_vars
from frontier.config.vllm_versions import (
    VllmSimulatorSpec,
    get_vllm_simulator_spec,
    registered_variant,
)


@dataclass(frozen=True)
class GraphPolicy:
    uniform_decode: str
    other: str

    def dispatch(self, tokens, sizes, query_len, request_capacity, runner, *, max_mode="FULL", decode_width=1):
        """Return physical mode and token width; only FULL pads request rows."""
        if runner.name == "V2" and not runner.mode_first:
            return self._dispatch_upstream_v2(tokens, sizes, query_len, request_capacity, max_mode, decode_width)

        choices = []
        if runner.name == "V1" and runner.row_rule != "request_phase" and self.uniform_decode == "FULL" and decode_width > 1:
            sizes = rounded_full_sizes(sizes, decode_width, v1=True)
        for mode in ((self.uniform_decode, self.other) if query_len else (self.other,)):
            if mode == "NONE" or GRAPH_MODE_ORDER[mode] > GRAPH_MODE_ORDER[max_mode]:
                continue
            candidates = sizes
            if mode == "FULL":
                candidates = [s for s in rounded_full_sizes(sizes, query_len) if s <= request_capacity * query_len]
            hit, width = resolve_capture_size(tokens, candidates)
            if hit:
                choices.append((width, -GRAPH_MODE_ORDER[mode], mode))
                if runner.mode_first:
                    break
        if choices:
            width, _, mode = min(choices)
            return mode, width
        return "NONE", tokens

    def _dispatch_upstream_v2(self, tokens, sizes, query_len, request_capacity, max_mode, decode_width):
        # v0.28.0 CudaGraphManager indexes tokens by the nearest captured
        # bucket. An incompatible descriptor cannot fall through to a later bucket.
        uniform_sizes = set()
        if self.uniform_decode == "FULL":
            uniform_sizes = {
                s for s in rounded_full_sizes(sizes, decode_width)
                if s <= request_capacity * decode_width
            }
        elif self.uniform_decode != "NONE":
            uniform_sizes = set(sizes)
        other_sizes = set()
        if self.other != "NONE":
            other_sizes = {s for s in sizes if self.other != "FULL" or s <= request_capacity}

        bucket = min((s for s in uniform_sizes | other_sizes if s >= tokens), default=None)
        if bucket is None:
            return "NONE", int(tokens)

        ceiling = GRAPH_MODE_ORDER[max_mode]
        if query_len and bucket in uniform_sizes and GRAPH_MODE_ORDER[self.uniform_decode] <= ceiling:
            if self.uniform_decode != "FULL" or (bucket % query_len == 0 and bucket <= request_capacity * query_len):
                return self.uniform_decode, bucket
        if bucket in other_sizes and GRAPH_MODE_ORDER[self.other] <= ceiling:
            return self.other, bucket
        return "NONE", int(tokens)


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
    compilation sequence parallelism. GraphPolicy applies runner-specific
    rounding to these buckets at the configured speculative decode width.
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


# Target attention only, with default compilation/splitting and breakable
# capture off. v0.28.0 attention/backends/{flashinfer.py:979,flash_attn.py:364}.
_MULTI_TOKEN_FULL = {
    ("upstream_cuda_backends", backend, device): supported
    for backend, supported in (("FLASHINFER", False), ("FLASH_ATTN", True))
    for device in ("h200", "h800")
}
# v0.28.0 model_executor/models/llama.py: LlamaAttention, plain full attention.
_PLAIN_ATTENTION_MODELS = {"meta-llama/Llama-2-7b-hf"}


def resolve_replica_graph_mode(version_or_spec, replica, block_size, requested):
    """Resolve target attention capability before either loader or scheduler runs."""
    spec_cfg = replica.speculative_decoding_config
    if not spec_cfg.enabled or requested == "none":
        return requested
    if replica.device_config.gpu_platform != "cuda":
        raise ValueError(f"Speculative graph diagnostics require CUDA_EVENT; device={replica.device}")
    if not spec_cfg.num_speculative_tokens or graph_policy(requested).uniform_decode != "FULL":
        return requested
    vllm_spec = (
        version_or_spec
        if isinstance(version_or_spec, VllmSimulatorSpec)
        else get_vllm_simulator_spec(version_or_spec)
    )
    backend, device = replica.attention_backend, replica.device.lower()
    behavior = vllm_spec.variants.get("multi_token_full_attention")
    key = (behavior, backend, device)
    if behavior is None or key not in _MULTI_TOKEN_FULL:
        raise ValueError(
            f"Missing multi-token FULL target attention entry: {(vllm_spec.label, backend, device)!r}"
        )
    model = replica.model_config
    head = model.get_head_dim()
    checks = {
        "model": (replica.model_name, replica.model_name in _PLAIN_ATTENTION_MODELS),
        "torch_dtype": (model.torch_dtype, model.torch_dtype in ("float16", "bfloat16")),
        "kv_cache_dtype": (replica.kv_cache_dtype, replica.kv_cache_dtype in (None, "auto", model.torch_dtype)),
        "block_size": (block_size, block_size > 0 and block_size % 16 == 0),
        "head_dim": (head, head in (64, 128, 256, 512) if backend == "FLASHINFER"
                     else 0 < head <= 256 and head % 8 == 0),
    }
    failures = [f"{name}={value!r}" for name, (value, ok) in checks.items() if not ok]
    if failures:
        raise ValueError(f"Unsupported {backend} target attention: " + ", ".join(failures))
    return requested if _MULTI_TOKEN_FULL[key] else "piecewise"


def replica_graph_mode(replica):
    mode = getattr(replica, "resolved_decode_cuda_graph_mode", None)
    if mode is not None:
        return mode
    return global_vars.get_decode_cuda_graph_mode()


def rounded_full_sizes(sizes, query_len, *, v1=False):
    ceiling = max(sizes, default=0)
    rounded = sorted({((size + query_len - 1) // query_len) * query_len for size in sizes})
    result = [size for size in rounded if size <= ceiling]
    if v1 and not result:
        if query_len > ceiling:
            raise ValueError(f"uniform query length {query_len} exceeds maximum capture size {ceiling}")
        return [query_len]
    return result

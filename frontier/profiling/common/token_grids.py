"""Token-count grids and position indices of profiling workloads."""

from typing import List


def get_num_tokens_to_profile(
    max_num_tokens: int,
    extra_num_tokens: List[int] = None,
    num_tokens_list: List[int] = None,
):
    if num_tokens_list is not None:
        if extra_num_tokens:
            raise ValueError(
                "num_tokens_list cannot be combined with extra_num_tokens; "
                "provide one exact token set."
            )
        if not num_tokens_list:
            raise ValueError("num_tokens_list must be non-empty.")

        exact_num_tokens = set()
        for num_tokens in num_tokens_list:
            token_value = int(num_tokens)
            if token_value <= 0:
                raise ValueError(
                    f"num_tokens_list must contain positive integers, got {token_value}"
                )
            if token_value > max_num_tokens:
                raise ValueError(
                    "num_tokens_list values must be <= max_num_tokens, "
                    f"got {token_value} > {max_num_tokens}"
                )
            exact_num_tokens.add(token_value)

        return sorted(exact_num_tokens, reverse=True)

    NUM_TOKENS_SPACE = (
        list([1, 2, 4])
        + list(range(8, 1024, 8))
        + list(range(1024, 2 * 1024 + 1, 16))
        + list(range(2 * 1024, 4 * 1024 + 1, 32))
        + list(range(4 * 1024, 8 * 1024 + 1, 64))
        + list(range(8 * 1024, 16 * 1024 + 1, 128))
        + list(range(16 * 1024, 32 * 1024 + 1, 256))
        + list(range(32 * 1024, 64 * 1024 + 1, 512))
        + list(range(64 * 1024, 128 * 1024 + 1, 1024))
    )
    num_tokens_to_profile = []
    for num_tokens in NUM_TOKENS_SPACE:
        if num_tokens <= max_num_tokens:
            num_tokens_to_profile.append(num_tokens)
        else:
            break
    if max_num_tokens > 0:
        num_tokens_to_profile.append(max_num_tokens)

    if extra_num_tokens:
        for num_tokens in extra_num_tokens:
            token_value = int(num_tokens)
            if token_value <= 0:
                raise ValueError(
                    f"extra_num_tokens must be positive integers, got {token_value}"
                )
            # Explicit extensions belong to the requested profiling domain.
            # The profiler owns the physical-capacity check for each workload.
            num_tokens_to_profile.append(token_value)

    # Deduplicate while preserving deterministic sort order.
    num_tokens_to_profile = sorted(set(num_tokens_to_profile), reverse=True)

    return num_tokens_to_profile


def build_profile_position_indices(
    num_tokens: int,
    max_position_embeddings: int,
) -> List[int]:
    """Build legal RoPE positions for flattened profiling workloads.

    Linear-op profiling treats ``num_tokens`` as a flattened prefill workload,
    which can exceed a model's context length. The position tensor is only used
    to exercise position-dependent kernels such as RoPE; wrapping it keeps every
    index inside the model's precomputed cache without changing the profiled
    token count or operator shapes.
    """
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    if max_position_embeddings <= 0:
        raise ValueError(
            "max_position_embeddings must be positive, "
            f"got {max_position_embeddings}"
        )
    return [index % max_position_embeddings for index in range(num_tokens)]

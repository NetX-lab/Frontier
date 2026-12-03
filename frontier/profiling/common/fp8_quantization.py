"""Checkpoint-driven vLLM quantization resolution, with worker-only imports."""

from types import SimpleNamespace


def checkpoint_hf_config(model_config):
    """Expose the checkpoint fields read by vLLM, without a model-name switch."""

    checkpoint = model_config.to_dict()["quantization_config"]
    if checkpoint is not None:
        checkpoint = dict(checkpoint)
        checkpoint["fmt"] = model_config.quantization_config.fmt
        if checkpoint.get("weight_block_size") is not None:
            checkpoint["weight_block_size"] = list(checkpoint["weight_block_size"])
    hf_config = SimpleNamespace(
        model_type=model_config.model_type,
        expert_dtype=model_config.expert_dtype,
        quantization_config=checkpoint,
    )
    return SimpleNamespace(dtype=model_config.dtype, hf_config=hf_config,
                           hf_text_config=hf_config)


def resolve_checkpoint_quantization(hf_config, *, vllm_version=None):
    """Resolve checkpoint quantization via the active/selected vLLM adapter."""
    from frontier.profiling.vllm_adapters import get_active_vllm_op_adapter

    return get_active_vllm_op_adapter(vllm_version).resolve_checkpoint_quantization(
        hf_config
    )

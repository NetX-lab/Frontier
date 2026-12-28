"""vLLM sequence-parallel collective geometry and source-owned timing."""

# The frontier.config package imports the operator families, which import this
# module while they initialize, so functions import frontier.config names when
# they run.


SP_TP_OPERATORS = (
    "sp_moe_attention_reduce_scatter",
    "sp_moe_layer_input_allgather",
    "sp_moe_final_allgather",
)
EMBEDDING_LOGITS_OPERATORS = ("embedding_allreduce", "logits_allgather")


def moe_dispatch(model, replica):
    return model.get_model_architecture_profile().moe_dispatch(
        replica.attn_tensor_parallel_size, replica.attn_dp,
        replica.num_pipeline_stages, replica.moe_expert_parallel_size,
        replica.moe_all2all_backend,
    )


def uses_sequence_parallel_moe(model, replica):
    from frontier.model_architectures import MoEDispatch

    return moe_dispatch(model, replica) is MoEDispatch.SEQUENCE_PARALLEL


def source_tp_operator_names(model, replica, layer_id):
    """Select source-owned calls, including the dense-to-MoE boundary."""
    if replica.attn_tensor_parallel_size <= 1:
        return ()
    names = []
    if uses_sequence_parallel_moe(model, replica) and model.is_moe_layer(layer_id):
        if layer_id > 0 and model.is_moe_layer(layer_id - 1):
            names.append("sp_moe_layer_input_allgather")
        names.append("sp_moe_attention_reduce_scatter")
        if layer_id == model.num_layers - 1:
            names.append("sp_moe_final_allgather")
    return tuple(names)


def tp_workload(name, model, tp, tokens, logits_rows=None):
    """Largest rank input; activations stay BF16 even with FP8 weights."""
    from frontier.config.parallel_semantics import sequence_parallel_moe_token_widths
    from frontier.config.precision_type import PrecisionType

    hidden = model.embedding_dim
    bf16_bytes = int(PrecisionType.BF16.bytes_per_element)
    rows = sequence_parallel_moe_token_widths([tokens], tp).local_tokens[0]
    if name == "sp_moe_attention_reduce_scatter":
        shape, collective = [tp * rows, hidden], "reduce_scatter"
    elif name == "sp_moe_layer_input_allgather":
        shape, collective = [rows, hidden], "all_gather"
    elif name == "sp_moe_final_allgather":
        # deepseek_v2.py:1498-1501 concatenates hidden and residual before gather.
        shape, collective = [rows, 2 * hidden], "all_gather"
    elif name == "dsv4_sp_attention_allgather":
        shape, collective = [rows, hidden], "sp_all_gather"
    elif name == "dsv4_sp_attention_reduce_scatter":
        shape, collective = [tokens, hidden], "sp_reduce_scatter"
    elif name == "dsv4_sp_final_mhc_allgather":
        shape, collective = [rows, model.hc_mult * hidden], "sp_all_gather"
    elif name in ("embedding_allreduce", "dsv4_embedding_allreduce"):
        shape, collective = [tokens, hidden], "all_reduce"
    elif name in ("logits_allgather", "dsv4_logits_gather"):
        if model.vocab_size % tp:
            raise ValueError("Logits all-gather requires vocabulary divisible by attention TP")
        if logits_rows is None:
            raise ValueError("Logits all-gather requires selected_logits_rows")
        shape, collective = [logits_rows, model.vocab_size // tp], "all_gather"
    else:
        raise ValueError(f"Unknown source collective {name!r}")
    size = shape[0] * shape[1] * bf16_bytes
    return {
        "collective": collective, "tensor_shape": {"input": shape},
        "tensor_dtype": {"input": "BF16"}, "data_size_bytes": size,
        "base_size_bytes": size, "dtype": "BF16", "dtype_bytes": bf16_bytes,
        "byte_scope": "largest_rank_input",
    }


def tp_payload(name, ctx):
    return tp_workload(
        name, ctx.model_config, ctx.replica_config.attn_tensor_parallel_size,
        ctx.batch.get_effective_total_tokens_rounded(ctx.cluster_type),
        # gpu_model_runner.py:2304 selects one row per scheduled request,
        # including partial prefill; dummy forwards contain no requests.
        logits_rows=len(ctx.batch.requests),
    )["data_size_bytes"]


def source_tp_operator_times(predictor, batch, model, replica, role, layer_id):
    """Price the same physical source calls in live and structural PD execution."""
    from frontier.config import get_quantization_manager
    from frontier.operators.families import get_comm_operator
    from frontier.operators.spec import CommPayloadContext

    profile = predictor._get_cluster_model_architecture_profile(role)
    if not profile.replicate_shared_expert_in_sequence_parallel:
        return {}
    names = source_tp_operator_names(model, replica, layer_id)
    if predictor._enable_dummy_mode:
        return {name: predictor._dummy_execution_time for name in names
                if name != "logits_allgather" or batch.requests}
    ctx = CommPayloadContext(batch, model, replica, role, get_quantization_manager())
    return {name: predictor._predict_comm_operator_with_context(get_comm_operator(name), ctx)
            for name in names}


def ep_widths(ctx):
    widths = ctx.sp_token_widths
    if widths is None:
        widths = ctx.batch.moe_sequence_parallel_token_widths
    if widths is None:
        raise ValueError("SP EP collective requires source DP-lane token widths")
    return widths


_EP_DISPATCH = ("expert_parallel_alltoall_dispatch", "dsv4_ep_dispatch_allgather")


def _dispatch_tensor_bytes(model, topk, rows, ids_dtype):
    """Per-rank hidden states, top-k weights and top-k IDs in vLLM issue order."""
    import numpy as np
    from frontier.config.precision_type import PrecisionType

    return (rows * model.embedding_dim * int(PrecisionType.BF16.bytes_per_element),
            rows * topk * int(PrecisionType.FP32.bytes_per_element),
            rows * topk * np.dtype(ids_dtype).itemsize)


def supports_ranked_collectives(backend):
    from frontier.cc_backend.base_cc_backend import BaseCCBackend

    return isinstance(backend, BaseCCBackend) and callable(getattr(type(backend), "predict_ranked_collective", None))


def rank_tensor_bytes(rows, tensor_row_bytes, tp=1):
    """Expand each DP lane's row count into physical rank order (DP outer, TP inner)."""
    lanes = (tuple(n * width for width in tensor_row_bytes) for n in rows)
    return tuple(entry for entry in lanes for _ in range(tp))


def ep_rank_tensor_bytes(operator, alias, ctx, cuda_graph):
    from frontier.config.precision_type import PrecisionType

    if operator.sp_rows_builder is None or alias not in ("allgather", "reduce_scatter"):
        return None
    rows = operator.sp_rows_builder(ctx)
    if rows is None or (not cuda_graph and min(rows) == max(rows) > 0):
        return None
    model = ctx.model_config
    if alias == "reduce_scatter":
        widths = (model.embedding_dim * int(PrecisionType.BF16.bytes_per_element),)
    else:
        widths = _dispatch_tensor_bytes(model, ctx.replica_config.router_topk, 1,
                                        model.get_model_architecture_profile().require_gathered_topk_ids_dtype())
    return rank_tensor_bytes(rows, widths, ctx.replica_config.attn_tensor_parallel_size)


def ep_dispatch_group_bytes(name, collective_alias, ctx):
    if name not in _EP_DISPATCH or collective_alias != "allgather":
        return None
    rows = ep_widths(ctx).local_tokens
    if rows[0] <= 0 or min(rows) != max(rows):
        return None
    model = ctx.model_config
    return _dispatch_tensor_bytes(model, ctx.replica_config.router_topk, rows[0],
                                  model.get_model_architecture_profile().require_gathered_topk_ids_dtype())


def ep_workload(name, model, topk, widths):
    from frontier.config.precision_type import PrecisionType

    bf16_bytes = int(PrecisionType.BF16.bytes_per_element)
    if name in _EP_DISPATCH:
        ids_dtype = model.get_model_architecture_profile().require_gathered_topk_ids_dtype()
        rows = max(widths.local_tokens)
        shapes = {"hidden": [rows, model.embedding_dim],
                  "topk_weights": [rows, topk], "topk_ids": [rows, topk]}
        dtypes = {"hidden": "BF16", "topk_weights": "FP32", "topk_ids": ids_dtype.upper()}
        size = sum(_dispatch_tensor_bytes(model, topk, rows, ids_dtype))
        collective = "all_gatherv"
    elif name in ("expert_parallel_alltoall_combine", "dsv4_ep_output_reduce_scatter"):
        shapes = {"hidden": [widths.gathered_tokens, model.embedding_dim]}
        dtypes = {"hidden": "BF16"}
        size = widths.gathered_tokens * model.embedding_dim * bf16_bytes
        collective = "reduce_scatterv"
    else:
        raise ValueError(f"Unknown EP phase {name!r}")
    return {
        "collective": collective, "tensor_shape": shapes, "tensor_dtype": dtypes,
        "data_size_bytes": size, "base_size_bytes": size,
        "dtype": "BF16", "dtype_bytes": bf16_bytes,
        "byte_scope": "largest_rank_input", "source_sp_rows": widths.local_tokens,
    }


def ep_sp_rows(ctx):
    """Supply ordered rows for SP EP specs; ordinary all-to-all has none."""
    if uses_sequence_parallel_moe(ctx.model_config, ctx.replica_config):
        return ep_widths(ctx).local_tokens
    return None


def measured_collective_time(operator, ctx, backend, size, cuda_graph=None):
    """Price a communication spec through its implementation when a measured table prices its group."""
    num_devices, comm_domain = operator.num_devices(ctx), operator.resolve_comm_domain(ctx)
    measured = None if backend is None else backend.measured_backend_for(comm_domain, num_devices)
    if measured is None:
        return None
    rows = operator.sp_rows_builder(ctx) if operator.sp_rows_builder is not None else None
    return measured.predict_operator_collective(
        operator.resolve_collective_alias(ctx), operator.collective_implementation,
        size, num_devices, comm_domain, rows, cuda_graph=cuda_graph,
    )

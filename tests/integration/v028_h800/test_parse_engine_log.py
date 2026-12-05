#!/usr/bin/env python3
"""Small CPU-only synthetic log check for the vLLM 0.28 selection parser."""

from parse_engine_log import parse_engine_log


SYNTHETIC_LOG = """\
(EngineCore pid=41) Initializing a V1 LLM engine (v0.28.0) with config: model='synthetic', compilation_config=CompilationConfig(level=3, mode=<CompilationMode.VLLM_COMPILE: 1>, cudagraph_mode=<CUDAGraphMode.FULL_AND_PIECEWISE: 2>, cudagraph_capture_sizes=[1, 2, 4]), kv_cache_config=KVCacheConfig(block_size=16, num_blocks=123), scheduler_config=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=8192, enable_chunked_prefill=True, async_scheduling=True)
(Worker pid=41) Using FLASH_ATTN attention backend.
(Worker pid=41) GPU KV cache size: 1968 tokens
(Worker pid=41) Maximum concurrency for 8192 tokens per request: 0.24x
(Worker pid=41) Using Triton MoE kernel
(Worker pid=41) vocab_size=128256
(Worker pid=41) Padded LM-head size: 128512
"""


def main() -> None:
    parsed = parse_engine_log(SYNTHETIC_LOG)
    values = parsed["values"]
    expected = {
        "attention_backend": "FLASH_ATTN",
        "compilation_mode": "VLLM_COMPILE",
        "compilation_level": 3,
        "cuda_graph_mode": "FULL_AND_PIECEWISE",
        "cuda_graph_capture_sizes": [1, 2, 4],
        "async_scheduling": True,
        "kv_cache_block_size": 16,
        "kv_cache_block_count": 123,
        "kv_cache_tokens": 1968,
        "max_concurrency": 0.24,
        "max_num_seqs": 64,
        "max_num_batched_tokens": 8192,
        "chunked_prefill": True,
        "moe_kernel_or_backend": "Triton",
        "vocab_size": 128256,
        "padded_lm_head_size": 128512,
    }
    for field, value in expected.items():
        assert values[field] == value, (field, values[field], value)
    assert values["engine_config_line"].startswith("(EngineCore pid=41) Initializing a V1 LLM engine")
    assert values["engine_config_line"].endswith("async_scheduling=True)")
    assert "kv_cache_tokens" not in parsed["field_notes"]

    absent = parse_engine_log("(Worker pid=9) model initialized without selection details\n")
    assert all(value is None for value in absent["values"].values())
    assert set(absent["field_notes"]) == set(absent["values"])
    assert absent["values"]["attention_backend"] is None
    assert absent["values"]["moe_kernel_or_backend"] is None
    assert absent["values"]["engine_config_line"] is None
    assert "attention_backend" in absent["field_notes"]
    assert "moe_kernel_or_backend" in absent["field_notes"]
    assert "engine_config_line" in absent["field_notes"]
    unquoted_enums = parse_engine_log(
        "Initializing a V1 LLM engine (v0.28.0) with config: "
        "compilation_config=CompilationConfig(level=2, mode=CompilationMode.VLLM_COMPILE, "
        "cudagraph_mode=CUDAGraphMode.FULL, cudagraph_capture_sizes=[1, 2])\n"
    )
    assert unquoted_enums["values"]["compilation_mode"] == "VLLM_COMPILE"
    assert unquoted_enums["values"]["cuda_graph_mode"] == "FULL"
    assert unquoted_enums["values"]["cuda_graph_capture_sizes"] == [1, 2]
    fusion_true = parse_engine_log(
        "Initializing a V1 LLM engine (v0.28.0) with config: "
        "compilation_config=CompilationConfig(pass_config=PassConfig(fuse_allreduce_rms=True))\n"
    )
    fusion_false = parse_engine_log(
        "Initializing a V1 LLM engine (v0.28.0) with config: "
        "compilation_config=CompilationConfig(pass_config=PassConfig(fuse_allreduce_rms=False))\n"
    )
    fusion_absent = parse_engine_log(
        "Initializing a V1 LLM engine (v0.28.0) with config: "
        "compilation_config=CompilationConfig(pass_config=PassConfig())\n"
    )
    assert fusion_true["values"]["fuse_allreduce_rms"] is True
    assert fusion_false["values"]["fuse_allreduce_rms"] is False
    assert fusion_absent["values"]["fuse_allreduce_rms"] is None
    fusion_only_outside_engine_config = parse_engine_log(
        "(Worker pid=41) diagnostic: fuse_allreduce_rms=True\n"
    )
    assert fusion_only_outside_engine_config["values"]["fuse_allreduce_rms"] is None
    print("SYNTHETIC_LOG_PARSER_PASS")


def test_fuse_allreduce_rms_parses_true_false_and_absent_as_unknown():
    for rendered, expected in (("True", True), ("False", False), (None, None)):
        suffix = "" if rendered is None else f"fuse_allreduce_rms={rendered}"
        parsed = parse_engine_log(
            "Initializing a V1 LLM engine (v0.28.0) with config: "
            f"compilation_config=CompilationConfig(pass_config=PassConfig({suffix}))\n"
        )
        assert parsed["values"]["fuse_allreduce_rms"] is expected
        if expected is None:
            assert "fuse_allreduce_rms" in parsed["field_notes"]


if __name__ == "__main__":
    main()


def test_native_v028_dictionary_config_and_grouped_token_count():
    # Shape retained from exp-1205-165049-067697's Llama startup log.
    text = (
        "Initializing a V1 LLM engine (v0.28.0) with config: "
        "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, "
        "'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, "
        "'cudagraph_capture_sizes': [1, 2, 4, 8], "
        "'pass_config': {'fuse_allreduce_rms': False}}\n"
        "GPU KV cache size: 907,680 tokens\n"
        "Chunked prefill is enabled with max_num_batched_tokens=8192.\n"
    )
    values = parse_engine_log(text)["values"]
    assert values["compilation_mode"] == "VLLM_COMPILE"
    assert values["cuda_graph_mode"] == "FULL_AND_PIECEWISE"
    assert values["cuda_graph_capture_sizes"] == [1, 2, 4, 8]
    assert values["fuse_allreduce_rms"] is False
    assert values["kv_cache_tokens"] == 907680
    assert values["max_num_batched_tokens"] == 8192
    assert values["async_scheduling"] is None
    assert values["kv_cache_block_count"] is None

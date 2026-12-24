"""End-to-end tests running unmodified vLLM 0.28.0 EngineCore on CPU via FrontierGhostExecutor."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from frontier.flash.clock_supervisor import (
    VirtualClockSupervisor,
    WorkloadRequest,
)
from frontier.flash.ghost_executor import (
    FrontierGhostExecutor,
    GhostExecutorConfig,
    build_vllm_config_for_ghost,
    ghost_executor_context,
)
from frontier.flash.ghost_kv_connector import GhostKVTransferPricing
from frontier.flash.ghost_realizer import MoERoutingConfig, SpecDecodeConfig




def _make_engine(
    model_name: str,
    flut_path: str,
    *,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    max_num_batched_tokens: int = 4096,
    block_size: int = 16,
    enable_chunked_prefill: bool = False,
    enable_prefix_caching: bool = False,
    dtype: str = "float16",
    tp: int = 1,
    dp: int = 1,
    num_gpu_blocks_override: int | None = None,
    moe_routing_config: MoERoutingConfig | None = None,
    spec_decode_config: SpecDecodeConfig | None = None,
    kv_transfer_config=None,
    kv_transfer_pricing: GhostKVTransferPricing | None = None,
    lane_id: int = 0,
    crn_seed: int = 42,
):
    from vllm.v1.engine.core import EngineCore

    vcfg = build_vllm_config_for_ghost(
        model_name,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        enable_chunked_prefill=enable_chunked_prefill,
        enable_prefix_caching=enable_prefix_caching,
        dtype=dtype,
        tp=tp,
        dp=dp,
        kv_transfer_config=kv_transfer_config,
    )
    gcfg = GhostExecutorConfig(
        flut_path=flut_path,
        crn_seed=crn_seed,
        num_gpu_blocks_override=num_gpu_blocks_override,
        moe_routing_config=moe_routing_config or MoERoutingConfig(),
        spec_decode_config=spec_decode_config or SpecDecodeConfig(),
        kv_transfer_pricing=kv_transfer_pricing or GhostKVTransferPricing(),
        frontier_model_name=model_name,
        lane_id=lane_id,
    )
    with ghost_executor_context(gcfg):
        eng = EngineCore(vcfg, FrontierGhostExecutor, log_stats=False)
    return eng


def test_platform_plugin_discovery_subprocess():
    code = (
        "import vllm.platforms as vp; "
        "p = vp.current_platform; "
        "print(type(p).__name__, p.device_name, p.supports_fp8())"
    )
    env = {**os.environ, "FRONTIER_FLASH_PLATFORM": "1"}
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "FrontierFlashPlatform" in res.stdout
    assert "NVIDIA H200 True" in res.stdout


def test_dense_and_moe_and_dsv4_spmd_quotienting(flash_flut_paths):
    # Dense llama2-7b (TP1)
    eng = _make_engine("llama2_7b_dense_example", str(flash_flut_paths["llama2_7b"]), num_gpu_blocks_override=1024)
    res = VirtualClockSupervisor({0: eng}).run([
        WorkloadRequest("d0", 0.0, 128, 16),
        WorkloadRequest("d1", 0.01, 256, 8),
    ])
    eng.shutdown()
    assert len(res.requests) == 2
    assert res.requests["d0"].request_num_decode_tokens == 16
    assert res.requests["d1"].request_num_decode_tokens == 8
    assert res.kv_peak_blocks > 0

    # MoE Qwen3-235B (TP8, single EngineCore process via SPMD rank quotienting!)
    eng_q = _make_engine(
        "Qwen3-235B-A22B",
        str(flash_flut_paths["qwen3_235b"]),
        dtype="bfloat16",
        tp=8,
        num_gpu_blocks_override=1024,
        moe_routing_config=MoERoutingConfig(policy="zipf", num_experts=128, topk=8, ep_size=1),
    )
    res_q = VirtualClockSupervisor({0: eng_q}).run([
        WorkloadRequest("q0", 0.0, 128, 8),
    ])
    eng_q.shutdown()
    assert res_q.requests["q0"].request_num_decode_tokens == 8
    assert res_q.requests["q0"].ttft_ms > 0.0

    # DeepSeek-V4-Flash (TP8 x DP4 x EP32, zero-VRAM Frontier capacity handshake!)
    eng_v4 = _make_engine(
        "deepseek-ai/DeepSeek-V4-Flash",
        str(flash_flut_paths["dsv4_ep32"]),
        max_model_len=4096,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        block_size=256,
        dtype="bfloat16",
        tp=8,
        dp=1,
    )
    ex_v4 = eng_v4.model_executor
    assert ex_v4.kv_capacity_info is not None
    phys_bytes, reserved, fam = ex_v4.kv_capacity_info
    assert phys_bytes == 1002240
    assert reserved == 1
    assert fam == "deepseek_v4_attention"
    assert ex_v4.num_gpu_blocks > 100
    res_v4 = VirtualClockSupervisor({0: eng_v4}).run([
        WorkloadRequest("v4-0", 0.0, 512, 8),
    ])
    eng_v4.shutdown()
    assert res_v4.requests["v4-0"].request_num_decode_tokens == 8
    assert res_v4.requests["v4-0"].ttft_ms > 0.0


def test_chunked_prefill_native(flash_flut_paths):
    eng = _make_engine(
        "llama2_7b_dense_example",
        str(flash_flut_paths["llama2_7b"]),
        max_model_len=4096,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        block_size=16,
        enable_chunked_prefill=True,
        num_gpu_blocks_override=1024,
    )
    res = VirtualClockSupervisor({0: eng}).run([
        WorkloadRequest("cp0", 0.0, 2048, 4),
    ])
    eng.shutdown()
    m = res.requests["cp0"]
    assert m.request_num_decode_tokens == 4
    # 2048 / 512 = 4 prefill chunks + 4 decode steps (verify chunked prefill splits prompt > 1 step)
    assert res.total_steps >= 7 and res.total_steps <= 9
    assert m.ttft_ms > 0.0 and m.request_e2e_time_ms > m.ttft_ms


def test_multi_turn_prefix_caching_native(flash_flut_paths):
    eng = _make_engine(
        "llama2_7b_dense_example",
        str(flash_flut_paths["llama2_7b"]),
        max_model_len=4096,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        block_size=16,
        enable_prefix_caching=True,
        num_gpu_blocks_override=1024,
    )
    turn1_prompt = list(range(100, 100 + 512))
    # Run Turn 1
    sup = VirtualClockSupervisor({0: eng})
    res1 = sup.run([WorkloadRequest("t1", 0.0, 512, 32, prompt_token_ids=turn1_prompt)])
    m1 = res1.requests["t1"]
    assert len(m1.output_token_ids) == 32

    # Build Turn 2 reusing Turn 1 prompt + Turn 1 deterministic output + 32 new tokens
    turn2_prompt = turn1_prompt + m1.output_token_ids + list(range(5000, 5032))
    eng.model_executor.total_steps = 0
    res2 = sup.run([WorkloadRequest("t2", 1.0, len(turn2_prompt), 8, prompt_token_ids=turn2_prompt)])
    m2 = res2.requests["t2"]
    eng.shutdown()

    assert m2.request_num_decode_tokens == 8
    # Turn 2 hits the 512+32 prefix in native vLLM BlockPool, so only ~32 new prompt tokens
    # are prefilled -> strictly lower TTFT than Turn 1's 512-token cold prefill!
    assert m2.ttft_ms < m1.ttft_ms


def test_preemption_native(flash_flut_paths):
    # Tight pool: block_size=16, num_gpu_blocks=13 (12 usable blocks = 192 tokens max!).
    # 3 requests arrive at t=0 each with 48 prompt (3 blocks -> 9/12 admitted) and decode 48 tokens (6 blocks -> 18/12 peak -> forces real vLLM preemption!).
    eng = _make_engine(
        "llama2_7b_dense_example",
        str(flash_flut_paths["llama2_7b"]),
        max_model_len=192,
        max_num_seqs=8,
        max_num_batched_tokens=192,
        block_size=16,
        enable_prefix_caching=False,
        num_gpu_blocks_override=13,
    )
    reqs = [WorkloadRequest(f"p{i}", 0.0, 48, 48) for i in range(3)]
    res = VirtualClockSupervisor({0: eng}).run(reqs)
    eng.shutdown()

    assert len(res.requests) == 3
    for i in range(3):
        assert res.requests[f"p{i}"].request_num_decode_tokens == 48
    assert sum(r.num_preemptions for r in res.requests.values()) >= 1


def test_disaggregated_pd_ghost_kv_connector(flash_flut_paths):
    from vllm.config import KVTransferConfig

    # Register GhostKVConnector
    from frontier.flash.ghost_kv_connector import register_ghost_kv_connector
    register_ghost_kv_connector()

    p_ktc = KVTransferConfig(
        kv_connector="GhostKVConnector",
        kv_role="kv_producer",
        engine_id="prefill-0",
    )
    d_ktc = KVTransferConfig(
        kv_connector="GhostKVConnector",
        kv_role="kv_consumer",
        engine_id="decode-0",
    )
    pricing = GhostKVTransferPricing(
        nixl_bw_gb_s=50.0,
        nixl_latency_ms=2.0,  # Visible 2 ms RDMA handshake latency
        kv_bytes_per_token=524288.0,  # 512 KB/token
    )
    p_eng = _make_engine(
        "llama2_7b_dense_example",
        str(flash_flut_paths["llama2_7b"]),
        block_size=16,
        num_gpu_blocks_override=1024,
        kv_transfer_config=p_ktc,
        kv_transfer_pricing=pricing,
        lane_id=0,
    )
    d_eng = _make_engine(
        "llama2_7b_dense_example",
        str(flash_flut_paths["llama2_7b"]),
        block_size=16,
        num_gpu_blocks_override=1024,
        kv_transfer_config=d_ktc,
        kv_transfer_pricing=pricing,
        lane_id=1,
    )
    sup = VirtualClockSupervisor(
        {0: p_eng, 1: d_eng},
        pd_roles={0: "prefill", 1: "decode"},
    )
    res = sup.run([WorkloadRequest("pd0", 0.0, 256, 8)])
    p_eng.shutdown()
    d_eng.shutdown()

    m = res.requests["pd0"]
    assert m.request_num_decode_tokens == 8
    # Expected NIXL wire delay: 2.0 + (256 * 524288) / 50e6 ≈ 4.68 ms on top of prefill
    assert m.request_e2e_time_ms > m.ttft_ms + 4.0


def test_crn_replay_determinism(flash_flut_paths):
    from frontier.flash.clock_supervisor import HostCPUTimer
    reqs = [WorkloadRequest(f"r{i}", i * 0.05, 128, 16) for i in range(6)]
    results = []
    for _ in range(2):
        eng = _make_engine("llama2_7b_dense_example", str(flash_flut_paths["llama2_7b"]), num_gpu_blocks_override=1024, crn_seed=777)
        res = VirtualClockSupervisor(
            {0: eng}, crn_seed=777, host_timer=HostCPUTimer(charge_host_cpu=False)
        ).run(reqs)
        eng.shutdown()
        results.append(res)

    for rid in [r.request_id for r in reqs]:
        a = results[0].requests[rid]
        b = results[1].requests[rid]
        assert a.output_token_ids == b.output_token_ids
        assert a.ttft_ms == pytest.approx(b.ttft_ms, abs=0.0)
        assert a.tpot_ms == pytest.approx(b.tpot_ms, abs=0.0)
        assert a.request_e2e_time_ms == pytest.approx(b.request_e2e_time_ms, abs=0.0)

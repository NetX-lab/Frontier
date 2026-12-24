"""Unit tests for CRNStreamManager and the 4-op GhostRealizer."""

from __future__ import annotations

import numpy as np
import pytest

from frontier.flash.crn import CRNStreamManager
from frontier.flash.ghost_realizer import (
    GhostRealizer,
    MoERoutingConfig,
    SemanticHint,
    SpecDecodeConfig,
    StoppingHazardConfig,
)


def test_crn_determinism_and_order_invariance():
    m1 = CRNStreamManager(master_seed=123, bit_generator="philox")
    m2 = CRNStreamManager(master_seed=123, bit_generator="philox")
    # Draw in opposite orders across two independent managers
    a1 = m1.stream("eos", "req-A").random(10)
    b1 = m1.stream("eos", "req-B").random(10)

    b2 = m2.stream("eos", "req-B").random(10)
    a2 = m2.stream("eos", "req-A").random(10)

    assert np.array_equal(a1, a2)
    assert np.array_equal(b1, b2)
    assert not np.array_equal(a1, b1)

    # PCG64 also supported and deterministic
    p1 = CRNStreamManager(master_seed=99, bit_generator="pcg64")
    p2 = CRNStreamManager(master_seed=99, bit_generator="pcg64")
    assert np.array_equal(p1.stream("x", "r1").random(5), p2.stream("x", "r1").random(5))

    # fast_u64 invariant to interleaving
    u_a1 = [m1.fast_u64("tok", "rA", i) for i in range(5)]
    u_b1 = [m1.fast_u64("tok", "rB", i) for i in range(5)]
    m1.reset()
    u_b2 = [m1.fast_u64("tok", "rB", i) for i in range(5)]
    u_a2 = [m1.fast_u64("tok", "rA", i) for i in range(5)]
    assert u_a1 == u_a2
    assert u_b1 == u_b2


def test_realizer_op1_trace_and_chunked_prefill():
    gr = GhostRealizer(
        CRNStreamManager(42),
        vocab_size=32000,
        stopping_config=StoppingHazardConfig(mode="trace"),
    )
    gr.register_request("r1", target_output_len=4, prompt_len=100, eos_token_id=2, ignore_eos=False)

    # Incomplete prefill chunks emit []
    assert gr.realize_tokens("r1", computed_after=32) == []
    assert gr.realize_tokens("r1", computed_after=64) == []
    assert gr.get_emitted_count("r1") == 0

    # Final prefill chunk emits 1st non-EOS token
    t1 = gr.realize_tokens("r1", computed_after=100)
    t2 = gr.realize_tokens("r1", computed_after=101)
    t3 = gr.realize_tokens("r1", computed_after=102)
    t4 = gr.realize_tokens("r1", computed_after=103)
    assert len(t1) == 1 and t1[0] != 2
    assert len(t2) == 1 and t2[0] != 2
    assert len(t3) == 1 and t3[0] != 2
    assert t4 == [2]  # EOS fires at target_output_len=4


def test_realizer_op1_tier1_hazard_and_semantic_hook():
    class _Hook:
        def on_request_step(self, req_id, step_idx, context_len):
            if step_idx == 2:
                return SemanticHint(force_eos=True)
            return None

    gr = GhostRealizer(
        CRNStreamManager(7),
        stopping_config=StoppingHazardConfig(
            mode="hazard", hazard_rate=0.05, min_tokens=1, max_tokens=200
        ),
    )
    gr.register_request("h1", prompt_len=8, eos_token_id=2, ignore_eos=False)
    emitted = []
    for s in range(200):
        tok = gr.sample_next_token("h1", step_idx=s, context_len=8 + s)
        emitted.append(tok)
        if tok == 2:
            break
    assert emitted[-1] == 2
    assert 1 <= len(emitted) <= 200

    # Q3 hook override
    gr2 = GhostRealizer(CRNStreamManager(7), semantic_hook=_Hook())
    gr2.register_request("h2", target_output_len=10, prompt_len=8, eos_token_id=2, ignore_eos=False)
    assert gr2.sample_next_token("h2", step_idx=0) != 2
    assert gr2.sample_next_token("h2", step_idx=1) != 2
    assert gr2.sample_next_token("h2", step_idx=2) == 2


def test_realizer_op2_spec_decode_and_drafts():
    gr = GhostRealizer(
        CRNStreamManager(11),
        spec_decode_config=SpecDecodeConfig(
            enabled=True, num_spec_tokens=4, acceptance_rate=0.7
        ),
    )
    gr.register_request("s1", target_output_len=20, prompt_len=16, ignore_eos=False)
    toks = gr.realize_tokens("s1", computed_after=16, num_draft_tokens=4)
    assert 1 <= len(toks) <= 5  # k_acc + 1 in [1, 5]

    drafts = gr.prepare_draft_tokens(["s1", "s2"], num_spec_tokens=3)
    assert drafts is not None
    assert len(drafts.draft_token_ids) == 2
    assert all(len(d) == 3 for d in drafts.draft_token_ids)
    taken = gr.take_draft_token_ids()
    assert taken is drafts
    assert gr.take_draft_token_ids() is None


@pytest.mark.parametrize(
    "policy",
    ["balanced", "random", "zipf", "position_cyclic", "dirichlet_multinomial"],
)
def test_realizer_op3_moe_policies(policy):
    cfg = MoERoutingConfig(
        policy=policy,
        num_experts=32,
        topk=4,
        ep_size=4,
        zipf_alpha=1.4,
        dirichlet_alpha=0.5,
        temporal_rho=0.8,
    )
    gr = GhostRealizer(CRNStreamManager(55), moe_routing_config=cfg)
    s0 = gr.sample_moe_routing(num_tokens=16, step_idx=0, layer_idx=0, materialize_counts=True)
    s1 = gr.sample_moe_routing(num_tokens=16, step_idx=1, layer_idx=0, materialize_counts=True)
    assert s0.total_routed_tokens == 64
    assert s0.expert_counts is not None and int(s0.expert_counts.sum()) == 64
    assert s0.straggler_ratio >= 1.0
    if policy == "balanced":
        assert s0.straggler_ratio == pytest.approx(1.0)
        assert s0.max_expert_load == 2
    if policy == "zipf":
        # Heavy head load on low-index experts
        assert s0.straggler_ratio > 1.0
    if policy == "dirichlet_multinomial":
        # Temporal correlation across consecutive steps
        c0 = s0.expert_counts.astype(np.float64)
        c1 = s1.expert_counts.astype(np.float64)
        assert np.corrcoef(c0, c1)[0, 1] > 0.2


def test_realizer_op4_found_inf():
    gr = GhostRealizer(CRNStreamManager(9))
    assert gr.sample_found_inf(0, overflow_prob=0.0) is False
    assert gr.sample_found_inf(0, overflow_prob=1.0) is True
    hits = sum(gr.sample_found_inf(i, overflow_prob=0.1) for i in range(1000))
    assert 50 <= hits <= 150

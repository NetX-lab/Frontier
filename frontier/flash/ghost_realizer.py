"""4-Op Host-Device Semantic Narrow Waist (GhostRealizer) for Frontier-Flash.

Implements the four discrete control-flow values that cross from GPU to CPU
in modern LLM serving/training/RL runtimes:
  1. Token Sampler (`sampled_token_ids` / `<EOS>` / `<tool_call>`)
  2. Speculative Decoding / MTP Acceptance (`k_acc` in {0..K_draft} + draft IDs)
  3. MoE Router `topk` Histogram (balanced, random, zipf, position_cyclic,
     and temporally correlated dirichlet_multinomial)
  4. Training/RL `found_inf` (GradScaler overflow fault injection)

Includes the Q3 `SemanticOracleHook` extensibility seam at zero runtime cost
when unset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from frontier.flash.crn import CRNStreamManager


StoppingMode = Literal["trace", "hazard"]
MoEPolicy = Literal[
    "balanced",
    "random",
    "zipf",
    "position_cyclic",
    "dirichlet_multinomial",
]


@dataclass(frozen=True)
class StoppingHazardConfig:
    mode: StoppingMode = "trace"
    hazard_rate: float = 0.01
    min_tokens: int = 1
    max_tokens: int = 4096
    tool_call_token_id: Optional[int] = None
    tool_call_prob: float = 0.0


@dataclass(frozen=True)
class SpecDecodeConfig:
    enabled: bool = False
    num_spec_tokens: int = 0
    acceptance_rate: float = 0.7
    markov_stay_accept: Optional[float] = None


@dataclass(frozen=True)
class MoERoutingConfig:
    policy: MoEPolicy = "balanced"
    num_experts: int = 256
    topk: int = 6
    ep_size: int = 1
    zipf_alpha: float = 1.2
    dirichlet_alpha: float = 1.0
    temporal_rho: float = 0.0


@dataclass(frozen=True)
class SemanticHint:
    """Optional Q3 closed-loop semantic override for a single request step."""

    force_eos: bool = False
    token_id_override: Optional[int] = None
    hazard_rate_override: Optional[float] = None
    moe_bias: Optional[np.ndarray] = None
    cohort_id: Optional[str] = None


@runtime_checkable
class SemanticOracleHook(Protocol):
    """Q3 extensibility seam for latent semantic surrogates."""

    def on_request_step(
        self, req_id: str, step_idx: int, context_len: int
    ) -> Optional[SemanticHint]:
        ...


@dataclass(slots=True)
class MoERoutingSample:
    """Per-step or per-layer expert load histogram and EP straggler summary."""

    expert_counts: Optional[np.ndarray]
    total_routed_tokens: int
    max_expert_load: int
    active_experts: int
    straggler_ratio: float


@dataclass(slots=True)
class _RequestGhostState:
    req_id: str
    target_output_len: Optional[int]
    prompt_len: int
    eos_token_id: int
    ignore_eos: bool
    cohort_id: str
    emitted_tokens: int = 0
    spec_prev_accepted: bool = True
    token_counter: int = 0
    base_tok_hash: int = 0


_UINT64_MASK = 0xFFFFFFFFFFFFFFFF
_INV_2_53 = 1.0 / (1 << 53)


def _mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _UINT64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return (x ^ (x >> 31)) & _UINT64_MASK


class GhostRealizer:
    """Seed-deterministic 4-op narrow-waist value realizer."""

    def __init__(
        self,
        crn: Optional[CRNStreamManager] = None,
        *,
        vocab_size: int = 32000,
        stopping_config: Optional[StoppingHazardConfig] = None,
        spec_decode_config: Optional[SpecDecodeConfig] = None,
        moe_routing_config: Optional[MoERoutingConfig] = None,
        semantic_hook: Optional[SemanticOracleHook] = None,
    ) -> None:
        self.crn = crn if crn is not None else CRNStreamManager()
        self.vocab_size = max(32, int(vocab_size))
        self._tok_min = 16
        self._tok_span = self.vocab_size - self._tok_min
        self.stopping_config = stopping_config or StoppingHazardConfig()
        self.spec_decode_config = spec_decode_config or SpecDecodeConfig()
        self.moe_routing_config = moe_routing_config or MoERoutingConfig()
        self.semantic_hook = semantic_hook

        self._reqs: Dict[str, _RequestGhostState] = {}
        self._pending_drafts: Optional[object] = None
        self._prev_dirichlet_probs: Dict[int, np.ndarray] = {}

        # Precompute Zipf probabilities once for fast hot-path MoE sampling
        e = max(1, int(self.moe_routing_config.num_experts))
        ranks = np.arange(1, e + 1, dtype=np.float64)
        zp = 1.0 / np.power(ranks, self.moe_routing_config.zipf_alpha)
        self._zipf_probs: np.ndarray = zp / zp.sum()

        # Cached balanced-routing stats key avoidance
        self._uniform_probs: np.ndarray = np.full(e, 1.0 / e, dtype=np.float64)

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------

    def register_request(
        self,
        req_id: str,
        *,
        target_output_len: Optional[int] = None,
        prompt_len: int = 0,
        eos_token_id: int = 2,
        ignore_eos: bool = False,
        cohort_id: str = "default",
    ) -> None:
        base_hash = self.crn.derive_seed("tok", req_id) & _UINT64_MASK
        self._reqs[req_id] = _RequestGhostState(
            req_id=req_id,
            target_output_len=target_output_len,
            prompt_len=int(prompt_len),
            eos_token_id=int(eos_token_id),
            ignore_eos=bool(ignore_eos),
            cohort_id=cohort_id,
            base_tok_hash=base_hash,
        )

    def release_request(self, req_id: str) -> None:
        self._reqs.pop(req_id, None)
        self.crn.release("tok", req_id)
        self.crn.release("eos", req_id)
        self.crn.release("spec", req_id)
        self.crn.release("draft", req_id)

    def get_emitted_count(self, req_id: str) -> int:
        st = self._reqs.get(req_id)
        return st.emitted_tokens if st is not None else 0

    def reset(self) -> None:
        self._reqs.clear()
        self._pending_drafts = None
        self._prev_dirichlet_probs.clear()

    # ------------------------------------------------------------------
    # Op 1: Token Sampler (<EOS> / <tool_call> / deterministic non-EOS)
    # ------------------------------------------------------------------

    def _draw_non_eos_token(self, st: _RequestGhostState) -> int:
        idx = st.token_counter
        st.token_counter = idx + 1
        h = _mix64(st.base_tok_hash ^ _mix64(idx))
        tok = self._tok_min + (h % self._tok_span)
        if tok == st.eos_token_id:
            tok = self._tok_min + ((h + 1) % self._tok_span)
        return int(tok)

    def sample_next_token(
        self,
        req_id: str,
        *,
        step_idx: int = 0,
        context_len: int = 0,
    ) -> int:
        """Emit one deterministic token ID according to Tier-0/Tier-1 policy."""
        st = self._reqs.get(req_id)
        if st is None:
            self.register_request(req_id)
            st = self._reqs[req_id]

        hook_hint: Optional[SemanticHint] = None
        if self.semantic_hook is not None:
            hook_hint = self.semantic_hook.on_request_step(req_id, step_idx, context_len)
            if hook_hint is not None:
                if hook_hint.token_id_override is not None:
                    st.emitted_tokens += 1
                    return int(hook_hint.token_id_override)
                if hook_hint.force_eos and not st.ignore_eos:
                    st.emitted_tokens += 1
                    return st.eos_token_id

        cfg = self.stopping_config
        next_pos = st.emitted_tokens + 1

        if cfg.mode == "trace":
            if (
                not st.ignore_eos
                and st.target_output_len is not None
                and next_pos >= st.target_output_len
            ):
                st.emitted_tokens = next_pos
                return st.eos_token_id
            st.emitted_tokens = next_pos
            return self._draw_non_eos_token(st)

        # Tier-1 stochastic stopping hazard
        if not st.ignore_eos and next_pos >= cfg.min_tokens:
            if next_pos >= cfg.max_tokens:
                st.emitted_tokens = next_pos
                return st.eos_token_id
            rate = (
                hook_hint.hazard_rate_override
                if (hook_hint is not None and hook_hint.hazard_rate_override is not None)
                else cfg.hazard_rate
            )
            u = self.crn.fast_uniform("eos", req_id, next_pos)
            if u < rate:
                st.emitted_tokens = next_pos
                return st.eos_token_id
            if (
                cfg.tool_call_token_id is not None
                and cfg.tool_call_prob > 0.0
                and u < rate + cfg.tool_call_prob
            ):
                st.emitted_tokens = next_pos
                return cfg.tool_call_token_id

        st.emitted_tokens = next_pos
        return self._draw_non_eos_token(st)

    def steps_until_possible_stop(
        self,
        req_id: str,
        max_lookahead: int,
        *,
        req_max_tokens: Optional[int] = None,
    ) -> int:
        """Exact side-effect-free horizon K >= 1 guaranteed free of EOS/tool_call stops.

        If step +1 could stop, returns 1 so the caller runs K=1 normally.
        If step +m is the earliest possible stop, returns max(1, m - 1).
        """
        if max_lookahead <= 1 or self.semantic_hook is not None:
            return 1
        st = self._reqs.get(req_id)
        if st is None:
            return 1
        cfg = self.stopping_config
        emitted = st.emitted_tokens
        limit = int(max_lookahead)
        if req_max_tokens is not None:
            rem_req = int(req_max_tokens) - emitted - 1
            if rem_req <= 1:
                return 1
            if rem_req < limit:
                limit = rem_req

        if cfg.mode == "trace":
            if not st.ignore_eos and st.target_output_len is not None:
                rem_tgt = int(st.target_output_len) - emitted - 1
                if rem_tgt <= 1:
                    return 1
                if rem_tgt < limit:
                    limit = rem_tgt
            return limit

        # Tier-1 stochastic stopping hazard: peek deterministically using stateless fast_uniform.
        if st.ignore_eos:
            return limit
        rem_max = int(cfg.max_tokens) - emitted - 1
        if rem_max <= 1:
            return 1
        if rem_max < limit:
            limit = rem_max

        stop_thresh = cfg.hazard_rate + (
            cfg.tool_call_prob if (cfg.tool_call_token_id is not None and cfg.tool_call_prob > 0.0) else 0.0
        )
        min_tok = int(cfg.min_tokens)
        fast_u = self.crn.fast_uniform
        for s in range(1, limit + 1):
            pos = emitted + s
            if pos >= min_tok and fast_u("eos", req_id, pos) < stop_thresh:
                return max(1, s - 1)
        return limit

    def sample_non_eos_tokens_batch(self, req_id: str, count: int) -> List[int]:
        """Emit `count` non-EOS tokens bit-for-bit identical to `sample_next_token`."""
        st = self._reqs[req_id]
        span = self._tok_span
        tok_min = self._tok_min
        eos_id = st.eos_token_id
        base_hash = st.base_tok_hash
        idx = st.token_counter
        out: List[int] = [0] * count
        mix = _mix64
        for s in range(count):
            h = mix(base_hash ^ mix(idx + s))
            tok = tok_min + (h % span)
            if tok == eos_id:
                tok = tok_min + ((h + 1) % span)
            out[s] = tok
        st.token_counter = idx + count
        st.emitted_tokens += count
        return out

    # ------------------------------------------------------------------
    # Op 2: Speculative Decoding / MTP Acceptance
    # ------------------------------------------------------------------

    def sample_spec_accept(self, req_id: str, num_draft_tokens: int) -> int:
        """Sample accepted draft token count k_acc in {0, ..., num_draft_tokens}."""
        if num_draft_tokens <= 0:
            return 0
        st = self._reqs.get(req_id)
        if st is None:
            self.register_request(req_id)
            st = self._reqs[req_id]

        cfg = self.spec_decode_config
        alpha = cfg.acceptance_rate
        stay = cfg.markov_stay_accept
        gen = self.crn.stream("spec", req_id)
        accepted = 0
        for _ in range(num_draft_tokens):
            p = stay if (stay is not None and st.spec_prev_accepted) else alpha
            if gen.random() < p:
                accepted += 1
                st.spec_prev_accepted = True
            else:
                st.spec_prev_accepted = False
                break
        return accepted

    def realize_tokens(
        self,
        req_id: str,
        *,
        computed_after: int,
        prompt_len: Optional[int] = None,
        num_draft_tokens: int = 0,
        step_idx: int = 0,
    ) -> List[int]:
        """Materialize sampled_token_ids for one request at a step.

        Follows vLLM 0.28.0 Scheduler.update_from_output semantics:
        - Incomplete prefill chunk (computed_after < prompt_len): return [].
        - Standard decode or final prefill chunk: return [tok].
        - Speculative decode (num_draft_tokens > 0): return k_acc + 1 tokens
          so Scheduler computes num_rejected = num_draft_tokens - k_acc and
          rolls back num_computed_tokens accordingly.
        """
        st = self._reqs.get(req_id)
        if st is None:
            self.register_request(req_id, prompt_len=prompt_len or 0)
            st = self._reqs[req_id]

        p_len = st.prompt_len if prompt_len is None else int(prompt_len)
        if computed_after < p_len:
            return []

        if num_draft_tokens <= 0:
            return [self.sample_next_token(req_id, step_idx=step_idx, context_len=computed_after)]

        k_acc = self.sample_spec_accept(req_id, num_draft_tokens)
        emit_count = k_acc + 1
        # Clamp emit_count so trace-mode requests do not overshoot target_output_len
        if (
            self.stopping_config.mode == "trace"
            and st.target_output_len is not None
        ):
            rem = max(1, st.target_output_len - st.emitted_tokens)
            if emit_count > rem:
                emit_count = rem
        elif st.emitted_tokens + emit_count > self.stopping_config.max_tokens:
            emit_count = max(1, self.stopping_config.max_tokens - st.emitted_tokens)

        tokens: List[int] = []
        for _ in range(emit_count):
            tok = self.sample_next_token(req_id, step_idx=step_idx, context_len=computed_after)
            tokens.append(tok)
            if tok == st.eos_token_id and not st.ignore_eos:
                break
        return tokens

    def prepare_draft_tokens(
        self, req_ids: Sequence[str], num_spec_tokens: int
    ) -> object:
        """Prepare deterministic DraftTokenIds for EngineCore.post_step()."""
        from vllm.v1.outputs import DraftTokenIds

        if num_spec_tokens <= 0 or not req_ids:
            self._pending_drafts = None
            return None
        draft_lists: List[List[int]] = []
        for rid in req_ids:
            gen = self.crn.stream("draft", rid)
            toks = [int(self._tok_min + (gen.integers(0, self._tok_span))) for _ in range(num_spec_tokens)]
            draft_lists.append(toks)
        drafts = DraftTokenIds(req_ids=list(req_ids), draft_token_ids=draft_lists)
        self._pending_drafts = drafts
        return drafts

    def take_draft_token_ids(self) -> object:
        drafts = self._pending_drafts
        self._pending_drafts = None
        return drafts

    # ------------------------------------------------------------------
    # Op 3: MoE Router topk Histogram
    # ------------------------------------------------------------------

    def sample_moe_routing(
        self,
        num_tokens: int,
        step_idx: int = 0,
        layer_idx: int = 0,
        *,
        materialize_counts: bool = False,
    ) -> MoERoutingSample:
        """Sample MoE expert routing histogram and EP straggler load ratio."""
        cfg = self.moe_routing_config
        e = max(1, int(cfg.num_experts))
        ep = max(1, int(cfg.ep_size))
        total = max(0, int(num_tokens) * int(cfg.topk))

        if total == 0:
            counts = np.zeros(e, dtype=np.int32) if materialize_counts else None
            return MoERoutingSample(counts, 0, 0, 0, 1.0)

        policy = cfg.policy
        if policy == "balanced":
            base, rem = divmod(total, e)
            max_load = base + (1 if rem > 0 else 0)
            active = min(total, e)
            # EP rank load under balanced assignment
            if ep == 1:
                straggler = 1.0
            else:
                local_e = max(1, e // ep)
                extra_local = min(rem, local_e)
                max_rank = local_e * base + extra_local
                mean_rank = total / ep
                straggler = max_rank / mean_rank if mean_rank > 0 else 1.0
            counts = None
            if materialize_counts:
                counts = np.full(e, base, dtype=np.int32)
                if rem:
                    counts[:rem] += 1
            return MoERoutingSample(counts, total, max_load, active, float(straggler))

        gen = self.crn.step_stream(f"moe_{policy}", step_idx, layer_idx)
        if policy == "random":
            counts = gen.multinomial(total, self._uniform_probs).astype(np.int32)
        elif policy == "zipf":
            counts = gen.multinomial(total, self._zipf_probs).astype(np.int32)
        elif policy == "position_cyclic":
            counts = np.zeros(e, dtype=np.int32)
            offset = (step_idx * cfg.topk + layer_idx) % e
            base, rem = divmod(total, e)
            if base:
                counts += base
            if rem:
                idx = (np.arange(rem) + offset) % e
                counts[idx] += 1
        elif policy == "dirichlet_multinomial":
            alpha_vec = np.full(e, max(1e-3, float(cfg.dirichlet_alpha)), dtype=np.float64)
            fresh_probs = gen.dirichlet(alpha_vec)
            rho = float(np.clip(cfg.temporal_rho, 0.0, 0.999))
            prev = self._prev_dirichlet_probs.get(layer_idx)
            if prev is not None and rho > 0.0:
                probs = rho * prev + (1.0 - rho) * fresh_probs
                probs /= probs.sum()
            else:
                probs = fresh_probs
            self._prev_dirichlet_probs[layer_idx] = probs
            counts = gen.multinomial(total, probs).astype(np.int32)
        else:
            raise ValueError(f"Unknown MoE routing policy: {policy!r}")

        max_load = int(counts.max())
        active = int(np.count_nonzero(counts))
        if ep == 1:
            straggler = 1.0
        else:
            local_e = max(1, e // ep)
            usable = local_e * ep
            if usable == e:
                rank_loads = counts.reshape(ep, local_e).sum(axis=1)
            else:
                rank_loads = np.array([c.sum() for c in np.array_split(counts, ep)])
            mean_rank = total / ep
            straggler = float(rank_loads.max()) / mean_rank if mean_rank > 0 else 1.0

        return MoERoutingSample(
            expert_counts=counts,
            total_routed_tokens=total,
            max_expert_load=max_load,
            active_experts=active,
            straggler_ratio=straggler,
        )

    # ------------------------------------------------------------------
    # Op 4: Training / RL GradScaler found_inf
    # ------------------------------------------------------------------

    def sample_found_inf(self, step_idx: int, overflow_prob: float = 0.0) -> bool:
        """Bernoulli overflow flag for training/RL GradScaler recovery testing."""
        if overflow_prob <= 0.0:
            return False
        if overflow_prob >= 1.0:
            return True
        return self.crn.fast_uniform("found_inf", int(step_idx)) < overflow_prob

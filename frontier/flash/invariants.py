"""RSI guardrails for Frontier-Flash: KV accounting invariants & outside_profile.

1. `KVAccountingInvariantChecker`: O(changed_blocks) incremental shadow tracker
   detecting physical block aliasing (corrupted shared decode/mismatched prefix
   blocks), out-of-range block IDs, and pool/request capacity overruns that
   Ghost Tensors would otherwise mask silently.
2. `OutsideProfileAccumulator`: Q2 epistemic seam tracking out-of-profile step
   fraction, conservative upper-envelope penalty multiplier, and strict abort.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from frontier.flash.lut_evaluator import OutOfProfileError


class KVInvariantViolationError(RuntimeError):
    """Base error for shadow KV memory accounting violations."""


class KVAliasingError(KVInvariantViolationError):
    """Raised when two active requests alias an unshared/mismatched physical block."""


class KVCapacityError(KVInvariantViolationError):
    """Raised when block IDs overflow physical pool bounds or scheduled tokens."""


class KVAccountingInvariantChecker:
    """Incremental shadow checker over native vLLM SchedulerOutput deltas."""

    def __init__(
        self,
        num_gpu_blocks: int,
        block_size: int,
        *,
        enable_prefix_caching: bool = False,
        null_block_id: int = 0,
        enabled: bool = True,
        group_block_sizes: Optional[Sequence[int]] = None,
    ) -> None:
        self.num_gpu_blocks = int(num_gpu_blocks)
        self.block_size = int(block_size)
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.null_block_id = int(null_block_id)
        self.enabled = bool(enabled)
        self._group_block_sizes: Tuple[int, ...] = (
            tuple(int(x) for x in group_block_sizes)
            if group_block_sizes
            else (self.block_size,)
        )

        # req_id -> tuple of block-ID lists (one per KV cache group)
        self._req_blocks: Dict[str, List[List[int]]] = {}
        # req_id -> (group_id, block_id) -> list of logical positions in req
        # (fast ownership index: (group_id, block_id) -> dict[req_id, first_pos])
        self._block_owners: Dict[Tuple[int, int], Dict[str, int]] = {}
        self._req_prompt_tokens: Dict[str, List[int]] = {}
        self._req_computed: Dict[str, int] = {}
        self._max_live_blocks: int = 0
        self._steps_checked: int = 0

    @property
    def live_block_count(self) -> int:
        return len(self._block_owners)

    @property
    def peak_live_blocks(self) -> int:
        return self._max_live_blocks

    @property
    def steps_checked(self) -> int:
        return self._steps_checked

    def _release_request(self, req_id: str) -> None:
        groups = self._req_blocks.pop(req_id, None)
        self._req_prompt_tokens.pop(req_id, None)
        self._req_computed.pop(req_id, None)
        if not groups:
            return
        owners = self._block_owners
        null_id = self.null_block_id
        for gid, bids in enumerate(groups):
            for bid in bids:
                if bid == null_id:
                    continue
                key = (gid, bid)
                o = owners.get(key)
                if o is not None:
                    o.pop(req_id, None)
                    if not o:
                        del owners[key]

    def _attach_blocks(
        self,
        req_id: str,
        gid: int,
        new_bids: Sequence[int],
        start_pos: int,
    ) -> None:
        null_id = self.null_block_id
        n_blocks = self.num_gpu_blocks
        owners = self._block_owners
        prefix_on = self.enable_prefix_caching
        prompt_toks = self._req_prompt_tokens.get(req_id) if prefix_on else None
        g_bs = (
            self._group_block_sizes[gid]
            if gid < len(self._group_block_sizes)
            else self.block_size
        )

        for offset, bid in enumerate(new_bids):
            if bid < 0 or bid >= n_blocks:
                raise KVCapacityError(
                    f"Request {req_id} group {gid} allocated out-of-range block_id={bid} "
                    f"(num_gpu_blocks={n_blocks})"
                )
            if bid == null_id:
                continue
            pos = start_pos + offset
            key = (gid, bid)
            o = owners.get(key)
            if o is None:
                owners[key] = {req_id: pos}
                continue
            if req_id in o:
                # Duplicate block ID inside the same request is only invalid if
                # it is not prefix-cached self-reuse (still reject for safety).
                if not prefix_on:
                    raise KVAliasingError(
                        f"Request {req_id} aliases its own block_id={bid} in group {gid}"
                    )
                continue
            # Multiple active requests share this physical block ID.
            if not prefix_on:
                raise KVAliasingError(
                    f"KV block aliasing detected on group={gid} block_id={bid}: "
                    f"req={req_id} overlaps active owners={sorted(o.keys())}"
                )
            # With prefix caching enabled, verify full read-only prefix match
            # across token slices whenever prompt token IDs are known.
            if prompt_toks is not None:
                s0 = pos * g_bs
                s1 = s0 + g_bs
                if s1 > len(prompt_toks):
                    raise KVAliasingError(
                        f"Non-full/decode block aliasing on group={gid} block_id={bid}: "
                        f"req={req_id} pos={pos} exceeds prompt_len={len(prompt_toks)}"
                    )
                cand_slice = prompt_toks[s0:s1]
                for peer_id, peer_pos in o.items():
                    peer_toks = self._req_prompt_tokens.get(peer_id)
                    if peer_toks is None:
                        continue
                    p0 = peer_pos * g_bs
                    p1 = p0 + g_bs
                    if p1 > len(peer_toks) or peer_toks[p0:p1] != cand_slice:
                        raise KVAliasingError(
                            f"Prefix-cache content mismatch on group={gid} block_id={bid}: "
                            f"req={req_id} (pos={pos}) vs peer={peer_id} (pos={peer_pos})"
                        )
            o[req_id] = pos

    def verify_step(self, scheduler_output: object) -> None:
        """Incrementally validate block ownership and capacity for one step."""
        if not self.enabled:
            return

        # 1. Release finished and preempted requests
        finished = getattr(scheduler_output, "finished_req_ids", None)
        if finished:
            for rid in finished:
                self._release_request(rid)
        preempted = getattr(scheduler_output, "preempted_req_ids", None)
        if preempted:
            for rid in preempted:
                self._release_request(rid)

        # 2. Newly scheduled requests
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", ())
        for nr in new_reqs:
            rid = nr.req_id
            if rid in self._req_blocks:
                self._release_request(rid)
            if nr.prompt_token_ids is not None:
                self._req_prompt_tokens[rid] = list(nr.prompt_token_ids)
            self._req_computed[rid] = int(nr.num_computed_tokens)
            groups = [list(g) for g in nr.block_ids]
            self._req_blocks[rid] = groups
            for gid, bids in enumerate(groups):
                self._attach_blocks(rid, gid, bids, 0)

        # 3. Cached / resumed requests
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None and cached.req_ids:
            resumed = cached.resumed_req_ids
            c_rids = cached.req_ids
            c_nbids = cached.new_block_ids
            c_comp = cached.num_computed_tokens
            for i, rid in enumerate(c_rids):
                new_b = c_nbids[i]
                if rid in resumed:
                    # Preserve prompt tokens across preemption resume!
                    saved_prompt = self._req_prompt_tokens.get(rid)
                    self._release_request(rid)
                    if saved_prompt is not None:
                        self._req_prompt_tokens[rid] = saved_prompt
                    groups = [list(g) for g in new_b] if new_b is not None else []
                    self._req_blocks[rid] = groups
                    for gid, bids in enumerate(groups):
                        self._attach_blocks(rid, gid, bids, 0)
                elif new_b is not None:
                    groups = self._req_blocks.get(rid)
                    if groups is None:
                        groups = [list(g) for g in new_b]
                        self._req_blocks[rid] = groups
                        for gid, bids in enumerate(groups):
                            self._attach_blocks(rid, gid, bids, 0)
                    else:
                        for gid, add_bids in enumerate(new_b):
                            if not add_bids:
                                continue
                            if gid >= len(groups):
                                groups.append([])
                            start_pos = len(groups[gid])
                            groups[gid].extend(add_bids)
                            self._attach_blocks(rid, gid, add_bids, start_pos)
                self._req_computed[rid] = int(c_comp[i])

        # 4. Capacity checks: unique non-null live blocks across pool
        # For single-group pools, unique non-null blocks must be <= num_gpu_blocks - 1.
        # For multi-group packed pools, block IDs are globally unique across groups too.
        live_unique = len(self._block_owners)
        if live_unique > self._max_live_blocks:
            self._max_live_blocks = live_unique
        max_usable = max(0, self.num_gpu_blocks - (1 if self.null_block_id == 0 else 0))
        if live_unique > max_usable:
            raise KVCapacityError(
                f"Live KV blocks ({live_unique}) exceed physical pool capacity "
                f"({max_usable}; num_gpu_blocks={self.num_gpu_blocks})"
            )

        # 5. Per-request capacity check on scheduled tokens
        num_sched = getattr(scheduler_output, "num_scheduled_tokens", None)
        if num_sched:
            bs = self.block_size
            for rid, q_toks in num_sched.items():
                groups = self._req_blocks.get(rid)
                if not groups:
                    continue
                comp = self._req_computed.get(rid, 0)
                needed_toks = comp + int(q_toks)
                alloc_toks = len(groups[0]) * bs
                if needed_toks > alloc_toks:
                    raise KVCapacityError(
                        f"Request {rid} scheduled {needed_toks} tokens (computed={comp}, "
                        f"query={q_toks}) exceeding allocated capacity {alloc_toks} "
                        f"({len(groups[0])} blocks * block_size={bs})"
                    )

        self._steps_checked += 1

    def reset(self) -> None:
        self._req_blocks.clear()
        self._block_owners.clear()
        self._req_prompt_tokens.clear()
        self._req_computed.clear()
        self._max_live_blocks = 0
        self._steps_checked = 0


OOPMode = Literal["warn", "penalize", "strict"]


class OutsideProfileAccumulator:
    """Q2 epistemic seam tracking out-of-profile step timing and penalties."""

    def __init__(
        self,
        *,
        mode: OOPMode = "warn",
        penalty_multiplier: float = 1.25,
        max_oop_fraction: Optional[float] = None,
    ) -> None:
        if mode not in ("warn", "penalize", "strict"):
            raise ValueError(f"Unsupported OOP mode={mode!r}")
        self.mode: OOPMode = mode
        self.penalty_multiplier = float(penalty_multiplier)
        self.max_oop_fraction = max_oop_fraction
        self.total_steps: int = 0
        self.out_of_profile_steps: int = 0
        self.reasons: Counter[str] = Counter()
        self.total_epistemic_lower_ms: float = 0.0
        self.total_epistemic_upper_ms: float = 0.0

    @property
    def out_of_profile_step_fraction(self) -> float:
        if self.total_steps == 0:
            return 0.0
        return self.out_of_profile_steps / self.total_steps

    def record(
        self,
        gpu_step_ms: float,
        out_of_profile: bool,
        reason: str = "",
    ) -> float:
        self.total_steps += 1
        step_ms = float(gpu_step_ms)
        if out_of_profile:
            self.out_of_profile_steps += 1
            if reason:
                self.reasons[reason] += 1
            else:
                self.reasons["outside_profile"] += 1
            upper = step_ms * self.penalty_multiplier
            self.total_epistemic_lower_ms += step_ms
            self.total_epistemic_upper_ms += upper
            if self.mode == "strict":
                raise OutOfProfileError(
                    f"Step {self.total_steps} left calibrated .flut bounds "
                    f"(reason={reason or 'outside_profile'}, gpu_step_ms={step_ms:.4f})"
                )
            if (
                self.max_oop_fraction is not None
                and self.out_of_profile_step_fraction > self.max_oop_fraction
            ):
                raise OutOfProfileError(
                    f"out_of_profile_step_fraction={self.out_of_profile_step_fraction:.4f} "
                    f"exceeded max_oop_fraction={self.max_oop_fraction:.4f}"
                )
            if self.mode == "penalize":
                return upper
            return step_ms

        self.total_epistemic_lower_ms += step_ms
        self.total_epistemic_upper_ms += step_ms
        return step_ms

    def summary(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "total_steps": self.total_steps,
            "out_of_profile_steps": self.out_of_profile_steps,
            "out_of_profile_step_fraction": self.out_of_profile_step_fraction,
            "total_epistemic_lower_ms": self.total_epistemic_lower_ms,
            "total_epistemic_upper_ms": self.total_epistemic_upper_ms,
            "reasons": dict(self.reasons),
        }

    def reset(self) -> None:
        self.total_steps = 0
        self.out_of_profile_steps = 0
        self.reasons.clear()
        self.total_epistemic_lower_ms = 0.0
        self.total_epistemic_upper_ms = 0.0

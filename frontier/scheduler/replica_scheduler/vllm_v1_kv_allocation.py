"""KV block accounting, allocation and preemption for the vLLM V1 scheduler.

This is the memory side of admission: how many tokens a request has already had
accounted, how many blocks its next step needs, whether those blocks are
available, and which request to preempt when they are not.
"""

from math import ceil
from typing import List, Optional

from frontier.attention.families import get_attention_family
from frontier.attention.gdn.guards import validate_gdn_runtime_support
from frontier.entities.batch import Request, KVBlockTableWrites
from frontier.errors import FrontierMemoryOOMError
from frontier.kv_cache.base_kv_cache_manager import KVCacheAllocationResult
from frontier.logger import get_cluster_logger
from frontier.scheduler.replica_scheduler.vllm_v1_decision_log import (
    schedule_decision_logging_enabled,
)
from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import (
    priority_policy_key,
)
from frontier.scheduler.replica_scheduler.vllm_v1_prefix_cache import (
    PrefixCacheAdmission,
)
from frontier.types import ClusterType


class KvBlockAllocation:
    """Token accounting, KV block allocation and preemption."""

    def _is_deepseek_v4_kv_allocation(self) -> bool:
        # V4's grouped pages carry their own NIXL ownership, remote reservation
        # and block-table write rules; other grouped families use the common paths.
        return (
            self._is_grouped_kv_allocation()
            and self._kv_cache_manager.cache_capacity.family_id
            == "deepseek_v4_attention"
        )

    def _record_kv_block_table_writes(self, requests: List[Request]) -> KVBlockTableWrites:
        """Native add writes a full row; update appends only new group entries.

        V2 model_runner.py:992-994,1022-1025; block_table.py:107-121.
        Reclamation changes block IDs to null in place and retains lengths.
        NIXL reservations have never forwarded and therefore add a full row.
        """
        from frontier.attention.deepseek_v4 import DeepSeekV4CoverageError

        continuing, new_rows = [], []
        for request in requests:
            tables = self._kv_cache_manager.get_group_block_ids(request.id)
            lengths = {group.group_id: len(tables[group.group_id])
                       for group in self._kv_cache_capacity.groups}
            previous = self._group_block_table_lengths.get(request.id)
            if previous is None:
                new_rows.append((request.id, tuple(lengths.items())))
            else:
                for group, length in lengths.items():
                    appended = length - previous[group]
                    if appended < 0:
                        raise DeepSeekV4CoverageError(
                            f"V4 dsv4_block_table_write: continuing row {request.id}/{group} shrank"
                        )
                    if appended:
                        continuing.append((request.id, group, appended))
            self._group_block_table_lengths[request.id] = lengths
        return KVBlockTableWrites(tuple(continuing), tuple(new_rows))

    def _forget_kv_block_table_row(self, request_id: int) -> None:
        # Native finish/free removes request state (model_runner.py:913-953).
        if self._is_deepseek_v4_kv_allocation():
            self._group_block_table_lengths.pop(request_id, None)

    def _set_prefill_compute_target(self, request: Request) -> None:
        """Select the registered P target only for the measured NIXL transfer."""
        from frontier.config import global_vars
        from frontier.kv_cache_transfer.measured_kv_cache_transfer_predictor import (
            MeasuredKVCacheTransferPredictor,
        )

        if self._cluster_type != ClusterType.PREFILL:
            return
        capacity = self._kv_cache_capacity
        transfer_predictor = getattr(self._cluster_scheduler, "_kv_cache_transfer_predictor", None)
        if (
            global_vars.get_sys_arch() != "pd-disaggregation"
            or global_vars.get_kv_connector() != "nixl"
            or capacity is None or not capacity.is_grouped
            or not isinstance(transfer_predictor, MeasuredKVCacheTransferPredictor)
            or int(self._replica_config.num_pipeline_stages) != 1
            or self._is_prefix_caching_enabled()
            or self._spec_decode_enabled
        ):
            return
        family = get_attention_family(capacity.family_id)
        resolver = family.kv_transfer_prefill_target_resolver
        if resolver is not None:
            request.set_prefill_compute_target(
                resolver(request.num_prefill_tokens, int(self._config.block_size))
            )

    def _get_available_kv_blocks(self) -> int:
        if self._is_grouped_kv_allocation():
            return int(self._kv_cache_manager.block_pool.get_num_free_blocks())
        return int(self._config.num_blocks - self._num_allocated_blocks)

    def _get_grouped_cache_state(self, request: Request) -> dict:
        """Describe existing pool ownership without changing request state."""
        cache = self._kv_cache_manager
        capacity = cache.cache_capacity
        pool = cache.block_pool
        groups = cache.get_group_block_ids(request.id)
        block_ids = {block_id for table in groups.values() for block_id in table if block_id is not None}
        fixed_bytes = capacity.fixed_bytes_per_request_slot
        fixed_reservation = fixed_bytes * self._admitted_request_capacity if fixed_bytes else 0
        return {
            "group_block_ids": groups,
            "block_ref_counts": {str(block_id): pool.blocks[block_id].ref_cnt for block_id in sorted(block_ids)},
            "has_grouped_allocation": cache.has_grouped_allocation(request.id),
            "request_allocated_blocks": int(self._allocation_map.get(request.id, 0)),
            "scheduler_allocated_blocks": int(self._num_allocated_blocks),
            "pool_num_blocks": int(cache.num_gpu_blocks),
            "pool_used_blocks": int(cache.num_used_blocks),
            "pool_free_blocks": int(pool.get_num_free_blocks()),
            "pool_reserved_blocks": int(pool.reserved_blocks),
            "physical_block_size_bytes": int(capacity.physical_block_size_bytes),
            "fixed_cache_reservation_bytes": int(fixed_reservation),
            "settled_num_computed_tokens": self._get_settled_kv_progress(request),
            "scheduled_num_computed_tokens": self._get_explicit_scheduler_num_computed_tokens(request),
            "reclamation_num_computed_tokens": cache._settled_tokens.get(request.id),
            "num_processed_tokens": int(request.num_processed_tokens),
            "num_emitted_decode_tokens": int(request.num_emitted_decode_tokens),
            "completed": bool(request.completed),
        }

    def _emit_grouped_cache_batch_event(self, event: str, request: Request, batch) -> None:
        """Join completion and release diagnostics to the actual batch end."""
        if not schedule_decision_logging_enabled() or not self._is_grouped_kv_allocation():
            return
        self._emit_schedule_decision_event(
            event=event, decision_result=None, request_id=request.id,
            token_budget=int(self._current_iteration_token_budget), num_tokens=0,
            event_time=batch.completed_at,
            extra_fields={
                "grouped_cache_schema_version": 1, "batch_id": batch.id,
                "evidence_kind": "source_structural_state",
                "grouped_cache_state": self._get_grouped_cache_state(request),
            },
        )

    def _get_settled_kv_progress(self, request: Request) -> int:
        """Return completed KV progress without optimistic scheduler state."""
        if request.is_recomputing:
            return int(request.num_context_tokens)
        processed_tokens = int(request.num_processed_tokens)
        if self._cluster_type == ClusterType.DECODE and self._is_deepseek_v4_kv_allocation():
            # The remote prompt is present, but D replays its final token before
            # sampling. Its scheduler frontier can therefore trail the prompt.
            return min(processed_tokens, self._get_scheduler_num_computed_tokens(request))
        if (
            getattr(self, "_cluster_type", None) == ClusterType.MONOLITHIC
            and request.is_prefill_complete
            and processed_tokens > int(request.num_prefill_tokens)
        ):
            return max(int(request.num_prefill_tokens), processed_tokens - 1)
        return processed_tokens

    def _get_grouped_admission_blocks(self, request: Request) -> int:
        peak_context_tokens = int(
            request.prefill_compute_target if self._cluster_type == ClusterType.PREFILL
            else request.num_prefill_tokens
        )
        if self._cluster_type != ClusterType.PREFILL:
            peak_context_tokens += int(request.num_decode_tokens) - 1
        # vLLM bounds the tokens in flight by max_concurrent_batches x
        # max_num_batched_tokens (config/vllm.py).
        return int(
            self._kv_cache_manager.get_num_admission_blocks(
                peak_context_tokens,
                max_model_len=int(self._max_model_len),
                max_in_flight_tokens=int(self._max_concurrent_batches)
                * int(self._config.max_tokens_in_batch),
            )
        )

    def _check_request_fits_kv_pool(self, request: Request) -> None:
        """Reject a request whose peak context needs more blocks than the pool.

        vLLM refuses to start when its KV cache cannot hold max_model_len
        tokens. Such a request would otherwise be preempted and admitted again
        without end.
        """
        peak_context_tokens = (
            request.prefill_compute_target if self._cluster_type == ClusterType.PREFILL
            else request.num_prefill_tokens
        )
        if self._cluster_type != ClusterType.PREFILL:
            # The last output token is sampled but never written to the cache.
            peak_context_tokens += request.num_decode_tokens - 1
        if self._is_grouped_kv_allocation():
            num_peak_blocks = self._get_grouped_admission_blocks(request)
            reserved_blocks = int(self._kv_cache_manager.block_pool.reserved_blocks)
            usable_blocks = int(self._config.num_blocks) - reserved_blocks
            fits = num_peak_blocks + self._watermark_blocks <= usable_blocks
        else:
            num_peak_blocks = ceil(peak_context_tokens / self._config.block_size)
            reserved_blocks = 0
            usable_blocks = int(self._config.num_blocks)
            fits = num_peak_blocks <= usable_blocks
        if not fits:
            raise FrontierMemoryOOMError(
                f"Request {request.id} needs {num_peak_blocks} KV blocks for its "
                f"{peak_context_tokens}-token context, more than the replica's "
                "KV cache holds.",
                reason="request_exceeds_kv_cache",
                details={
                    "cluster_type": self._cluster_type.name,
                    "total_blocks": int(self._config.num_blocks),
                    "reserved_blocks": reserved_blocks,
                    "allocatable_blocks": usable_blocks,
                    "watermark_blocks": int(self._watermark_blocks),
                    "block_size": int(self._config.block_size),
                },
            )

    def get_kv_transfer_source_prompt_common_blocks(self, request: Request) -> int:
        """Return source-backed prompt pages while PREFILL retains ownership."""
        if self._cluster_type != ClusterType.PREFILL:
            raise RuntimeError("KV transfer source ownership requires PREFILL")
        if request.id not in self._pending_kv_transfer_requests:
            raise RuntimeError(
                f"Request {request.id} is not pending PREFILL KV transfer"
            )
        prompt_blocks = ceil(request.prefill_compute_target / self._config.block_size)
        allocated_blocks = int(self._allocation_map.get(request.id, 0))
        if allocated_blocks < prompt_blocks:
            raise RuntimeError(
                f"PREFILL request {request.id} owns {allocated_blocks} blocks but "
                f"its prompt requires {prompt_blocks}"
            )
        return prompt_blocks

    def validate_kv_transfer_source_release(self, request: Request) -> None:
        """Preflight P ownership before any transfer-end mutation or metric."""
        if self._is_deepseek_v4_kv_allocation():
            self.get_kv_transfer_source_group_block_ids(request)
        else:
            self.get_kv_transfer_source_prompt_common_blocks(request)
        if request.id not in self._kv_transfer_start_claimed_request_ids:
            raise RuntimeError(
                f"Request {request.id} has no active NIXL transfer start claim"
            )

    def claim_kv_transfer_start(self, request: Request) -> None:
        """Claim one P-owned request before target placement and reservation."""
        if self._is_deepseek_v4_kv_allocation():
            self.get_kv_transfer_source_group_block_ids(request)
        else:
            self.get_kv_transfer_source_prompt_common_blocks(request)
        if request.id in self._kv_transfer_start_claimed_request_ids:
            raise RuntimeError(
                f"Duplicate NIXL transfer start for request {request.id}"
            )
        self._kv_transfer_start_claimed_request_ids.add(request.id)

    def get_kv_transfer_source_group_block_ids(self, request: Request):
        """Snapshot actual P ownership after the native pre-handoff pruning."""
        if self._cluster_type != ClusterType.PREFILL or request.id not in self._pending_kv_transfer_requests:
            raise RuntimeError("Grouped KV transfer requires pending PREFILL ownership")
        if self._is_request_active_in_batch(request):
            raise RuntimeError("Grouped KV handoff cannot prune an in-flight request")
        self._kv_cache_manager.reclaim_skipped_blocks(
            request, settled_num_computed_tokens=int(request.num_prefill_tokens),
        )
        self._sync_prefix_cache_allocation_state(request)
        return self._kv_cache_manager.get_group_block_ids(request.id)

    def abandon_kv_transfer_start_claim(self, request: Request) -> None:
        """Release a start claim when target reservation setup fails."""
        if request.id not in self._kv_transfer_start_claimed_request_ids:
            raise RuntimeError(
                f"Request {request.id} has no NIXL transfer start claim"
            )
        self._kv_transfer_start_claimed_request_ids.remove(request.id)

    def validate_kv_transfer_target_scope(
        self, request: Request, *, num_computed_tokens: Optional[int] = None,
    ) -> None:
        """Reject unsupported structural NIXL targets without mutating state."""
        if self._cluster_type != ClusterType.DECODE:
            raise RuntimeError("KV transfer target reservation requires DECODE")
        capacity = getattr(self, "_kv_cache_capacity", None)
        if capacity is None or not (
            (capacity.family_id == "deepseek_v4_attention" and capacity.is_grouped and capacity.block_size == 256)
            or get_attention_family(capacity.family_id).kv_transfer_payload_resolver is not None
        ):
            raise NotImplementedError(
                "NIXL target reservation requires grouped V4 block256 or an attention "
                "family with a structural transfer payload"
            )
        if int(self._replica_config.num_pipeline_stages) != 1:
            raise NotImplementedError("NIXL target reservation supports PP1 only")
        if self._is_prefix_caching_enabled():
            raise NotImplementedError("NIXL target reservation excludes prefix caching")
        if getattr(self, "_spec_decode_enabled", False):
            raise NotImplementedError(
                "NIXL target reservation excludes speculative decoding and MTP"
            )
        self._check_request_fits_max_model_len(request)
        self._check_request_fits_kv_pool(request)
        if num_computed_tokens is not None:
            if (
                type(num_computed_tokens) is not int
                or not 0 < num_computed_tokens < request.num_prefill_tokens
                or num_computed_tokens % self._config.block_size
            ):
                raise ValueError("Measured NIXL reservation requires complete prefix blocks")
            if request.num_prefill_tokens - num_computed_tokens > self._max_num_scheduled_tokens:
                raise ValueError("Measured NIXL prompt tail exceeds the D token budget")

    def reserve_kv_transfer_target(
        self, request: Request, *, num_computed_tokens: Optional[int] = None,
    ) -> Optional[int]:
        """Reserve the prompt's DECODE blocks before structural NIXL READ.

        vLLM's async remote load schedules no new tokens and no lookahead, so
        it holds only the prompt's blocks. Once the load lands, vLLM sets
        num_computed_tokens to the prompt length minus one and recomputes the
        last prompt token to sample (scheduler.py _update_waiting_for_remote_kv).
        Seeding that frontier sizes the reservation, and the first D step,
        to exactly the prompt's blocks.
        """
        self.validate_kv_transfer_target_scope(request, num_computed_tokens=num_computed_tokens)
        receiving = self._kv_transfer_receiving_request_ids
        ready = self._kv_transfer_ready_request_ids
        if request.id in receiving or request.id in ready:
            raise RuntimeError(
                f"Request {request.id} already owns a NIXL target reservation"
            )
        if request.id in self._allocation_map:
            raise RuntimeError(
                f"Request {request.id} already has a DECODE allocation"
            )
        self._check_request_fits_kv_pool(request)
        frontiers = self._scheduled_num_computed_tokens_by_request
        if self._is_deepseek_v4_kv_allocation():
            manager = self._kv_cache_manager
            remote = dict(
                scheduler_num_computed_tokens=0,
                num_external_computed_tokens=int(request.num_prefill_tokens),
            )
            admission = self._get_grouped_admission_blocks(request)
            if (
                self._get_available_kv_blocks() - admission < self._watermark_blocks
                or not manager.can_allocate_slots(request, 0, **remote)
            ):
                return None
            manager.allocate_slots(request, 0, **remote)
            self._sync_prefix_cache_allocation_state(request)
            frontiers[request.id] = int(request.num_prefill_tokens) - 1
            receiving.add(request.id)
            return int(self._allocation_map[request.id])
        if num_computed_tokens is None:
            frontier, scheduled_tokens = int(request.num_prefill_tokens) - 1, 1
        else:
            frontier, scheduled_tokens = num_computed_tokens, 0
        frontiers[request.id] = frontier
        receiving.add(request.id)
        if not self._can_allocate_request(request, scheduled_tokens):
            del frontiers[request.id]
            receiving.remove(request.id)
            return None
        self._allocate_request(request, scheduled_tokens)
        return int(self._allocation_map[request.id])

    def mark_kv_transfer_target_ready(self, request: Request) -> None:
        """Move a reserved request from receiving to D-ready exactly once."""
        if request.id not in self._kv_transfer_receiving_request_ids:
            raise RuntimeError(
                f"Request {request.id} has no receiving NIXL reservation"
            )
        if request.id not in self._allocation_map:
            raise RuntimeError(
                f"Request {request.id} lost its DECODE reservation before readiness"
            )
        self._kv_transfer_receiving_request_ids.remove(request.id)
        self._kv_transfer_ready_request_ids.add(request.id)

    def validate_kv_transfer_target_completion(
        self, request: Request, expected_reserved_blocks: int
    ) -> None:
        """Preflight one receiving D reservation without changing its state."""
        if request.id not in self._kv_transfer_receiving_request_ids:
            raise RuntimeError(
                f"Request {request.id} has no receiving NIXL reservation"
            )
        if request.id not in self._allocation_map:
            raise RuntimeError(
                f"Request {request.id} lost its DECODE reservation before completion"
            )
        actual_reserved_blocks = int(self._allocation_map[request.id])
        if actual_reserved_blocks != expected_reserved_blocks:
            raise RuntimeError(
                f"Request {request.id} DECODE reservation changed from "
                f"{expected_reserved_blocks} to {actual_reserved_blocks} blocks"
            )
        self._check_request_fits_max_model_len(request)
        self._check_request_fits_kv_pool(request)

    def consume_kv_transfer_target_ready(self, request: Request) -> None:
        """Consume D-ready ownership when the request enters its selected lane."""
        if request.id not in self._kv_transfer_ready_request_ids:
            raise RuntimeError(f"Request {request.id} is not D-ready")
        self._kv_transfer_ready_request_ids.remove(request.id)

    def abort_kv_transfer_target_reservation(self, request: Request) -> None:
        """Roll back a reservation if structural payload construction fails."""
        if request.id not in self._kv_transfer_receiving_request_ids:
            raise RuntimeError(
                f"Request {request.id} has no receiving reservation to abort"
            )
        self._kv_transfer_receiving_request_ids.remove(request.id)
        del self._scheduled_num_computed_tokens_by_request[request.id]
        self._free_request_resources_by_id(request.id)

    def _find_request_by_id(self, request_id: int) -> Optional[Request]:
        request_groups = [
            getattr(self, "_running_requests", []),
            getattr(self, "_request_queue", []),
            getattr(self, "_preempted_requests", []),
            getattr(self, "_waiting_requests", []),
        ]
        for requests in request_groups:
            for request in requests:
                if request.id == request_id:
                    return request
        return None

    def _free_request_resources(self, request: Request) -> None:
        self._forget_kv_block_table_row(request.id)
        self._get_monolithic_pp_mtp_near_full_prefill_request_ids().discard(
            request.id
        )
        self._get_monolithic_pp_mtp_single_output_wait_request_ids().discard(
            request.id
        )
        self._get_monolithic_pp_mtp_fractional_output_wait_counts().pop(
            request.id,
            None,
        )
        self._get_monolithic_pp_mtp_output_wait_remaining_iters().pop(
            request.id,
            None,
        )
        self._get_monolithic_pp_mtp_output_wait_request_ids().discard(request.id)
        self._get_monolithic_pp_waiting_admission_delay_iters().pop(
            request.id,
            None,
        )
        if self._kv_cache_manager_owns_allocation():
            assert self._kv_cache_manager is not None
            self._kv_cache_manager.free(request)
            self._allocation_map.pop(request.id, None)
            self._sync_prefix_cache_allocation_state()
            gdn_slot_manager = self._gdn_state_slot_manager
            if gdn_slot_manager is not None:
                gdn_slot_manager.release(request.id)
            return
        self.free(request.id)
        gdn_slot_manager = self._gdn_state_slot_manager
        if gdn_slot_manager is not None:
            gdn_slot_manager.release(request.id)

    def _free_request_resources_by_id(self, request_id: int) -> None:
        self._forget_kv_block_table_row(request_id)
        request = self._find_request_by_id(request_id)
        if request is not None:
            self._free_request_resources(request)
            return
        if self._kv_cache_manager_owns_allocation():
            self._kv_cache_manager.free_request_id(request_id)
            self._allocation_map.pop(request_id, None)
            self._sync_prefix_cache_allocation_state()
        else:
            self.free(request_id)
        # Completion/cancellation callbacks may arrive after the request has
        # left every scheduler queue.  Release an orphaned ownership token as
        # part of the same idempotent cleanup boundary so a slot cannot leak.
        gdn_slot_manager = self._gdn_state_slot_manager
        if gdn_slot_manager is not None:
            gdn_slot_manager.release(request_id)

    def _get_explicit_scheduler_num_computed_tokens(
        self, request: Request
    ) -> Optional[int]:
        scheduled_frontier = getattr(
            self, "_scheduled_num_computed_tokens_by_request", {}
        ).get(request.id)
        if scheduled_frontier is None:
            return None
        return int(scheduled_frontier)

    def _get_scheduler_num_computed_tokens(self, request: Request) -> int:
        """Return the scheduler-visible computed frontier for a request."""
        scheduled_frontier = self._get_explicit_scheduler_num_computed_tokens(request)
        if scheduled_frontier is not None:
            return scheduled_frontier

        return self._get_settled_kv_progress(request)

    def _advance_scheduler_num_computed_tokens(
        self, request: Request, num_scheduled_tokens: int
    ) -> None:
        if num_scheduled_tokens < 0:
            raise ValueError(
                f"num_scheduled_tokens must be >= 0, got {num_scheduled_tokens}"
            )
        self._scheduled_num_computed_tokens_by_request[request.id] = (
            self._get_scheduler_num_computed_tokens(request) + int(num_scheduled_tokens)
        )

    def _get_kv_accounted_processed_tokens(self, request: Request) -> int:
        """Return processed tokens used for KV block accounting.

        In MONOLITHIC mode we intentionally count the first generated token at
        prefill boundary for request-level progression parity. However, vLLM's
        KV block growth does not advance at that boundary; it advances when the
        first decode scheduling step is executed. To align block semantics, KV
        accounting excludes that boundary token.
        """
        if request.is_recomputing:
            # Blocks follow the recompute frontier, not the logical length.
            return self._get_scheduler_num_computed_tokens(request)
        explicit_scheduler_frontier = self._get_explicit_scheduler_num_computed_tokens(
            request
        )
        if getattr(self, "_cluster_type", None) != ClusterType.MONOLITHIC:
            if explicit_scheduler_frontier is not None:
                return explicit_scheduler_frontier
            return int(request.num_processed_tokens)
        if not getattr(request, "is_prefill_complete", False):
            if explicit_scheduler_frontier is not None:
                return explicit_scheduler_frontier
            return int(request.num_processed_tokens)
        processed_tokens = int(request.num_processed_tokens)
        inflight_verify_tokens = 1
        if (
            getattr(request, "spec_decode_enabled", False)
            and getattr(request, "spec_method_uses_lookahead_slots", False)
        ):
            inflight_verify_tokens = max(
                1, int(getattr(request, "spec_current_verify_tokens", 1))
            )
        decode_boundary_adjusted_tokens = max(
            int(request.num_prefill_tokens), processed_tokens - inflight_verify_tokens
        )
        if explicit_scheduler_frontier is None:
            return decode_boundary_adjusted_tokens
        return max(explicit_scheduler_frontier, decode_boundary_adjusted_tokens)

    def _is_short_first_mtp_step(self, request: Request, computed_tokens: int) -> bool:
        """Whether a target-embedded MTP decode step from computed_tokens
        schedules one token short of its verify width.

        That is a MONOLITHIC request's first decode step.
        """
        return (
            getattr(self, "_cluster_type", None) == ClusterType.MONOLITHIC
            and int(getattr(request, "num_processed_decode_tokens", 0)) == 1
            and computed_tokens <= int(request.num_prefill_tokens)
        )

    def _get_request_next_num_tokens(self, request: Request) -> int:
        assert not request.completed

        computed_tokens = self._get_scheduler_num_computed_tokens(request)
        cluster_type = getattr(self, "_cluster_type", None)

        if request.is_recomputing:
            # vLLM schedules num_tokens - num_computed_tokens and excludes drafts.
            return int(request.num_processed_tokens) - computed_tokens

        if request.is_prefill_complete:
            if getattr(request, "spec_decode_enabled", False):
                if getattr(
                    request, "spec_method_is_target_embedded_mtp", False
                ) and self._is_short_first_mtp_step(request, computed_tokens):
                    planned_drafts = int(
                        getattr(request, "spec_next_planned_draft_tokens", 0)
                    )
                    return max(planned_drafts, 1)
                return 1 + int(getattr(request, "spec_next_planned_draft_tokens", 0))
            if cluster_type == ClusterType.MONOLITHIC:
                # In MONOLITHIC mode, request.num_processed_tokens includes the
                # post-prefill decode bonus. A new decode step is schedulable
                # only when request-side progress has advanced beyond the
                # scheduler-visible frontier, mirroring vLLM's
                # num_tokens_with_spec/num_computed_tokens gating under PP.
                return max(int(request.num_processed_tokens) - computed_tokens, 0)
            return 1

        prefill_target = (
            request.prefill_compute_target if cluster_type == ClusterType.PREFILL
            else request.num_prefill_tokens
        )
        remaining_prefill_tokens = int(prefill_target) - computed_tokens
        return max(remaining_prefill_tokens, 0)

    def _get_num_tokens_for_kv_reservation(
        self, request: Request, scheduled_tokens: int
    ) -> int:
        reserved_tokens = int(scheduled_tokens)
        if reserved_tokens == 0 and request.id in self._kv_transfer_receiving_request_ids:
            return 0
        if reserved_tokens <= 0:
            raise ValueError(
                f"scheduled_tokens must be > 0, got={scheduled_tokens}"
            )
        if not request.is_decoding:
            return reserved_tokens
        if not getattr(request, "spec_decode_enabled", False):
            return reserved_tokens
        if getattr(request, "spec_method_uses_lookahead_slots", False):
            return reserved_tokens
        # ngram/medusa path: no lookahead slot reservation in Phase 1.
        # Strategy A keeps allocation simple and lets future decode iterations
        # amortize accepted-token KV growth without immediate draft-slot reserves.
        return 1

    def _get_initial_allocation_num_blocks(
        self, request: Request, reserved_tokens: int
    ) -> int:
        """Return the block count used to check and commit a first allocation."""
        kv_accounted_tokens = self._get_kv_accounted_processed_tokens(request)
        total_tokens = min(
            kv_accounted_tokens + reserved_tokens, self._max_model_len
        )
        return ceil(total_tokens / self._config.block_size)

    def _can_allocate_request(
        self,
        request: Request,
        num_new_tokens: int = 1,
        new_computed_blocks=None,
        *,
        scheduler_num_computed_tokens: Optional[int] = None,
    ) -> bool:
        """
        Check if memory can be allocated for a request.

        For new requests: check if prefill blocks can be allocated.
        For running requests: check if at least one block is available.

        Args:
            request: The request to check allocation for
            num_new_tokens: Number of new tokens to allocate (used for decode)

        Returns:
            bool: True if allocation is possible
        """
        gdn_slot_manager = self._gdn_state_slot_manager
        if (
            gdn_slot_manager is not None
            and request.id not in self._allocation_map
            and not gdn_slot_manager.has_slot(request.id)
            and not gdn_slot_manager.has_available_slot
        ):
            return False
        if self._is_grouped_kv_allocation():
            assert self._kv_cache_manager is not None
            if new_computed_blocks:
                raise ValueError(
                    "grouped cache allocation does not accept computed prefix blocks"
                )
            if (
                not self._uses_output_placeholders
                and self._is_request_active_in_batch(request)
            ):
                return False
            has_allocation = self._kv_cache_manager.has_grouped_allocation(request.id)
            frontier = (
                self._get_scheduler_num_computed_tokens(request)
                if scheduler_num_computed_tokens is None
                else int(scheduler_num_computed_tokens)
            )
            if has_allocation:
                # vLLM retires window pages from num_computed_tokens. A request
                # received over NIXL counts its whole prompt while D recomputes
                # the last prompt token from frontier N-1, so retirement must
                # not pass that frontier.
                self._kv_cache_manager.reclaim_skipped_blocks(
                    request,
                    settled_num_computed_tokens=min(
                        self._get_settled_kv_progress(request), frontier
                    ),
                )
                self._sync_prefix_cache_allocation_state(request)
            if not has_allocation:
                admission_blocks = self._get_grouped_admission_blocks(request)
                admission_fits = (
                    self._get_available_kv_blocks() - admission_blocks
                    >= self._watermark_blocks
                )
                return admission_fits and self._kv_cache_manager.can_allocate_slots(
                    request,
                    num_new_tokens,
                    scheduler_num_computed_tokens=frontier,
                )
            return self._kv_cache_manager.can_allocate_slots(
                request,
                num_new_tokens,
                scheduler_num_computed_tokens=frontier,
            )
        if self._is_prefix_caching_enabled():
            assert self._kv_cache_manager is not None
            return self._kv_cache_manager.can_allocate_slots(
                request,
                num_new_tokens,
                new_computed_blocks=new_computed_blocks,
                scheduler_num_computed_tokens=(
                    self._get_scheduler_num_computed_tokens(request)
                    if scheduler_num_computed_tokens is None
                    else scheduler_num_computed_tokens
                ),
            )

        reserved_tokens = self._get_num_tokens_for_kv_reservation(
            request, num_new_tokens
        )
        if request.id not in self._allocation_map:
            # New request - estimate blocks from current token frontier
            # (already processed + newly scheduled in this iteration), then
            # clamp by max_model_len to keep allocation semantics consistent
            # with chunked prefill scheduling.
            num_required_blocks = self._get_initial_allocation_num_blocks(
                request, reserved_tokens
            )
            available_blocks = (
                self._config.num_blocks
                - self._num_allocated_blocks
                - num_required_blocks
            )
            return available_blocks >= self._watermark_blocks

        # Running request - check if we need additional blocks for decode
        num_tokens_reserved = self._allocation_map[request.id] * self._config.block_size
        kv_accounted_tokens = self._get_kv_accounted_processed_tokens(request)
        num_tokens_required = max(
            0, kv_accounted_tokens + reserved_tokens - num_tokens_reserved
        )

        if num_tokens_required <= 0:
            return True

        # Need additional blocks
        num_additional_blocks = ceil(num_tokens_required / self._config.block_size)
        return self.can_allocate(num_additional_blocks)

    def _allocate_request(
        self,
        request: Request,
        num_new_tokens: int = 1,
        new_computed_blocks=None,
        prefix_cache_admission: Optional[PrefixCacheAdmission] = None,
        *,
        scheduler_num_computed_tokens: Optional[int] = None,
    ) -> Optional[KVCacheAllocationResult]:
        """
        Allocate memory blocks for a request.

        For new requests: allocate blocks for prefill tokens + first decode token.
        For running requests: allocate additional blocks if needed.

        Args:
            request: The request to allocate for
            num_new_tokens: Number of new tokens being processed
        """
        read_reservation = (
            num_new_tokens == 0 and self._is_grouped_kv_allocation()
            and request.id in self._kv_transfer_receiving_request_ids
        )
        if type(num_new_tokens) is not int or (num_new_tokens <= 0 and not read_reservation):
            raise ValueError(
                "num_new_tokens must be a positive integer, "
                f"got {num_new_tokens!r}"
            )
        logger = get_cluster_logger(
            __name__, self._cluster_type.name if self._cluster_type else None
        )
        if self._is_grouped_kv_allocation():
            assert self._kv_cache_manager is not None
            if new_computed_blocks or prefix_cache_admission is not None:
                raise ValueError(
                    "grouped cache allocation does not accept prefix-cache inputs"
                )
            if (
                not self._uses_output_placeholders
                and self._is_request_active_in_batch(request)
            ):
                raise RuntimeError(
                    "grouped cache allocation allows one in-flight batch per PP1 "
                    "lane without output placeholders"
                )
            frontier = (
                self._get_scheduler_num_computed_tokens(request)
                if scheduler_num_computed_tokens is None
                else int(scheduler_num_computed_tokens)
            )
            allocation = self._kv_cache_manager.allocate_slots(
                request,
                num_new_tokens,
                scheduler_num_computed_tokens=frontier,
            )
            if allocation is None:
                raise ValueError(
                    f"Failed to allocate grouped KV blocks for request {request.id}"
                )
            self._sync_prefix_cache_allocation_state(request)
            # Native skips the zeroing of blocks a NIXL READ fills.
            zero_required_block_ids = (
                () if read_reservation else allocation.zero_required_block_ids
            )
            if zero_required_block_ids:
                # Match the native manager drain: retain assignments even if
                # later preempted, in group order, without ID deduplication.
                for group_id, block_ids in allocation.group_new_block_ids:
                    self._pending_cache_zero_block_ids.setdefault(group_id, []).extend(block_ids)
            self._emit_schedule_decision_event(
                event="grouped_cache_allocation",
                decision_result=None,
                request_id=request.id,
                token_budget=int(self._current_iteration_token_budget),
                num_tokens=int(num_new_tokens),
                available_blocks=self._get_available_kv_blocks(),
                extra_fields={
                    "grouped_cache_schema_version": 1,
                    "replica_id": self._replica_id,
                    "replica_local_id": self._replica_local_id,
                    "group_new_block_ids": {
                        group_id: [int(block_id) for block_id in block_ids]
                        for group_id, block_ids in allocation.group_new_block_ids
                    },
                    "zero_required_block_ids": [
                        int(block_id) for block_id in zero_required_block_ids
                    ],
                    **({"evidence_kind": "source_structural_state",
                        "grouped_cache_state": self._get_grouped_cache_state(request)}
                       if schedule_decision_logging_enabled() else {}),
                },
            )
            return allocation
        if self._is_prefix_caching_enabled():
            assert self._kv_cache_manager is not None
            computed_blocks = list(new_computed_blocks or [])
            if prefix_cache_admission is not None:
                expected_blocks = prefix_cache_admission.effective_hit_blocks
                if len(computed_blocks) != len(expected_blocks) or any(
                    actual is not expected
                    for actual, expected in zip(computed_blocks, expected_blocks)
                ):
                    raise ValueError(
                        "Committed Prefix cache admission blocks differ from "
                        "the allocation input."
                    )
                if int(num_new_tokens) != int(prefix_cache_admission.num_new_tokens):
                    raise ValueError(
                        "Committed Prefix cache admission token count differs "
                        "from the allocation input."
                    )
            allocation = self._kv_cache_manager.allocate_slots(
                request,
                num_new_tokens,
                new_computed_blocks=computed_blocks,
                scheduler_num_computed_tokens=(
                    self._get_scheduler_num_computed_tokens(request)
                    if scheduler_num_computed_tokens is None
                    else scheduler_num_computed_tokens
                ),
            )
            if allocation is None:
                raise ValueError(
                    f"Failed to allocate prefix-cache-managed KV blocks for request {request.id}"
                )
            self._sync_prefix_cache_allocation_state(request)
            self._emit_prefix_cache_identity_events(
                request=request,
                num_new_tokens=num_new_tokens,
                allocation=allocation,
                admission=prefix_cache_admission,
            )
            return allocation

        reserved_tokens = self._get_num_tokens_for_kv_reservation(
            request, num_new_tokens
        )

        if request.id not in self._allocation_map:
            # Commit the exact block count used by the allocation preflight.
            # This includes a transferred token frontier for a first
            # DECODE_ATTN allocation after the PREFILL handoff.
            num_required_blocks = self._get_initial_allocation_num_blocks(
                request, reserved_tokens
            )
            self.allocate(request.id, num_required_blocks)
            gdn_slot_manager = self._gdn_state_slot_manager
            if gdn_slot_manager is not None:
                try:
                    gdn_slot_manager.allocate(request.id)
                except Exception:
                    # KV and state ownership must commit atomically from the
                    # scheduler's perspective.  Roll back the KV allocation
                    # before exposing the slot failure to admission.
                    self.free(request.id)
                    raise
            logger.debug(
                f"[VLLMv1Engine] Allocated {num_required_blocks} blocks for request {request.id} "
                f"(scheduled_tokens={num_new_tokens}, reserved_tokens={reserved_tokens})"
            )
            return None

        # Running request - check if additional blocks needed
        gdn_slot_manager = self._gdn_state_slot_manager
        if gdn_slot_manager is not None:
            if not gdn_slot_manager.has_slot(request.id):
                raise RuntimeError(
                    f"GDN state slot missing for admitted request {request.id}"
                )
            gdn_slot_manager.resume(request.id)
        num_tokens_reserved = self._allocation_map[request.id] * self._config.block_size
        kv_accounted_tokens = self._get_kv_accounted_processed_tokens(request)
        num_tokens_required = max(
            0, kv_accounted_tokens + reserved_tokens - num_tokens_reserved
        )

        if num_tokens_required <= 0:
            return None

        # Allocate additional blocks
        num_additional_blocks = ceil(num_tokens_required / self._config.block_size)
        self.allocate(request.id, num_additional_blocks)
        return None

    def _select_preemption_victim(self) -> Request:
        """
        Select the running request to preempt based on scheduling policy.

        FCFS policy: Preempt the most recently added request (queue tail).
        Priority policy: Preempt the request with lowest priority
                        (highest priority value, then latest arrival).

        As in vLLM v1 (0.10.2 ``Scheduler.schedule``), every running request
        is a candidate, including the one whose allocation failed.

        Returns:
            Request: The victim request
        """
        logger = get_cluster_logger(
            __name__, self._cluster_type.name if self._cluster_type else None
        )

        if self._scheduling_policy == "priority":
            # Priority policy: preempt the request that comes last in priority order.
            victim = max(self._running_requests, key=priority_policy_key)

            # Flow validation: log victim selection
            logger.info(
                f"[VICTIM_SELECTION] policy=PRIORITY, "
                f"victim={victim.id}, "
                f"priority={victim.priority}, "
                f"reason=highest_priority_value"
            )
            return victim

        # FCFS policy: preempt most recently added (queue tail)
        victim = self._running_requests[-1]

        # Flow validation: log victim selection
        logger.info(
            f"[VICTIM_SELECTION] policy=FCFS, "
            f"victim={victim.id}, "
            f"position=tail, "
            f"reason=last_in_running_queue"
        )
        return victim

    def _preempt_request(
        self, victim: Request, preempted_requests: List[Request]
    ) -> None:
        """
        Preempt a request - free its resources and move to waiting queue.

        Args:
            victim: The request to preempt
            preempted_requests: List to track preempted requests for this iteration
        """
        logger = get_cluster_logger(
            __name__, self._cluster_type.name if self._cluster_type else None
        )

        # GDN state cannot be dropped and restored by the simulator. Reject
        # before touching request counters, allocations, or queue membership.
        validate_gdn_runtime_support(
            self._replica_config.model_config,
            preemption_requires_state_drop=True,
        )

        # Capture state before modification
        num_computed_tokens_before = self._get_scheduler_num_computed_tokens(victim)
        freed_blocks = self._allocation_map.get(victim.id, 0)
        running_count_before = len(self._running_requests)
        queue_position_before = (
            self._running_requests.index(victim)
            if victim in self._running_requests
            else -1
        )

        # Record preemption statistics in the request entity
        # This must be done BEFORE resetting num_processed_tokens
        victim.record_preemption(self._cluster_type, num_computed_tokens_before)
        victim.advance_runtime_epoch()

        # Remove from running requests
        if victim in self._running_requests:
            self._running_requests.remove(victim)
        # Read before the pop below clears the active mark. MONOLITHIC and
        # unified DECODE apply the sample of the step still in flight.
        step_in_flight = (
            self._cluster_type in (ClusterType.MONOLITHIC, ClusterType.DECODE)
            and self._is_request_active_in_batch(victim)
        )
        # A batch still in flight no longer executes for the victim: its later
        # stages drop it as stale. Its membership ends here, so the release at
        # that batch's end, or a batch dropped whole, cannot leave it marked.
        self._get_active_batch_request_counts().pop(victim.id, None)

        # Free allocated blocks
        if victim.id in self._allocation_map:
            self._free_request_resources(victim)
        self._scheduled_num_computed_tokens_by_request.pop(victim.id, None)
        preempted_requests.append(victim)

        # A finished victim is held in running only until its sampled token
        # reaches the scheduler (MONOLITHIC with deep PP). vLLM retires it when
        # that output arrives, even after preempting it, so it never waits.
        pending_release_iters = self._get_monolithic_pp_pending_terminal_release_iters()
        if victim.id in pending_release_iters:
            del pending_release_iters[victim.id]
            self._monolithic_pp_waiting_sensitive_release_extensions.discard(victim.id)
            return

        # A MONOLITHIC victim past prefill recomputes its prompt and kept
        # output as in vLLM. DECODE and DECODE_ATTN victims still resume with
        # one token because the predictor cannot price a recompute on those roles.
        # The signature is captured here, before the waiting-queue entry
        # advances the execution epoch.
        victim.on_preempted(
            recompute=self._cluster_type == ClusterType.MONOLITHIC,
            scheduler_num_computed_tokens=(
                num_computed_tokens_before if step_in_flight else None
            ),
        )

        # Record re-entry to waiting queue for waiting time tracking after the
        # lifecycle decision above and before adding the request to the queue.
        victim.on_enter_waiting_queue(self._current_schedule_time, self._cluster_type)

        # Add to front of appropriate waiting queue (prepend)
        # DECODE and DECODE_ATTN clusters use _waiting_requests, others use _request_queue
        if self._cluster_type in [ClusterType.DECODE, ClusterType.DECODE_ATTN]:
            self._waiting_requests.insert(0, victim)
        else:
            self._request_queue.insert(0, victim)

        logger.info(
            f"[VLLMv1Engine] Preempted request {victim.id} "
            f"(policy={self._scheduling_policy}), "
            f"running_reqs={len(self._running_requests)}"
        )

        # Flow validation: log preemption event
        logger.info(
            f"[PREEMPTION] req={victim.id} preempted, "
            f"policy={self._scheduling_policy}, "
            f"freed_blocks={freed_blocks}"
        )
        available_blocks_preempt = self._get_available_kv_blocks()
        self._emit_schedule_decision_event(
            event="decision",
            decision_result="PREEMPTED",
            request_id=victim.id,
            token_budget=self._current_iteration_token_budget,
            available_blocks=available_blocks_preempt,
            num_tokens=0,
        )

        # Flow validation: log detailed preemption info
        victim_selection_reason = (
            "lowest_priority"
            if self._scheduling_policy == "priority"
            else "tail_of_running_queue"
        )
        logger.info(
            f"[PREEMPTION_DETAIL] req={victim.id}, "
            f"num_computed_tokens_before={num_computed_tokens_before}, "
            f"freed_blocks={freed_blocks}, "
            f"policy={self._scheduling_policy}, "
            f"victim_selection_reason={victim_selection_reason}, "
            f"queue_position_before={queue_position_before}, "
            f"running_count_before={running_count_before}, "
            f"running_count_after={len(self._running_requests)}"
        )

    def _try_allocate_with_preemption(
        self,
        request: Request,
        num_new_tokens: int,
        preempted_requests: List[Request],
        *,
        scheduler_num_computed_tokens: Optional[int] = None,
    ) -> bool:
        """
        Try to allocate memory for a running request, preempting running
        requests if necessary.

        This implements the core preemption loop from vLLM v1 scheduler: each
        failed allocation preempts one victim and retries. When the victim is
        the request itself, it stops being scheduled.

        Args:
            request: The running request to allocate for
            num_new_tokens: Number of new tokens to process
            preempted_requests: List to track preempted requests

        Returns:
            bool: True if allocation succeeded (possibly after preemption),
                False if preemption is disabled or the request preempted itself
        """
        logger = get_cluster_logger(
            __name__, self._cluster_type.name if self._cluster_type else None
        )

        while True:
            if scheduler_num_computed_tokens is None:
                can_allocate = self._can_allocate_request(request, num_new_tokens)
            else:
                can_allocate = self._can_allocate_request(
                    request,
                    num_new_tokens,
                    scheduler_num_computed_tokens=scheduler_num_computed_tokens,
                )
            if can_allocate:
                if scheduler_num_computed_tokens is None:
                    self._allocate_request(request, num_new_tokens)
                else:
                    self._allocate_request(
                        request,
                        num_new_tokens,
                        scheduler_num_computed_tokens=scheduler_num_computed_tokens,
                    )
                return True

            if not self._enable_preemption:
                return False

            # Flow validation: log memory pressure
            available_blocks = self._get_available_kv_blocks()
            logger.info(
                f"[MEMORY_PRESSURE] trigger=allocation_failed, "
                f"requesting_req={request.id}, "
                f"requested_tokens={num_new_tokens}, "
                f"available_blocks={available_blocks}, "
                f"running_queue_size={len(self._running_requests)}"
            )

            # The request is still running, so a victim always exists.
            victim = self._select_preemption_victim()
            self._preempt_request(victim, preempted_requests)
            if victim is request:
                return False

    def _rollback_current_iteration_preempted_requests(
        self,
        *,
        scheduled_requests: List[Request],
        scheduled_num_tokens: List[int],
        newly_preempted_requests: List[Request],
        token_budget: int,
    ) -> int:
        if not newly_preempted_requests:
            return token_budget

        logger = get_cluster_logger(
            __name__, self._cluster_type.name if self._cluster_type else None
        )
        preempted_request_ids = {
            int(request.id) for request in newly_preempted_requests
        }
        if not preempted_request_ids:
            return token_budget

        kept_requests: List[Request] = []
        kept_num_tokens: List[int] = []
        refunded_tokens = 0

        for scheduled_request, scheduled_tokens in zip(
            scheduled_requests, scheduled_num_tokens
        ):
            if int(scheduled_request.id) in preempted_request_ids:
                refunded_tokens += int(scheduled_tokens)
                logger.info(
                    "[RUNNING-SCHEDULE-ROLLBACK] req=%s removed from current iteration "
                    "after same-iteration preemption, refunded_tokens=%s",
                    scheduled_request.id,
                    scheduled_tokens,
                )
                continue
            kept_requests.append(scheduled_request)
            kept_num_tokens.append(int(scheduled_tokens))

        if refunded_tokens == 0:
            return token_budget

        scheduled_requests[:] = kept_requests
        scheduled_num_tokens[:] = kept_num_tokens
        token_budget += refunded_tokens
        self._current_iteration_token_budget = token_budget
        return token_budget

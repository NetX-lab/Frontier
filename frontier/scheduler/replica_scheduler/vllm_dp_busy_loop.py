"""vLLM DPEngineCoreProc's DP busy loop."""

import math
from typing import List, Optional

from frontier.config import global_vars
from frontier.config.vllm_versions import get_vllm_simulator_spec, registered_variant
from frontier.entities.batch import Batch, DummyForwardBatch

#: Finish check of each ``dp_finish_check`` variant: the busy-loop iterations of
#: a wave between two DP finish-sync all-reduces, and whether the wave's first
#: iteration also ends in one (vLLM's `_has_global_unfinished_reqs`).
DP_FINISH_CHECKS = {
    "every_32_steps": (32, False),
    # Step image config/parallel.py:162 and v1/engine/core.py:2405-2415.
    "first_step_then_every_16_steps": (16, True),
}


class VllmDPBusyLoop:
    """The DP wave, its finish check, and dummy iterations."""

    def _init_dp_busy_loop(self) -> None:
        # vLLM's DPEngineCoreProc: after a step that executed no batch, an
        # attention-DP engine of a MoE model runs a dummy forward on every
        # pipeline stage while its DP wave runs (`run_busy_loop`), so the other
        # engines' MoE layers always find a partner.
        self._runs_dp_dummy_passes = (
            self._has_engine_batch_queue
            and self._replica_is_moe
            and self._replica_config.attn_dp > 1
        )
        self._initialize_dp_dispatch()
        self._dummy_pass_due = False
        self._dummy_forwards_in_flight = 0
        self._dummy_pass_start: Optional[float] = None
        spec = getattr(self, "_vllm_spec", None)
        if spec is None:
            config = getattr(self, "_config", None)
            spec = getattr(config, "_vllm_spec", None)
        dp_finish_check = (
            spec.variant("dp_finish_check")
            if spec is not None
            else global_vars.get_vllm_variant("dp_finish_check")
        )
        self._dp_sync_interval, self._dp_sync_first_step = registered_variant(
            "dp_finish_check",
            dp_finish_check,
            DP_FINISH_CHECKS,
        )
        # Such an engine counts the busy-loop iterations of its DP wave, each
        # running one forward, a batch or a dummy forward. After every
        # `_dp_sync_interval`-th, and after the first where the simulated vLLM
        # version checks there, its host waits in an all-reduce over the DP
        # group, which ends the wave once no engine has unfinished requests.
        # A batch that ends during the wait keeps its output, and its queue
        # slot, until a later iteration pops it and applies the output.
        self._dp_wave_running = False
        self._dp_wave_steps = 0
        self._iteration_open = False
        self._waits_at_dp_sync = False
        self._unfinished_at_dp_sync = False
        self._dp_sync_released_lane_ids: List[int] = []
        self._popped_output_events: List = []
        self._iteration_running_limit = math.inf
        # End of the engine loop's latest iteration: a schedule call that formed
        # a batch, a batch output, or a dummy forward. None before the first.
        # Only the batch-queue roles run vLLM's engine loop.
        self._last_iteration_end: Optional[float] = None

    def _run_dp_iterations(self, time: float) -> List[Batch]:
        """Run DPEngineCoreProc's busy-loop iterations from `time` until the host waits.

        Each iteration schedules at most one batch. It returns at once while
        the batch queue has room and its oldest batch is in flight; otherwise
        it pops the oldest batch, waiting for it if it has not ended, and runs
        a dummy forward if it scheduled nothing (`run_busy_loop`). An
        iteration that waited or ran a dummy forward ends when the engine's
        next pass starts.
        """
        if self._dummy_pass_due:
            self._dummy_pass_due = False
            return self._issue_dummy_pass(time)
        if self._iteration_open:
            self._iteration_open = False
            if self._end_iteration():
                return []
        if not self._dp_wave_running and self.has_unfinished_requests:
            # An engine that receives a request starts a wave on every engine.
            for lane in self._dp_group():
                lane._dp_wave_running = True
        batches: List[Batch] = []
        while True:
            queued = len(self._engine_batch_queue)
            formed = self._schedule_iteration(time)
            batches.extend(formed)
            issued = len(self._engine_batch_queue) > queued
            if self._engine_step_needs_pop(issued, bool(formed)) and not self._take_oldest_output(time):
                self._dummy_pass_due = not formed
                self._iteration_open = True
                return batches
            if not formed:
                if not self._dp_wave_running and self._engine_batch_queue:
                    continue  # Drain queued outputs even after the wave's finish check.
                if self._dp_wave_running and not self._suspends_at_zero_time(time):
                    return batches + self._issue_dummy_pass(time)
                return batches
            if self._end_iteration():
                self._clear_followup_polls()
                return batches
            if self._nixl_reads_reported:
                # The transfer end makes its request runnable before the next iteration.
                return batches

    def _schedule_iteration(self, time: float) -> List[Batch]:
        """Schedule call of one busy-loop iteration: at most one batch."""
        self._iteration_running_limit = self._num_running_batches + 1
        batches = self._start_iterations(super().on_schedule(time), time)
        self._iteration_running_limit = math.inf
        self._queue_batch_outputs(batches, time, zero_output=not batches)
        for batch in batches:
            self._record_forward_issue(batch.forward_index, time)
        return batches

    def _end_iteration(self) -> bool:
        """Count one ended busy-loop iteration; return whether the host then waits at the DP sync."""
        unfinished_snapshot = self._take_dummy_unfinished_snapshot()
        self._dp_wave_steps += 1
        if not (
            self._dp_sync_first_step and self._dp_wave_steps == 1
            or self._dp_wave_steps % self._dp_sync_interval == 0
        ):
            return False
        self._waits_at_dp_sync = True
        self._unfinished_at_dp_sync = (
            self.has_unfinished_requests if unfinished_snapshot is None else unfinished_snapshot
        )
        group = self._dp_group()
        if all(lane._waits_at_dp_sync for lane in group):
            # The all-reduce returns once the last engine joins it, and it ends
            # the wave when no engine joined with unfinished requests.
            wave_continues = any(lane._unfinished_at_dp_sync for lane in group)
            for lane in group:
                lane._waits_at_dp_sync = False
                if not wave_continues:
                    lane._dp_wave_running = False
                    lane._dp_wave_steps = 0
            self._dp_sync_released_lane_ids = [
                lane._replica_local_id for lane in group if lane is not self
            ]
        return self._waits_at_dp_sync

    def consume_dp_sync_release(self) -> List[int]:
        """Lanes whose host this engine's latest pass released from the DP sync."""
        released, self._dp_sync_released_lane_ids = self._dp_sync_released_lane_ids, []
        return released

    def _dp_group(self) -> List["VLLMv1EngineReplicaScheduler"]:
        return [
            self._cluster_scheduler.get_replica_scheduler(self._replica_id, lane_id)
            for lane_id in range(self._replica_config.attn_dp)
        ]

    def _start_iterations(self, batches: List[Batch], time: float) -> List[Batch]:
        """Give each batch the engine's idle time before the iteration that forms it.

        Each batch is one loop iteration of vLLM's engine, so a second batch of
        the same call follows the first with no idle time. An engine's first
        batch follows no iteration.
        """
        for batch in batches:
            batch.engine_idle_time = (
                math.inf if self._last_iteration_end is None else time - self._last_iteration_end
            )
            self._last_iteration_end = time
        return batches

    def _clear_followup_polls(self) -> None:
        # No iteration runs while the engine waits; the output or the dummy
        # forward that ends the wait starts the next one.
        self._monolithic_pp_terminal_release_followup_poll_pending = False
        self._monolithic_pp_mtp_output_wait_followup_poll_pending = False

    @property
    def has_unfinished_requests(self) -> bool:
        """vLLM's `Scheduler.has_unfinished_requests`: a waiting or running request.

        A request whose NIXL READ is pending waits as `WAITING_FOR_REMOTE_KVS`.
        """
        return (
            bool(self._running_requests)
            or any(self._waiting_queues())
            or self._has_nixl_reads
        )

    @property
    def engine_loop_idle(self) -> bool:
        """Whether the engine waits for work: nothing in flight and no DP sync to finish."""
        return (
            not self._in_flight_batch_ids
            and not self._dummy_forwards_in_flight
            and not self._waits_at_dp_sync
            and self._host_returns_at is None
        )

    def _issue_dummy_pass(self, time: float) -> List[Batch]:
        """Start one dummy forward on every pipeline stage at once.

        `execute_dummy_batch` is one RPC to every worker of the engine. Each
        stage runs its part once its earlier work ends, with no PP transfer
        between parts, and the engine waits for every part unless the host
        releases the pass (`DataParallelDispatchBarrier`).

        Synthetic passes do not execute ordinary output connector steps.
        """
        empty_batch_queue = not self._in_flight_batch_ids
        dummy_forwards = []
        vllm_spec = getattr(self, "_vllm_spec", None)
        if vllm_spec is None:
            config = getattr(self, "_config", None)
            vllm_spec = getattr(config, "_vllm_spec", None)
        if vllm_spec is None:
            vllm_spec = get_vllm_simulator_spec(global_vars.get_vllm_version())
        dummy_query_len = (
            1 + self._spec_decode_config.num_speculative_tokens
            if getattr(self, "_spec_decode_enabled", False)
            and vllm_spec.uses_forward_start_agreement
            else 1
        )
        for stage_id in range(self._num_stages):
            dummy_forward = DummyForwardBatch(
                self._replica_id, stage_id, self._batch_creation_counter, empty_batch_queue,
                query_len=dummy_query_len,
            )
            dummy_forward._cluster_type = self._cluster_type
            dummy_forward.decode_cuda_graph_metadata = (
                self._build_decode_cuda_graph_metadata(dummy_forward)
            )
            self._assign_lane_identity(dummy_forward, self._batch_creation_counter)
            dummy_forwards.append(dummy_forward)
        self._batch_creation_counter += 1
        self._dummy_forwards_in_flight = self._num_stages
        self._dummy_pass_start = time
        self._iteration_open = True
        self._clear_followup_polls()
        # vLLM reads `has_unfinished_requests` before it runs the dummy batch,
        # and the iteration's finish check uses that value.
        self._dummy_unfinished_snapshot = self.has_unfinished_requests
        dummy_graph_mode = None
        if empty_batch_queue:
            dummy_graph_mode = dummy_forwards[0].get_decode_cuda_graph_runtime_mode()
        self._record_forward_issue(dummy_forwards[0].forward_index, time, dummy_graph_mode)
        return dummy_forwards

    def on_dummy_forward_end(self, time: float) -> bool:
        """Record one ended dummy forward; return whether the engine iterates again."""
        self._validate_blocking_dummy_end()
        self._dummy_forwards_in_flight -= 1
        if self._dummy_forwards_in_flight:
            return False
        self._last_iteration_end = time
        return True

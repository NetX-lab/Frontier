from typing import List

from frontier.entities.batch import Batch, DummyForwardBatch
from frontier.entities.batch_stage import BatchStage
from frontier.events import BaseEvent
from frontier.logger import init_logger
from frontier.metrics import MetricsStore
from frontier.scheduler import BaseGlobalScheduler
from frontier.types import EventType, ClusterType

logger = init_logger(__name__)


class BatchStageEndEvent(BaseEvent):
    def __init__(
        self,
        time: float,
        replica_id: int,
        stage_id: int,
        is_last_stage: bool,
        batch: Batch,
        batch_stage: BatchStage,
        cluster_type: ClusterType,
        replica_local_id: int | None,
    ):
        super().__init__(time, EventType.BATCH_STAGE_END)

        self._replica_id = replica_id
        self._stage_id = stage_id
        self._is_last_stage = is_last_stage
        self._cluster_type = cluster_type
        self._replica_local_id = replica_local_id

        self._batch = batch
        self._batch_stage = batch_stage
        self._batch_schedule_epoch = batch.schedule_epoch
        self._stage_admission_ticket = getattr(
            batch, "_stage_admission_ticket", None
        )
        self._request_execution_signatures = batch.request_execution_signatures
        self._thinking_round_start_times = batch.thinking_round_start_times

    def handle_event(
        self, scheduler: BaseGlobalScheduler, metrics_store: MetricsStore
    ) -> List[BaseEvent]:
        from frontier.events.cluster_batch_end_event import ClusterBatchEndEvent
        from frontier.events.batch_stage_arrival_event import BatchStageArrivalEvent
        from frontier.events.replica_schedule_event import ReplicaScheduleEvent
        from frontier.events.replica_stage_schedule_event import ReplicaStageScheduleEvent

        if self._batch.schedule_epoch != self._batch_schedule_epoch:
            logger.warning(
                "[STALE-BATCH-STAGE-END] Skipping batch %s: expected_schedule_epoch=%s "
                "current_schedule_epoch=%s",
                self._batch.id,
                self._batch_schedule_epoch,
                self._batch.schedule_epoch,
            )
            if self._stage_admission_ticket is not None:
                cluster_scheduler = scheduler.get_cluster_scheduler(
                    self._cluster_type
                )
                owner_replica_local_id = getattr(
                    self._batch,
                    "_stage_owner_replica_local_id",
                    self._replica_local_id,
                )
                stage_scheduler = cluster_scheduler.get_replica_stage_scheduler(
                    self._replica_id,
                    owner_replica_local_id,
                    self._stage_id,
                )
                context = cluster_scheduler.get_stage_execution_context(
                    self._stage_admission_ticket.replica_id,
                    self._stage_id,
                )
                was_active = context.is_active(self._stage_admission_ticket)
                cluster_scheduler.discard_stage_admission_ticket(
                    self._stage_admission_ticket,
                    stage_id=self._stage_id,
                )
                if (
                    getattr(self._batch, "_stage_admission_ticket", None)
                    == self._stage_admission_ticket
                ):
                    self._batch.__dict__.pop("_stage_admission_ticket", None)
                if was_active:
                    stage_scheduler.on_stage_end()
                    next_events = []
                    # A stale active owner still released the shared stage. Wake
                    # queued work on the owner lane before waking its siblings;
                    # otherwise the owner's queue can remain stranded without a
                    # DES retry event.
                    if not stage_scheduler.is_empty():
                        next_events.append(
                            ReplicaStageScheduleEvent(
                                self.time,
                                self._replica_id,
                                self._stage_id,
                                self._cluster_type,
                                owner_replica_local_id,
                            )
                    )
                    next_events.extend(
                        cluster_scheduler.get_waiting_replica_stage_schedule_events(
                            time=self.time,
                            replica_id=self._replica_id,
                            stage_id=self._stage_id,
                            exclude_replica_local_id=owner_replica_local_id,
                        )
                    )
                    return next_events
            return []

        # Get the appropriate cluster scheduler for this cluster-internal event
        cluster_scheduler = scheduler.get_cluster_scheduler(self._cluster_type)
        stage_scheduler = cluster_scheduler.get_replica_stage_scheduler(
            self._replica_id, self._replica_local_id, self._stage_id
        )
        stage_scheduler.on_stage_end() # update status: _is_busy

        self._batch_stage.on_stage_end(self.time)
        is_dummy_forward = isinstance(self._batch, DummyForwardBatch)
        if not is_dummy_forward:
            metrics_store.on_batch_stage_end(
                self._batch_stage,
                self.time,
                self._replica_id,
                self._stage_id,
                self._cluster_type,
                self._replica_local_id,
            )
        cluster_scheduler.release_stage_admission_for_batch(
            self._batch,
            stage_id=self._stage_id,
        )

        next_events = []

        # Only trigger a same-stage follow-up schedule when queued work remains.
        # Otherwise this event would be a guaranteed no-op.
        if not stage_scheduler.is_empty():
            next_events.append(ReplicaStageScheduleEvent(
                self.time,
                self._replica_id,
                self._stage_id,
                self._cluster_type,
                self._replica_local_id,
            ))

        # A sibling attention-DP/EP lane may have attempted to schedule while
        # this stage owner was active. That event returned with no work and is
        # gone from the DES queue, so wake queued sibling lanes at release.
        next_events.extend(
            cluster_scheduler.get_waiting_replica_stage_schedule_events(
                time=self.time,
                replica_id=self._replica_id,
                stage_id=self._stage_id,
                exclude_replica_local_id=self._replica_local_id,
            )
        )

        if is_dummy_forward:
            # Each part ends on its own stage; the engine iterates again once
            # every part of its dummy forward has ended.
            replica_scheduler = cluster_scheduler.get_replica_scheduler(
                self._replica_id, self._replica_local_id
            )
            if replica_scheduler.consume_paced_dummy_end(self._batch.forward_index):
                return next_events
            if replica_scheduler.on_dummy_forward_end(self.time):
                from frontier.events.kv_cache_transfer_end_event import report_nixl_reads

                # The engine takes the dummy step's output, which reports the
                # NIXL READs that step found.
                if not replica_scheduler._runs_dp_forwards_ahead:
                    next_events.extend(
                        report_nixl_reads(scheduler, metrics_store, replica_scheduler, self.time)
                    )
                next_events.append(
                    ReplicaScheduleEvent(
                        self.time if replica_scheduler._runs_dp_forwards_ahead
                        else replica_scheduler.next_pass_start(self.time),
                        self._replica_id,
                        self._cluster_type,
                        self._replica_local_id,
                    )
                )
            return next_events

        if self._is_last_stage:
            replica_scheduler = cluster_scheduler.get_replica_scheduler(
                self._replica_id, self._replica_local_id
            )
            if (hasattr(replica_scheduler, "on_device_forward_end")
                    and replica_scheduler.on_device_forward_end(self._batch)):
                next_events.append(ReplicaScheduleEvent(
                    self.time, self._replica_id, self._cluster_type, self._replica_local_id
                ))
            return next_events + [
                ClusterBatchEndEvent(
                    self.time,
                    self._replica_id,
                    self._batch,
                    self._cluster_type,
                    self._replica_local_id,
                    source_batch_stage_id=self._batch_stage.id,
                    batch_schedule_epoch=self._batch_schedule_epoch,
                    request_execution_signatures=self._request_execution_signatures,
                    thinking_round_start_times=self._thinking_round_start_times,
                )
            ]

        return next_events + [
            BatchStageArrivalEvent(
                self.time,
                self._replica_id,
                self._stage_id + 1,
                self._batch,
                self._cluster_type,
                self._replica_local_id,
            )
        ]

    def to_dict(self):
        return {
            "time": self.time,
            "event_type": self.event_type,
            "replica_id": self._replica_id,
            "stage_id": self._stage_id,
            "batch_id": self._batch.id,
            "batch_stage_id": self._batch_stage.id,
            "is_last_stage": self._is_last_stage,
            "cluster_type": self._cluster_type.name,
            "replica_local_id": self._replica_local_id,
        }

    def to_chrome_trace(self) -> dict:
        return self._batch_stage.to_chrome_trace(self.time)

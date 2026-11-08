"""One NIXL handoff, for cases whose subject is the handoff and not its steps.

Every vLLM version that has the NIXL connector reports its READs at DECODE
engine steps, so a handoff's start event wakes the target lane instead of
returning the transfer end, and the step that reports the READ runs the end
event inline (`kv_cache_transfer_end_event.report_nixl_reads`). Cases whose
subject is the reservation, payload, verification or release of one handoff
take its transfer from here: `transfer_end_event` when the case ends the
handoff itself, `published_transfer` when a running event loop ends it. The
steps that post and report a READ are covered by `test_nixl_read_completion.py`.
"""

from frontier.events.kv_cache_transfer_end_event import KVCacheTransferEndEvent
from frontier.events.replica_schedule_event import ReplicaScheduleEvent


def published_transfer(metrics):
    """The transfer of the handoff whose start `metrics` recorded last."""
    return metrics.starts[-1][-1]


def transfer_end_event(start_event, scheduler, metrics) -> KVCacheTransferEndEvent:
    """Start one handoff and return its transfer-end event, not yet handled.

    This stands in for the lane's post-find-report chain, so it takes the READ
    out of the lane as that chain would, and dates the end at the earliest wire
    end the lane could reach: the lane's next step posts the READ at or after
    the start, so a later step reports it at or after this time.
    """
    [wake_up] = start_event.handle_event(scheduler, metrics)
    assert isinstance(wake_up, ReplicaScheduleEvent)
    lane = scheduler.get_cluster_scheduler(wake_up._cluster_type).get_replica_scheduler(
        wake_up._replica_id, wake_up._replica_local_id
    )
    transfer_info = lane._nixl_reads_requested.pop()
    return KVCacheTransferEndEvent(
        start_event.time + transfer_info.transfer_time_ms * 1e-3, transfer_info
    )

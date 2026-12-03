"""Host issue records of attention-DP lane forwards and the host release of all-dummy cohorts.

Each lane records every forward it issues under the forward's `forward_index`.
The k-th forward of every lane of a DP group forms host cohort k, and it joins
device group k (one shared forward group per issue ordinal). When the last lane
records an ordinal, the cohort is decided at once, from host state only:

- it is releasable if every lane issued a dummy forward with an empty batch
  queue and the lanes' graph modes agree on FULL: vLLM replays the captured
  graph and the host returns before the device ends;
- a releasable cohort in which no lane had unfinished requests at issue is
  released, and every lane continues at the cohort's latest issue time. The
  host cost of a dummy step is zero. A releasable cohort with an unfinished
  lane keeps its hosts waiting for the device end, so that device time paces
  a wave that waits for work.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from frontier.config.graph_policy import GRAPH_MODE_ORDER
from frontier.entities.batch import DummyForwardBatch
from frontier.scheduler.utils.forward_start_agreement import local_forward_mode


@dataclass(frozen=True)
class ForwardIssue:
    """One lane's issue of one forward."""

    time: float
    # Local graph mode of a dummy forward issued with an empty batch queue;
    # None for a real batch and for a dummy issued behind a real batch.
    dummy_graph_mode: Optional[str]
    # `has_unfinished_requests` when the lane issued the forward.
    unfinished: bool


class DataParallelDispatchBarrier:
    """Record a lane's forward issues and release the hosts of all-dummy FULL cohorts."""

    def _initialize_dp_dispatch(self) -> None:
        self._forward_issues: Dict[int, ForwardIssue] = {}
        self._latest_cohort_unfinished = False
        self._released_dummy_parts: Dict[int, int] = {}
        self._host_returns_at: Optional[float] = None
        self._dp_dispatch_host_ticks: List[Tuple[int, float]] = []
        self._dummy_unfinished_snapshot: Optional[bool] = None

    def _record_forward_issue(
        self, forward_index: int, time: float, dummy_graph_mode: Optional[str] = None
    ) -> None:
        self._forward_issues[forward_index] = ForwardIssue(
            time, dummy_graph_mode, self.has_unfinished_requests
        )
        group = self._dp_group()
        if not all(forward_index in lane._forward_issues for lane in group):
            return
        issues = [lane._forward_issues.pop(forward_index) for lane in group]
        unfinished = any(issue.unfinished for issue in issues)
        for lane in group:
            lane._latest_cohort_unfinished = unfinished
        if unfinished or any(issue.dummy_graph_mode is None for issue in issues):
            return
        agreed_mode = min(
            (issue.dummy_graph_mode for issue in issues), key=GRAPH_MODE_ORDER.__getitem__
        )
        if agreed_mode != "FULL":
            return
        host_return = max(issue.time for issue in issues)
        for lane in group:
            lane._dummy_forwards_in_flight = 0
            lane._released_dummy_parts[forward_index] = lane._num_stages
            lane._host_returns_at = host_return
            self._dp_dispatch_host_ticks.append((lane._replica_local_id, host_return))

    def _dummy_graph_mode(self, dummy_forward: DummyForwardBatch) -> str:
        """The graph mode this lane's dummy forward resolves on its own.

        It reads the source the device prices from: the measured Step path
        agrees the mode at the forward start, and every other predictor reads
        the metadata stamped on the dummy forward at issue.
        """
        if getattr(self._predictor, "requires_forward_start_agreement", False):
            return local_forward_mode(
                dummy_forward,
                request_capacity=self._config.batch_size_cap,
                capture_sizes=self._cudagraph_capture_sizes,
                vllm_spec=getattr(self, "_vllm_spec", None),
            )
        return dummy_forward.get_decode_cuda_graph_runtime_mode()

    def _dp_dispatch_host_ready(self, time: float) -> bool:
        if self._host_returns_at is None:
            return True
        if time < self._host_returns_at:
            return False
        self._last_iteration_end = self._host_returns_at
        self._host_returns_at = None
        return True

    def _take_dummy_unfinished_snapshot(self) -> Optional[bool]:
        snapshot, self._dummy_unfinished_snapshot = self._dummy_unfinished_snapshot, None
        return snapshot

    def _suspends_at_zero_time(self, time: float) -> bool:
        """Whether the lane skips the dummy forward it would issue now, because none can change anything.

        This is a numerical rule, not vLLM's: at a zero device price a waiting
        wave would issue dummy forwards forever at one instant. The lane
        suspends when its latest dummy forward was issued at this instant, the
        latest cohort waited for unfinished work that some lane still has, its
        connector step would find and post nothing, and no peer lane already
        issued the lane's next forward. The event that changes the waiting
        state wakes the lane.
        """
        group = self._dp_group()
        return (
            time == self._dummy_pass_start
            and self._latest_cohort_unfinished
            and any(lane.has_unfinished_requests for lane in group)
            and not self._connector_step_has_work(time)
            and not any(
                self._batch_creation_counter in lane._forward_issues
                for lane in group
                if lane is not self
            )
        )

    def consume_dp_dispatch_host_ticks(self) -> List[Tuple[int, float]]:
        """Return and clear the host continuations completed by this recording lane."""
        ticks, self._dp_dispatch_host_ticks = self._dp_dispatch_host_ticks, []
        return ticks

    def consume_released_dummy_part(self, dummy_forward: DummyForwardBatch) -> bool:
        """Drain one ended part of a released dummy forward; it ends no host iteration."""
        parts = self._released_dummy_parts.get(dummy_forward.forward_index)
        if parts is None:
            return False
        mode = dummy_forward.get_decode_cuda_graph_runtime_mode()
        if mode != "FULL":
            raise ValueError(
                f"Released DP dummy forward {dummy_forward.forward_index} ran in graph mode "
                f"{mode}; the host releases only FULL dummy forwards"
            )
        if parts == 1:
            del self._released_dummy_parts[dummy_forward.forward_index]
        else:
            self._released_dummy_parts[dummy_forward.forward_index] = parts - 1
        return True

    def _validate_blocking_dummy_end(self) -> None:
        if self._dummy_forwards_in_flight == 0:
            raise ValueError("Unknown DP dummy pass ended without a blocking dummy forward")

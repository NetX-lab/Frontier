"""Stage-zero NIXL connector calls, in a DECODE worker's issue order."""

from collections import deque
from dataclasses import dataclass, field

from frontier.config import global_vars
from frontier.config.vllm_versions import registered_variant
from frontier.types import ClusterType

_NIXL_SUBMISSION_DEFERRED = {
    "pre_forward": False,
    "async_post_forward": True,
}


@dataclass(eq=False)
class ConnectorOutput:
    batch_id: int | None
    claimed: list
    entry: float | None
    span: float = 0.0
    found: list = field(default_factory=list)
    executed: bool = False
    consumed: bool = False


class NixlReadCompletion:
    def _init_nixl_reads(self):
        self._nixl_reads_requested = []
        self._nixl_reads_posted = []
        self._nixl_reads_reported = []
        self._connector_worker = deque()
        self._connector_outputs = deque()
        self._connector_batches = {}
        self._worker_available = 0.0

    def register_nixl_read(self, transfer_info):
        self._nixl_reads_requested.append(transfer_info)

    @property
    def _runs_nixl_connector(self):
        return self._cluster_type == ClusterType.DECODE and global_vars.get_kv_connector() == "nixl"

    def _issue_connector_outputs(self, batches, time, *, zero_output):
        if not self._runs_nixl_connector:
            return
        for batch in batches:
            output = ConnectorOutput(batch.id, self._nixl_reads_requested, None)
            self._nixl_reads_requested = []
            batch.has_connector_output = True
            self._connector_batches[batch.id] = output
            self._connector_worker.append(output)
            self._connector_outputs.append(output)
        if zero_output and self.has_unfinished_requests:
            output = ConnectorOutput(None, self._nixl_reads_requested, time)
            self._engine_batch_queue.append(output)
            self._nixl_reads_requested = []
            self._connector_worker.append(output)
            self._connector_outputs.append(output)
            self._advance_connector_worker()

    def on_connector_forward(self, batch, entry, span):
        output = self._connector_batches[batch.id]
        output.entry, output.span = entry, span
        self._advance_connector_worker()

    def _nixl_submission_variant(self) -> str:
        vllm_spec = getattr(self, "_vllm_spec", None)
        if vllm_spec is None:
            config = getattr(self, "_config", None)
            vllm_spec = getattr(config, "_vllm_spec", None)
        if vllm_spec is not None:
            return vllm_spec.variant("nixl_submission")
        return global_vars.get_vllm_variant("nixl_submission")

    def _advance_connector_worker(self):
        while self._connector_worker and self._connector_worker[0].entry is not None:
            output = self._connector_worker.popleft()
            entry = max(self._worker_available, output.entry)
            poll = entry + output.span
            # Step stores async load arguments on entry, then submits just before
            # polling. Frontier's WAITING_FOR_REMOTE_KVS reads are asynchronous.
            deferred = registered_variant(
                "nixl_submission",
                self._nixl_submission_variant(),
                _NIXL_SUBMISSION_DEFERRED,
            )
            self._post_nixl_reads(output, poll if deferred else entry)
            self._poll_nixl_reads(output, poll)
            self._worker_available = poll
            output.executed = True
        self._drain_connector_outputs()

    def _post_nixl_reads(self, output, time):
        self._nixl_reads_posted.extend((time + read.transfer_time_ms * 1e-3, read) for read in output.claimed)
        output.claimed = []

    def _poll_nixl_reads(self, output, time):
        pending = []
        for end, read in self._nixl_reads_posted:
            if end <= time:
                output.found.append(read)
            else:
                pending.append((end, read))
        self._nixl_reads_posted = pending

    def _drain_connector_outputs(self):
        while self._connector_outputs:
            output = self._connector_outputs[0]
            if not (output.executed and output.consumed):
                break
            self._nixl_reads_reported.extend(self._connector_outputs.popleft().found)

    def _report_nixl_reads_of_batch(self, batch):
        if not getattr(batch, "has_connector_output", False):
            return
        output = self._connector_batches.pop(batch.id, None)
        if output is not None:
            output.consumed = True
            self._drain_connector_outputs()

    def discard_connector_output(self, batch, *, time=None):
        """An unexecuted stale batch contributes no worker call; keep its READs in order."""
        output = self._connector_batches[batch.id]
        if output.entry is None:
            pending = list(self._connector_worker)
            index = pending.index(output)
            next_reads = (pending[index + 1].claimed if index + 1 < len(pending)
                          else self._nixl_reads_requested)
            next_reads[:0] = output.claimed
            self._connector_worker.remove(output)
            self._connector_outputs.remove(output)
            del self._connector_batches[batch.id]
            if index == 0 and time is not None:
                self._worker_available = max(self._worker_available, time)
            self._advance_connector_worker()
        else:
            self._report_nixl_reads_of_batch(batch)

    def consume_found_nixl_reads(self):
        reported, self._nixl_reads_reported = self._nixl_reads_reported, []
        return reported

    def _connector_step_has_work(self, time):
        return bool(self._nixl_reads_requested or self._nixl_reads_reported
                    or any(output.found for output in self._connector_outputs)
                    or any(end <= time for end, _ in self._nixl_reads_posted))

    @property
    def next_nixl_read_end(self):
        return min((end for end, _ in self._nixl_reads_posted), default=None)

    @property
    def _has_nixl_reads(self):
        return bool(self._nixl_reads_requested or self._nixl_reads_posted or self._nixl_reads_reported or
                    any(o.claimed or o.found for o in self._connector_outputs))

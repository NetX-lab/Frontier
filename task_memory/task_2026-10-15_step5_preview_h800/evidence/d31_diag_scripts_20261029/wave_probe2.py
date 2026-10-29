"""Diagnostic only: run Frontier (item 4 pacing build) on a short Step P/D trace and log, per
PREFILL DP lane, every host dispatch (real batch or dummy pass), host-paced tick, blocking dummy
end and stage device interval, to compare Frontier's DP wave tail with the native estimates.
Usage: wave_probe2.py <case> <trace> <predictor_options.json> <output_dir> <log>"""
import json, runpy, sys
from pathlib import Path
REPO = Path("/data/ycfeng/Frontier/.worktrees/step5-d31-wave-d5b11f6")
sys.path.insert(0, str(REPO))
from tests.integration.step5_pd.frontier_workload import command
from frontier.scheduler.replica_scheduler import vllm_v1_engine_replica_scheduler as m
from frontier.events import batch_stage_end_event as bse
from frontier.entities.batch import DummyForwardBatch
from frontier.types import ClusterType

case, trace, options, out, log_path = sys.argv[1:6]
engine = json.loads((REPO / "tests/integration/step5_pd/canonical_run_h200.json").read_text())["engine"]
argv = command(case, engine, Path(trace), Path(out), json.loads(Path(options).read_text()), True)
argv = argv[argv.index("frontier.main") + 1:]
log = open(log_path, "w")
cls = m.VLLMv1EngineReplicaScheduler

def write(**row):
    log.write(json.dumps(row) + "\n")

def lane_row(kind, self, time, **extra):
    if self._cluster_type == ClusterType.PREFILL:
        write(kind=kind, lane=self._replica_local_id, t=time, wave=self._dp_wave_steps,
              running=self._dp_wave_running, **extra)

orig_issue, orig_end, orig_sched = cls._issue_dummy_pass, cls.on_dummy_forward_end, cls.on_schedule
orig_ticks = cls.consume_dp_dispatch_host_ticks

def issue(self, time):
    passes = orig_issue(self, time)
    lane_row("dummy_issue", self, time, ordinal=passes[0].forward_index)
    return passes

def end(self, time):
    r = orig_end(self, time)
    lane_row("dummy_blocking_end", self, time, last=r)
    return r

def sched(self, time=0.0):
    b = orig_sched(self, time)
    for x in b:
        if not isinstance(x, DummyForwardBatch):
            lane_row("real_issue", self, time, ordinal=x._forward_cohort_id, tokens=sum(x.num_tokens),
                     request_ids=[r.id for r in x.requests])
    return b

def ticks(self):
    t = orig_ticks(self)
    if self._cluster_type == ClusterType.PREFILL:
        for lane_id, tick in t:
            write(kind="host_tick", lane=lane_id, t=tick)
    return t

orig_handle = bse.BatchStageEndEvent.handle_event
def handle(self, scheduler, metrics_store):
    if self._cluster_type == ClusterType.PREFILL:
        is_dummy = isinstance(self._batch, DummyForwardBatch)
        write(kind="stage_end", lane=self._replica_local_id, t=self.time, dummy=is_dummy,
              ordinal=self._batch.forward_index if is_dummy else self._batch._forward_cohort_id,
              exec_s=self._batch_stage.execution_time)
    return orig_handle(self, scheduler, metrics_store)

cls._issue_dummy_pass, cls.on_dummy_forward_end, cls.on_schedule = issue, end, sched
cls.consume_dp_dispatch_host_ticks = ticks
bse.BatchStageEndEvent.handle_event = handle
sys.argv = ["frontier.main", *argv]
runpy.run_module("frontier.main", run_name="__main__")
log.close()

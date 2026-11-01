"""CPU lifecycle and fault-injection check of observe() around the real cell loop, timer, store and tracer code."""
import ast, sys, textwrap, types
from pathlib import Path

W = Path("/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7")
sys.path[:0] = [str(W), str(Path(__file__).parent)]
LOG, ACTIVE, FAIL, NEXT = [], {"profiler": None}, set(), {"label": None}
STREAM = types.SimpleNamespace(device_index=0, cuda_stream=94000000)
OPS = ["moe_gating_linear", "moe_gating_routing_topk", "moe_input_quantize"]


class FakeEvent:
    count = 0
    def __init__(self, enable_timing):
        FakeEvent.count += 1
        self.id = FakeEvent.count
    def record(self):
        LOG.append(("record", self.id))
    def elapsed_time(self, other):
        return 0.001 * (other.id - self.id)


class FakeRecordFunction:
    def __init__(self, name):
        self.name = name
    def __enter__(self):
        if "annotation" in FAIL and self.name == f"d31attr|{OPS[0]}|3":
            raise RuntimeError("annotation failed")
        LOG.append(("enter", self.name))
    def __exit__(self, *exc):
        LOG.append(("exit", self.name))


class FakeProfile:
    def __init__(self, activities):
        self.label = NEXT["label"]
    def _failing(self, kind):
        return kind in FAIL and self.label == "added"
    def __enter__(self):
        if ACTIVE["profiler"] is not None:
            LOG.append(("NESTED",))
            raise AssertionError("nested profiler")
        ACTIVE["profiler"] = self
        LOG.append(("profiler_start", self.label))
    def __exit__(self, *exc):
        if self._failing("exit"):
            raise RuntimeError("profiler exit failed")
        ACTIVE["profiler"] = None
        LOG.append(("profiler_stop", self.label))
    def stop(self):
        if self._failing("stop"):
            raise RuntimeError("stop failed")
        ACTIVE["profiler"] = None
        LOG.append(("profiler_stop", self.label))
    def export_chrome_trace(self, path):
        if self._failing("export"):
            raise RuntimeError("export failed")
        LOG.append(("export", self.label))


class FakeTensor:
    def __add__(self, other):
        if "prime" in FAIL and ACTIVE["profiler"] is not None and ACTIVE["profiler"].label == "added":
            raise RuntimeError("prime failed")
        LOG.append(("prime_kernel",))
        return self


def synchronize():
    if "sync" in FAIL and WRAPPER["current"].calls == WRAPPER["warmup"]:
        raise RuntimeError("synchronize failed")
    LOG.append(("sync",))


def current_stream():
    marked = any(e[0] == "exit" and "stream_marker" in e[1] for e in LOG)
    if ("stream" in FAIL and marked) or ("marker_stream" in FAIL and not marked):
        raise RuntimeError("stream query failed")
    return STREAM


def profiler_enabled():
    if "query" in FAIL:
        raise RuntimeError("query failed")
    return ACTIVE["profiler"] is not None


WRAPPER = {}
torch = types.ModuleType("torch")
torch.cuda = types.SimpleNamespace(Event=FakeEvent, synchronize=synchronize, current_stream=current_stream)
torch.autograd = types.SimpleNamespace(_profiler_enabled=profiler_enabled)
torch.empty = lambda *args, **kwargs: FakeTensor()
profiler_module = types.ModuleType("torch.profiler")
profiler_module.profile, profiler_module.record_function = FakeProfile, FakeRecordFunction
profiler_module.ProfilerActivity = types.SimpleNamespace(CPU="cpu", CUDA="cuda")
torch.profiler = profiler_module
sys.modules.update({"torch": torch, "torch.profiler": profiler_module})

from unittest import mock
from frontier.profiling.common.device_timer import DeviceTimer
from frontier.profiling.common.timer_stats_store import TimerStatsStore
from frontier.profiling.utils import ProfileMethod
from frontier.profiling.utils.record_function_tracer import RecordFunctionTracer
from attribute_trace01 import STREAM_MARKER, annotation_name
from source_event_attribution01 import AddedProfilerStillEnabled, observe, run_variant

source = (W / "frontier/profiling/moe/moe_wrapper.py").read_text()
tree = ast.parse(source)
STEPS = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
         for t in n.targets if isinstance(t, ast.Name) and t.id in ("WARMUP_STEPS", "ACTIVE_STEPS")}
WARMUP, ACTIVE_STEPS = STEPS["WARMUP_STEPS"], STEPS["ACTIVE_STEPS"]
WRAPPER["warmup"] = WARMUP


class CheckTracer(RecordFunctionTracer):
    """Real tracer lifecycle; only the trace-file parser of the native pass is replaced."""
    def __init__(self, output_path, **kwargs):
        if "init" in FAIL and output_path.startswith("/added"):
            raise RuntimeError("tracer init failed")
        super().__init__(output_path, **kwargs)
        NEXT["label"] = "added" if output_path.startswith("/added") else "native"
    def get_operation_time_stats(self, debug=False):
        return {name: dict(median=1.0, kernel_count=1, count=ACTIVE_STEPS) for name in OPS}


node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_profile_cell_callable")
namespace = dict(torch=torch, math=__import__("math"), ProfileMethod=ProfileMethod, WARMUP_STEPS=WARMUP,
                 ACTIVE_STEPS=ACTIVE_STEPS, RecordFunctionTracer=CheckTracer)
exec(textwrap.dedent(ast.get_source_segment(source, node)), namespace)


class FakeWrapper:
    def __init__(self, store, fail_at=None):
        self.timer_stats_store, self.output_dir, self.fail_at, self.calls = store, "/native", fail_at, 0
        self.timers = [DeviceTimer(name) for name in OPS]
        self._evict_l2 = lambda: LOG.append(("evict",))
    _profile_cell_callable = namespace["_profile_cell_callable"]
    def profile(self, routing_cell):
        def run():
            self.calls += 1
            LOG.append(("run", self.calls))
            if self.calls == self.fail_at:
                raise KeyError("native failure")
            for timer in self.timers:
                with timer:
                    LOG.append(("kernel", timer.name))
        return dict(time_stats=self._profile_cell_callable(run, OPS))


DEPS = (torch, mock, TimerStatsStore, DeviceTimer, CheckTracer, ProfileMethod, FakeRecordFunction,
        annotation_name, STREAM_MARKER, WARMUP)


def call(traced, fail_at=None, failures=()):
    LOG.clear(); FAIL.clear(); FAIL.update(failures); ACTIVE["profiler"] = None
    store = TimerStatsStore(profile_method="cuda_event")
    store.profile_method = ProfileMethod.CUDA_EVENT
    wrapper = WRAPPER["current"] = FakeWrapper(store, fail_at)
    evict, record = wrapper._evict_l2, {}
    originals = (TimerStatsStore.get_stats, TimerStatsStore.clear_stats, DeviceTimer.__enter__, DeviceTimer.__exit__)
    try:
        return observe(wrapper, {"routing_cell": {}}, traced, Path("/added"), DEPS, record), record
    except BaseException as exc:
        exc.record = record
        raise
    finally:
        assert originals == (TimerStatsStore.get_stats, TimerStatsStore.clear_stats, DeviceTimer.__enter__, DeviceTimer.__exit__)
        assert "_profile_cell_callable" not in vars(wrapper) and wrapper._evict_l2 is evict
        assert ("NESTED",) not in LOG


def expect(exception, **kwargs):
    try:
        call(**kwargs)
    except exception as exc:
        return exc
    raise AssertionError(f"{exception.__name__} not raised for {kwargs}")


def index(entry, nth=0):
    return [i for i, e in enumerate(LOG) if e == entry][nth]


row, record = call(traced=True)
runs = [i for i, e in enumerate(LOG) if e[0] == "run"]
added_start, added_stop = index(("profiler_start", "added")), index(("profiler_stop", "added"))
native_start = index(("profiler_start", "native"))
assert runs[WARMUP - 1] < added_start < index(("evict",)) < runs[WARMUP], "added start after warmup clear"
assert runs[WARMUP + ACTIVE_STEPS - 1] < added_stop < native_start < runs[WARMUP + ACTIVE_STEPS], "close before RF"
marker = index(("enter", annotation_name(STREAM_MARKER, 0)))
assert LOG[marker + 1:marker + 6] == [("prime_kernel",)] * 4 + [("sync",)], LOG[marker:marker + 7]
assert record["marker_stream"] == [0, 94000000]
annotations = [e[1] for e in LOG if e[0] == "enter" and e[1].startswith("d31attr|") and STREAM_MARKER not in e[1]]
assert annotations == [annotation_name(op, i) for i in range(ACTIVE_STEPS) for op in OPS], "one ordinal per sample"
assert not any(e[0] == "enter" and e[1].startswith("d31attr|") for e in LOG[native_start:]), "no added annotation in RF"
for i, e in enumerate(LOG):
    if e[0] == "enter" and e[1].startswith("d31attr|") and STREAM_MARKER not in e[1]:
        assert LOG[i + 1][0] == "record" and LOG[i + 2][0] == "kernel" and LOG[i + 3][0] == "record", LOG[i:i + 5]
        assert LOG[i + 4] == ("exit", e[1]), LOG[i:i + 5]
assert record["stream_captures"] == {op: [dict(enter=[0, 94000000], exit=[0, 94000000])] * ACTIVE_STEPS for op in OPS}
captured = [c for c in record["captures"] if c["method"] == "CUDA_EVENT"]
assert len(captured) == 1 and all(len(captured[0]["times_ms"][op]) == ACTIVE_STEPS for op in OPS)
assert record["completed_runs"] == WARMUP + 2 * ACTIVE_STEPS and not record["recording_failures"]
assert (record["phase_final"], record["close_boundary"], record["profiler_left_enabled"]) == ("closed", "native_stats_boundary", False)
assert ACTIVE["profiler"] is None

baseline_row, baseline = call(traced=False)
assert baseline_row == row and [e for e in LOG if e[0] == "profiler_start"] == [("profiler_start", "native")]
assert not any(e[0] == "enter" and e[1].startswith("d31attr|") for e in LOG) and baseline["phase_final"] == "baseline"

checks = {}
exc = expect(KeyError, traced=True, fail_at=1)
assert exc.args == ("native failure",) and not any(e[0] == "profiler_start" for e in LOG)
checks["warmup_failure"] = exc.record["phase_final"]
exc = expect(RuntimeError, traced=True, failures={"sync"})
assert str(exc) == "synchronize failed" and not any(e[0] == "profiler_start" for e in LOG)
checks["post_warmup_sync_failure"] = exc.record["phase_final"]
exc = expect(KeyError, traced=True, fail_at=WARMUP + 5)
assert exc.args == ("native failure",) and ("profiler_stop", "added") in LOG and ("profiler_start", "native") not in LOG
assert ACTIVE["profiler"] is None
checks["measured_failure"] = exc.record["phase_final"]
isolated = {}
for failures, stage in (({"init"}, "start"), ({"prime"}, "start"), ({"marker_stream"}, "start"),
                        ({"export"}, "close_export"), ({"exit"}, "close_export"),
                        ({"annotation"}, "annotation_enter"), ({"stream"}, "stream_enter")):
    isolated_row, result = isolated[min(failures)] = call(traced=True, failures=failures)
    assert isolated_row == row and result["recording_failures"][0]["stage"] == stage, (failures, result["recording_failures"])
    assert ACTIVE["profiler"] is None and not result["profiler_left_enabled"], failures
    assert index(("profiler_start", "native")) > max([i for i, e in enumerate(LOG) if e[0] == "profiler_stop" and e[1] == "added"] or [-1])
    checks[min(failures)] = result["phase_final"]
assert [isolated[k][1]["phase_final"] for k in ("init", "prime", "marker_stream")] == ["start_failed"] * 3
assert isolated["annotation"][1]["stream_captures"][OPS[0]][3] == dict(enter=None, exit=None)
assert isolated["annotation"][1]["annotation_counts"] == {op: ACTIVE_STEPS for op in OPS}
assert all(c == dict(enter=None, exit=None) for op in OPS for c in isolated["stream"][1]["stream_captures"][op])
for failures in ({"prime", "stop"}, {"exit", "stop"}, {"query"}):
    exc = expect(AddedProfilerStillEnabled, traced=True, failures=failures)
    assert ("profiler_start", "native") not in LOG and exc.record["profiler_left_enabled"], failures
    checks["+".join(sorted(failures))] = "AddedProfilerStillEnabled before native pass"
with mock.patch.object(Path, "is_file", side_effect=OSError("stat failed")):
    exc = expect(KeyError, traced=True, fail_at=WARMUP + 5)
assert exc.args == ("native failure",) and [f["stage"] for f in exc.record["recording_failures"]] == ["trace_stat"]
assert exc.record["trace_exported"] is None
checks["measured_failure+trace_stat"] = exc.record["phase_final"]

import contextlib, copy, io


def native_failure():
    raise KeyError("native failure")


def failing_save():
    raise OSError("write failed")


stderr = io.StringIO()
with contextlib.redirect_stderr(stderr):
    try:
        run_variant({}, native_failure, failing_save)
    except KeyError as exc:
        assert exc.args == ("native failure",)
    else:
        raise AssertionError("native exception replaced")
assert "SECONDARY_RECORDING_FAILURE" in stderr.getvalue() and "write failed" in stderr.getvalue()
try:
    run_variant({}, lambda: "row", failing_save)
except OSError:
    pass
else:
    raise AssertionError("normal-path save failure swallowed")
records, snapshots = [], []
for order in range(8):
    current = dict(order_index=order)
    records.append(current)
    run_variant(current, lambda order=order: f"row{order}", lambda: snapshots.append(copy.deepcopy(records)))
assert [r["row"] for r in snapshots[-1]] == [f"row{i}" for i in range(8)], snapshots[-1]
assert all(s[-1]["row"] == f"row{i}" for i, s in enumerate(snapshots)), "each save sees the current row"
failed = dict(order_index=8)
with contextlib.redirect_stderr(io.StringIO()):
    try:
        run_variant(failed, native_failure, lambda: snapshots.append(copy.deepcopy(failed)))
    except KeyError:
        pass
assert snapshots[-1] == dict(order_index=8), "native failure saves the record without a row"
checks["run_variant"] = "native exception kept; secondary save failure logged"
print(checks)
print(f"LIFECYCLE_CHECK PASS warmup={WARMUP} active={ACTIVE_STEPS}")

"""Same-pass CUDA_EVENT/trace attribution for one retained masked source cell; never publishes prices."""
from pathlib import Path
import argparse, contextlib, hashlib, json, os, socket, sys, traceback

INPUT_SHA256 = "1ae4e4ac44650bf41049b7daca9bbf38f1c22723af8875a67373ba4663cf2370"
INPUT_ID, SOURCE_LANE, GROUPS = "h200_64_prefill_00000", 1, ("3-87", "88-90")
VARIANTS = ("baseline", "traced", "traced", "baseline")


def _json(value):
    return value.item() if hasattr(value, "item") else str(value)


def producer_argv(command_path, routing_input, output_dir):
    command = json.loads(Path(command_path).read_text())
    argv = list(command["arguments"])
    assert argv[:2] == ["-m", "frontier.profiling.moe.main"]
    assert (command["family"], command["method"], command["split"]) == ("moe", "cuda_event", "train")
    for flag, value in (("--output_dir", output_dir), ("--routing_input_file", routing_input)):
        argv[argv.index(flag) + 1] = str(value)
    return argv[2:]


def select(argv):
    """Resolve the cell and wrapper settings through the producer's own parser and helpers."""
    from unittest import mock
    from frontier.profiling.moe import main as producer
    from frontier.profiling.moe.inputs import routing_profile_cell
    from frontier.profiling.common.model_config import ModelConfig
    with mock.patch.object(sys, "argv", ["frontier.profiling.moe.main", *argv]):
        args, use_vllm_kernel = producer.parse_args()
    model = args.models[0]
    config = ModelConfig.from_model_name(model)
    use_fp8, block_shape = producer._resolve_fp8_settings(config, args.use_fp8, args.block_shape, model)
    groups = {g.layer_range: g for g in producer._routed_layer_groups_to_profile(config)}
    ep = args.expert_parallel_sizes[0]
    cases = [c for c in producer._position_profile_cases(producer._routing_inputs_for_model(args, config), ep)
             if c["routing_cell"]["routing_input"]["moe_input_id"] == INPUT_ID
             and c["routing_cell"]["moe_frame_scope"] == "source_local"
             and c["routing_cell"]["source_lane_id"] == SOURCE_LANE]
    assert len(cases) == 1 and set(GROUPS) <= set(groups), (len(cases), sorted(groups))
    cell = routing_profile_cell(cases[0]["routing_cell"])
    frames = cell.routing_input.source_frames
    assert [f.physical_rows for f in frames] == [6128, 1, 1, 1] and cell.routing_input.gathered_physical_rows == 6131
    lane = frames[SOURCE_LANE]
    assert (lane.physical_rows, lane.live_rows, lane.gating_runtime_context) == (1, 0, "standalone_legacy")
    assert args.num_tensor_parallel_workers == [1] and args.num_gpus == 1 and args.disable_ray
    kwargs = dict(num_tensor_parallel_workers=1, expert_parallel_size=ep, profile_method=args.profile_method,
                  rank=0, output_dir=args.output_dir, use_vllm_kernel=use_vllm_kernel, use_fp8=use_fp8,
                  per_channel_quant=args.per_channel_quant, block_shape=block_shape,
                  routing_runtime_path=args.routing_runtime_path, gating_runtime_context=args.gating_runtime_context)
    return producer, args, config, groups, cases[0], kwargs


class AddedProfilerStillEnabled(RuntimeError):
    """The added profiler could not be confirmed stopped, so no further measurement may run under it."""


def observe(wrapper, test_case, traced, trace_dir, deps, record):
    """Run one production call; a traced call adds only CE-pass annotations, stream captures and one profiler."""
    torch, mock, Store, Timer, Tracer, Method, record_function, annotation_name, marker, warmup_steps = deps
    state = dict(phase="baseline", tracer=None, completed_runs=0, ordinals={}, streams={}, marker_stream=None,
                 captures=[], failures=[], boundary=None, left_enabled=False)
    original_clear, original_enter, original_exit = Store.clear_stats, Timer.__enter__, Timer.__exit__
    original_callable, original_evict = wrapper._profile_cell_callable, wrapper._evict_l2

    def fail(stage, exc):
        state["failures"].append(dict(stage=stage, error=repr(exc), traceback=traceback.format_exc()))

    def exported(tracer):
        if tracer is None:
            return False
        try:
            return Path(tracer.trace_path).is_file()
        except Exception as exc:
            fail("trace_stat", exc)
            return None

    def stream_identity():
        stream = torch.cuda.current_stream()
        return [stream.device_index, stream.cuda_stream]

    def disabled(stage):
        """Stop the added profiler if torch still reports one; True only when torch confirms it is off."""
        try:
            if not torch.autograd._profiler_enabled():
                return True
            state["tracer"].profiler.stop()
        except Exception as exc:
            fail(f"{stage}_stop", exc)
        try:
            return not torch.autograd._profiler_enabled()
        except Exception as exc:
            fail(f"{stage}_query", exc)
            return False

    def close(boundary):
        if state["phase"] != "tracing":
            return
        state["phase"] = "closing"
        try:
            state["tracer"].__exit__(None, None, None)
        except Exception as exc:
            fail("close_export", exc)
        state.update(phase="closed", boundary=boundary, left_enabled=not disabled("close"))
        if state["left_enabled"] and boundary == "native_stats_boundary":
            raise AddedProfilerStillEnabled("added profiler is still enabled before the native paired pass")

    def start():
        state["phase"] = "starting"
        try:
            tracer = state["tracer"] = Tracer(str(trace_dir))
            prime = tracer._prime_cuda_profiler_capture

            def marked_prime():
                with record_function(annotation_name(marker, 0)):
                    state["marker_stream"] = stream_identity()
                    prime()
            tracer._prime_cuda_profiler_capture = marked_prime
            tracer.__enter__()
        except Exception as exc:
            fail("start", exc)
            if state["tracer"] is not None and not disabled("start"):
                state.update(phase="closed", left_enabled=True)
                raise AddedProfilerStillEnabled("added profiler is still enabled after a failed start")
            state["phase"] = "start_failed"
        else:
            state["phase"] = "tracing"

    def get_stats(store):
        times = store.get_times()
        state["captures"].append(dict(method=store.profile_method.name, phase=state["phase"], times_ms=times))
        close("native_stats_boundary")
        return store.get_stats_from_times(times)

    def clear_stats(store):
        original_clear(store)
        if (state["phase"] == "armed" and store.profile_method is Method.CUDA_EVENT
                and state["completed_runs"] == warmup_steps):
            state["phase"] = "warm"

    def evict():
        if state["phase"] == "warm":
            start()
        return original_evict()

    def leave(timer):
        scope, timer._d31_scope = getattr(timer, "_d31_scope", None), None
        if scope is None:
            return
        try:
            scope["capture"]["exit"] = stream_identity()
        except Exception as exc:
            fail("stream_exit", exc)
        try:
            scope["annotation"].__exit__(None, None, None)
        except Exception as exc:
            fail("annotation_exit", exc)

    def enter(timer):
        timer._d31_scope = None
        if (state["phase"] == "tracing" and not timer.disabled
                and timer.timer_stats_store.profile_method is Method.CUDA_EVENT):
            operator = timer.name.replace("vidur_", "")
            ordinal = state["ordinals"].get(operator, 0)
            state["ordinals"][operator] = ordinal + 1
            capture = dict(enter=None, exit=None)
            state["streams"].setdefault(operator, []).append(capture)
            try:
                annotation = record_function(annotation_name(operator, ordinal))
                annotation.__enter__()
            except Exception as exc:
                fail("annotation_enter", exc)
            else:
                timer._d31_scope = dict(annotation=annotation, capture=capture)
                try:
                    capture["enter"] = stream_identity()
                except Exception as exc:
                    fail("stream_enter", exc)
        try:
            return original_enter(timer)
        except BaseException:
            leave(timer)
            raise

    def exit_(timer, *exc_info):
        try:
            return original_exit(timer, *exc_info)
        finally:
            leave(timer)

    def cell_callable(run, operator_names):
        state["phase"] = "armed"

        def counted_run():
            run()
            state["completed_runs"] += 1
        try:
            return original_callable(counted_run, operator_names)
        finally:
            close("cell_exit")
            if state["phase"] in ("armed", "warm"):
                state["phase"] = "never_started"

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(Store, "get_stats", get_stats))
        if traced:
            for target, name, value in ((Store, "clear_stats", clear_stats), (Timer, "__enter__", enter),
                                        (Timer, "__exit__", exit_), (wrapper, "_profile_cell_callable", cell_callable),
                                        (wrapper, "_evict_l2", evict)):
                stack.enter_context(mock.patch.object(target, name, value))
        try:
            row = wrapper.profile(**test_case)
        finally:
            close("variant_exit")
            tracer = state["tracer"]
            record.update(phase_final=state["phase"], close_boundary=state["boundary"],
                          recording_failures=state["failures"], completed_runs=state["completed_runs"],
                          annotation_counts=state["ordinals"], stream_captures=state["streams"],
                          marker_stream=state["marker_stream"], profiler_left_enabled=state["left_enabled"],
                          captures=state["captures"], trace_path=None if tracer is None else tracer.trace_path,
                          trace_exported=exported(tracer))
    if state["left_enabled"]:
        raise AddedProfilerStillEnabled("added profiler is still enabled after the call")
    return row


def run_variant(record, observe_call, save):
    """Run one variant into its record, then save; a save failure never replaces a propagating native exception."""
    try:
        record["row"] = observe_call()
    except BaseException:
        try:
            save()
        except Exception:
            print("SECONDARY_RECORDING_FAILURE", traceback.format_exc(), file=sys.stderr, flush=True)
        raise
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer-command", type=Path, required=True)
    parser.add_argument("--routing-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    assert hashlib.sha256(options.routing_input.read_bytes()).hexdigest() == INPUT_SHA256
    argv = producer_argv(options.producer_command, options.routing_input, options.output_dir / "producer_output")
    producer, args, config, groups, test_case, kwargs = select(argv)
    plan = dict(status="PLANNED", input_id=INPUT_ID, source_lane=SOURCE_LANE, groups=list(GROUPS), variants=list(VARIANTS),
                producer_argv=argv, wrapper_kwargs={k: v for k, v in kwargs.items()}, price_publication=False,
                routing_switch=False, admitted=False)
    if options.dry_run:
        print(json.dumps(plan, default=_json))
        return
    producer.require_profiling_dependencies("moe", ("torch", "vllm", "triton"))
    producer._resolve_precision_for_model(config, args.precision, args.models[0])
    import torch
    from unittest import mock
    from torch.profiler import record_function
    from frontier.profiling.common.device_timer import DeviceTimer
    from frontier.profiling.common.timer_stats_store import TimerStatsStore
    from frontier.profiling.moe.moe_wrapper import ACTIVE_STEPS, WARMUP_STEPS
    from frontier.profiling.utils import ProfileMethod
    from frontier.profiling.utils.record_function_tracer import RecordFunctionTracer
    from attribute_trace01 import STREAM_MARKER, annotation_name, associate_trace
    deps = (torch, mock, TimerStatsStore, DeviceTimer, RecordFunctionTracer, ProfileMethod, record_function,
            annotation_name, STREAM_MARKER, WARMUP_STEPS)
    options.output_dir.mkdir(parents=True, exist_ok=False)
    producer.set_process_visible_device(producer._get_available_gpus(args.num_gpus)[0], torch_module=torch)
    torch.cuda.set_device(0)
    identity = dict(host=socket.gethostname(), python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name(0), visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    source_revision=args.source_revision, active_steps=ACTIVE_STEPS, warmup_steps=WARMUP_STEPS)
    records = []

    def save(name, payload):
        (options.output_dir / name).write_text(json.dumps(payload, indent=1, default=_json) + "\n")

    for layer_range in GROUPS:
        wrapper = producer._get_moe_wrapper_class()(model_config=config, routed_layer_group=groups[layer_range], **kwargs)
        for index, variant in enumerate(VARIANTS):
            trace_dir = options.output_dir / f"group_{layer_range}" / f"{index}_{variant}"
            (trace_dir / "profiler_traces").mkdir(parents=True)
            record = dict(group=layer_range, order_index=index, variant=variant)
            records.append(record)
            run_variant(
                record, lambda: observe(wrapper, test_case, variant == "traced", trace_dir, deps, record),
                lambda: save("observations.json", dict(plan=plan, identity=identity, records=records)))
            print("SOURCE_EVENT_ATTRIBUTION", layer_range, index, variant, record["phase_final"],
                  len(record["recording_failures"]), json.dumps(record["row"].get("time_stats"), default=_json), flush=True)
        del wrapper
    attribution = []
    for record in records:
        if record["variant"] != "traced":
            continue
        entry = dict(group=record["group"], order_index=record["order_index"], trace_path=record["trace_path"])
        try:
            samples = next(c["times_ms"] for c in record["captures"] if c["method"] == "CUDA_EVENT")
            counts = {op: stats["kernel_count"] for op, stats in record["row"]["time_stats"].items()}
            entry.update(associate_trace(record["trace_path"], samples, counts,
                                         lambda trace, event: RecordFunctionTracer.find_children(None, trace, event),
                                         record["stream_captures"], record["marker_stream"]))
        except Exception as exc:
            entry["association_error"] = dict(error=repr(exc), traceback=traceback.format_exc())
        attribution.append(entry)
        save("attribution.json", dict(plan=plan, identity=identity, attribution=attribution))
    (options.output_dir / "COMPLETE").write_text("Diagnostic observations complete; no price admission.\n")


if __name__ == "__main__":
    main()

"""Diagnose event-allocation overhead on actual Step source callables; never publish prices."""
from pathlib import Path
import argparse, contextlib, json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h20032-active', type=Path, required=True)
    parser.add_argument('--h20032-dummy', type=Path, required=True)
    parser.add_argument('--h20064-active', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    from frontier.profiling.moe.inputs import read_routing_profile_inputs
    from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
    from frontier.profiling.common.model_config import ModelConfig
    config = ModelConfig.from_model_name('stepfun-ai/Step-5-Preview')
    group = next(g for g in resolve_routed_layer_groups(config) if g.layer_range == '88-90')
    cases = [('h20032_active_dummy_source', args.h20032_active, 16, 1, 'cuda_event'),
             ('h20064_active_source', args.h20064_active, 32, 0, 'cuda_event'),
             ('h20032_all_dummy_source', args.h20032_dummy, 16, 0, 'record_function')]
    selected = []
    for name, path, ep, lane, method in cases:
        items = read_routing_profile_inputs(path)
        assert len(items) == 1 and len(items[0].source_frames) == ep // 8
        frame = items[0].source_frames[lane]
        assert (frame.physical_rows, frame.live_rows) == ((6128, 6128) if name == 'h20064_active_source' else (1, 0))
        selected.append((name, items[0], ep, lane, method))
    if args.dry_run:
        print(json.dumps({'status': 'PLANNED', 'cases': [x[0] for x in selected],
                          'events': 'two scopes, two events, existing warmup+active counts',
                          'price_publication': False, 'routing_switch': False}))
        return
    import torch
    from unittest import mock
    from frontier.profiling.common.timer_stats_store import TimerStatsStore
    from frontier.profiling.moe.moe_wrapper import MoEWrapper, WARMUP_STEPS, ACTIVE_STEPS
    from frontier.profiling.utils import ProfileMethod
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for name, item, ep, lane, method in selected:
        out = args.output_dir / name
        out.mkdir()
        store = TimerStatsStore(profile_method=method)
        store.profile_method = ProfileMethod[method.upper()]
        store.clear_stats()
        wrapper = MoEWrapper(model_config=config, num_tensor_parallel_workers=1,
            expert_parallel_size=ep, profile_method=method, rank=0, output_dir=str(out),
            use_vllm_kernel=True, use_fp8=False, per_channel_quant=False,
            block_shape=None, routed_layer_group=group, routing_runtime_path='position_cyclic')
        with torch.inference_mode():
            frame = item.source_frames[lane]
            hidden = wrapper._materialize_gating_hidden_states(frame.physical_rows)
            wrapper.gating.bind_source_frame(frame, device=hidden.device)
            def run():
                wrapper._run_gating_with_runtime_context(hidden, gating_runtime_context=frame.gating_runtime_context)
            variants = ['baseline', 'prepared_events', 'prepared_events', 'baseline'] if method == 'cuda_event' else ['baseline', 'baseline']
            for index, variant in enumerate(variants):
                raw = []
                def capture(store):
                    times = store.get_times()
                    raw.append(times)
                    return store.get_stats_from_times(times)
                original_event = torch.cuda.Event
                event_count = 2 * 2 * (WARMUP_STEPS + ACTIVE_STEPS)
                prepared = []
                if variant == 'prepared_events':
                    for _ in range(event_count):
                        event = original_event(enable_timing=True)
                        event.record()
                        prepared.append(event)
                    torch.cuda.synchronize()
                consumed = []
                def event_factory(*positional, **kwargs):
                    assert not positional and kwargs == {'enable_timing': True}
                    assert len(consumed) < len(prepared), 'Unexpected event consumer outside the selected scopes'
                    event = prepared[len(consumed)]
                    consumed.append(event)
                    return event
                event_context = mock.patch.object(torch.cuda, 'Event', event_factory) if prepared else contextlib.nullcontext()
                with event_context, mock.patch.object(TimerStatsStore, 'get_stats', capture):
                    stats = wrapper._profile_cell_callable(run, ['moe_gating_linear', 'moe_gating_routing_topk'])
                if prepared:
                    assert len(consumed) == event_count
                for op in stats:
                    assert stats[op]['count'] == ACTIVE_STEPS and stats[op]['kernel_count'] > 0
                record = dict(case=name, ep=ep, source_lane=lane, input=item.to_json(),
                    physical_rows=frame.physical_rows, live_rows=frame.live_rows, method=method,
                    variant=variant, order_index=index, active_steps=ACTIVE_STEPS,
                    warmup_steps=WARMUP_STEPS, statistics=stats, event_samples_ms=raw,
                    prepared_events=len(prepared), consumed_events=len(consumed),
                    native_facts=wrapper.gating.native_facts, native_timing_diagnostic_only=True,
                    price_publication=False, routing_switch=False)
                records.append(record)
                (args.output_dir / 'observations.json').write_text(json.dumps(records, indent=2) + '\n')
                print('EVENT_ALLOCATION_PROBE', name, variant, json.dumps(stats), flush=True)
        del wrapper, hidden
        torch.cuda.empty_cache()
    (args.output_dir / 'COMPLETE').write_text('Diagnostic observations complete; no price admission.\n')


if __name__ == '__main__':
    main()

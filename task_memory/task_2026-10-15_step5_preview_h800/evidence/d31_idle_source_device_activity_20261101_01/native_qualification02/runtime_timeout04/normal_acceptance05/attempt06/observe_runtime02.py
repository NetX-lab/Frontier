"""Observe strict position-priced execution using the completed production cache.

Attempt 06 differs from observe_runtime01.py only in its output directory and in
stopping: SIGTERM or SIGINT raises ObserverStopped outside recording writes, so the
finally block still writes both input exports and the terminal state."""

from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import traceback

from frontier.config import SimulationConfig
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame, SCHEMA_VERSION
from frontier.simulator import Simulator
from frontier.utils.random import set_seeds
from tests.integration.step5_pd.frontier_workload import summarize

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = ROOT
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
COMMIT = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'


class ObserverStopped(BaseException):
    """A termination signal; derived from BaseException so no `except Exception` absorbs it."""


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(case):
    assert case in ('h200_32', 'h200_64')
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO).strip()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO / 'frontier/cc_backend/backends/collective-sim', text=True).strip() == '3dac53c544e546574cb6e8078cd14053d0916113'
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=REPO / 'frontier/cc_backend/backends/collective-sim', text=True).strip()
    normal = INPUT_ROOT / case / 'normal_init02'
    original_state = json.loads((normal / 'state01.json').read_text())
    assert original_state['status'] == 'COMPLETE' and original_state['normal_initialization_complete']
    assert original_state['seeded_keys_refit'] == 0
    assert digest(normal / 'command.json') == original_state['command_sha256']
    assert digest(INPUT_ROOT / case / 'predictor_options02.json') == original_state['options_sha256']
    output = ROOT / case / 'runtime02'
    output.mkdir(parents=True, exist_ok=False)
    argv = json.loads((normal / 'command.json').read_text())
    assert argv[:4] == [sys.executable, '-B', '-m', 'frontier.main']
    assert argv[argv.index('--replica_config_moe_routing_distribution_type') + 1] == 'position_cyclic'
    assert argv[argv.index('--metrics_config_cache_dir') + 1] == str(normal / 'cache')
    argv[argv.index('--metrics_config_output_dir') + 1] = str(output / 'metrics')
    argv[argv.index('--log_level') + 1] = 'warning'
    (output / 'command.json').write_text(json.dumps(argv, indent=2) + '\n')
    state = dict(status='RUNNING', purpose='ACTUAL_POSITION_PRICED_DEMAND_OBSERVATION',
        case=case, pid=os.getpid(), started_at_utc=stamp(), candidate_commit=COMMIT,
        cwd=str(REPO), python=sys.version, python_executable=sys.executable,
        source_command=str(normal / 'command.json'), source_command_sha256=digest(normal / 'command.json'),
        command_sha256=digest(output / 'command.json'), entry_sha256=digest(__file__),
        normal_result=str(normal / 'state01.json'), normal_result_sha256=digest(normal / 'state01.json'),
        cache=str(normal / 'cache'), model_relabeling=False, model_fitting_executed=False,
        configuration_parsed=False, simulator_initialization_complete=False,
        runtime_complete=False, position_prices_executed=False, observed_forward_groups=0,
        successful_position_calls=0, successful_operator_calls=0, cache_load_calls=0,
        canonical_position_schedule_coverage=False, routing_admission=False, price_publication=False,
        first_rejection=None, observation_verified=True, recording_failures=[], next_action='Construct the normal Simulator from the completed exact-config cache')

    def save():
        temporary = output / 'state01.json.pending'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(output / 'state01.json')

    save()
    stopping = {}
    recording = [0]

    def request_stop(signum, frame):
        if stopping:
            return
        stopping.update(signal=signal.Signals(signum).name, requested_at_utc=stamp())
        if not recording[0]:
            stopping['raised'] = True
            raise ObserverStopped(stopping['signal'])

    def observe(operation, action, *args, **kwargs):
        recording[0] += 1
        try:
            return action(*args, **kwargs)
        except Exception as error:
            state['recording_failures'].append(dict(operation=operation,
                exception_type=type(error).__name__, error=str(error)))
            state['observation_verified'] = False
            state['canonical_position_schedule_coverage'] = False
            if state['status'] == 'COMPLETE':
                state['status'] = 'UNVERIFIED'
        finally:
            recording[0] -= 1
            if stopping and not recording[0] and not stopping.get('raised'):
                stopping['raised'] = True
                raise ObserverStopped(stopping['signal'])

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    originals = (ExecutionTimePredictionModelManager._create_estimator_and_params,
        ExecutionTimePredictionModelManager._fit_single_model,
        SklearnMoEExecutionTimePredictor._predict_step5_position_execution,
        SklearnMoEExecutionTimePredictor._predict_step5_ffn_operator)
    groups, queries, indices = set(), set(), {}
    inputs = {'PREFILL': [], 'DECODE': []}
    current = {}
    methods = Counter()
    with ExitStack() as streams:
        loads = (output / 'cache_loads.jsonl').open('x')
        streams.callback(observe, 'cache_stream_close', loads.close)
        forwards = gzip.open(output / 'source_forwards.jsonl.gz', 'xt')
        streams.callback(observe, 'forward_stream_close', forwards.close)
        operators = gzip.open(output / 'operator_queries.jsonl.gz', 'xt')
        streams.callback(observe, 'operator_stream_close', operators.close)

        def refuse_fit(self, execution_time_predictor_config):
            state['cache_miss_reached'] = True
            observe('cache_miss_state', save)
            raise RuntimeError('Exact-config Simulator cache miss reached estimator creation; no model was fitted')

        def record_load(self, model_name, df, feature_cols, target_col, execution_time_predictor_config,
                training_context, persist_exact_lookup, layer_contract):
            value = originals[1](self, model_name, df, feature_cols, target_col,
                execution_time_predictor_config, training_context, persist_exact_lookup, layer_contract)

            def retain_load():
                model, precision = value
                row = dict(model_name=model_name, model_hash=model._frontier_model_hash,
                    method=self._active_measurement_type.value, rows=len(df), target=target_col,
                    features=list(feature_cols), cluster=(training_context or {}).get('cluster_type'))
                loads.write(json.dumps(row, separators=(',', ':')) + '\n')
                loads.flush()
                state['cache_load_calls'] += 1
                if state['cache_load_calls'] % 20 == 0:
                    save()

            observe('cache_load', retain_load)
            return value

        def record_position(self, batch, lane, *, layer_id, include_attention, include_stage_owned, pipeline_stage):
            nonlocal current
            previous = current
            current = {}

            def retain_source():
                source = lane.routing_source
                role = self._cluster_type.name
                group = source.source_lanes[0].forward_group_id
                current.update(role=role, forward_group_id=group, layer_id=layer_id,
                    ep_rank=lane.ep_id, source_lane=lane.ep_id // self._replica_config.attn_tensor_parallel_size,
                    ordered_local_counts=list(lane.local_token_counts),
                    gathered_physical_rows=source.gathered_physical_rows, source_live_rows=source.live_rows,
                    graph_modes=[s.graph_mode for s in source.source_lanes],
                    source_physical_rows=[s.physical_rows for s in source.source_lanes])
                assert source.policy_id == 'position_cyclic'
                key = (role, group)
                if key not in groups:
                    frames = tuple(MoESourceFrame(s.lane_id,
                        tuple(i.length for i in s.intervals), tuple(i.start for i in s.intervals),
                        s.physical_rows, s.gating_runtime_context) for s in source.source_lanes)
                    shape_key = (role, source.gathered_physical_rows, frames)
                    if shape_key not in indices:
                        index = len(inputs[role])
                        item = MoERoutingProfileInput(f'{case}_{role.lower()}_actual_{index:05d}',
                            frames, source.gathered_physical_rows, 'operator_curves')
                        inputs[role].append(item.to_json())
                        indices[shape_key] = index
                    forwards.write(json.dumps(dict(role=role, forward_group_id=group,
                        input_index=indices[shape_key], graph_modes=[s.graph_mode for s in source.source_lanes],
                        source_batch_ids=[s.source_batch_id for s in source.source_lanes],
                        gathered_physical_rows=source.gathered_physical_rows), separators=(',', ':')) + '\n')
                    forwards.flush()
                    groups.add(key)
                    state['observed_forward_groups'] = len(groups)
                    save()

            observe('position_source', retain_source)
            try:
                value = originals[2](self, batch, lane, layer_id=layer_id, include_attention=include_attention,
                    include_stage_owned=include_stage_owned, pipeline_stage=pipeline_stage)
            except Exception as error:
                def retain_position_rejection():
                    if state['first_rejection'] is None:
                        state['first_rejection'] = dict(rejection_kind='position_binding',
                            position_call=dict(current), exception_type=type(error).__name__, error=str(error))
                        save()

                observe('position_rejection', retain_position_rejection)
                raise
            else:
                state['successful_position_calls'] += 1
                return value
            finally:
                current = previous

        def record_operator(self, model_name, features, *, context=None, native_binding=None,
                gathered_width=None, ordered_counts=None, all_dummy=None):
            row = {}

            def retain_query():
                metadata = self._step5_layer_metadata
                row.update(role=self._cluster_type.name, method=self._active_measurement_type.value,
                    operator=model_name, layer_id=None if metadata is None else metadata.attention_spec.global_layer_id,
                    features={k: float(v) for k, v in features.items()}, gathered_width=gathered_width,
                    ordered_counts=None if ordered_counts is None else list(ordered_counts), all_dummy=all_dummy,
                    position_call=dict(current),
                    selected_native_metadata=None if native_binding is None else native_binding.get('selected_native_metadata'))

            observe('operator_context', retain_query)
            try:
                value = originals[3](self, model_name, features, context=context, native_binding=native_binding,
                    gathered_width=gathered_width, ordered_counts=ordered_counts, all_dummy=all_dummy)
            except Exception as error:
                def retain_operator_rejection():
                    row.update(rejection_kind='operator', supported=False,
                        exception_type=type(error).__name__, error=str(error))
                    if state['first_rejection'] is None:
                        state['first_rejection'] = row
                    operators.write(json.dumps(row, separators=(',', ':')) + '\n')
                    operators.flush()
                    save()

                observe('operator_rejection', retain_operator_rejection)
                raise

            def retain_operator_result():
                state['successful_operator_calls'] += 1
                if current:
                    state['position_prices_executed'] = True
                methods[row['method']] += 1
                row.update(supported=True, duration_ms=value, cost=self._step5_ffn_costs[model_name])
                query_key = (row['role'], row['method'], model_name, row['layer_id'],
                    tuple(row['features'].items()), gathered_width,
                    None if ordered_counts is None else tuple(ordered_counts), all_dummy)
                if query_key not in queries:
                    operators.write(json.dumps(row, separators=(',', ':')) + '\n')
                    queries.add(query_key)

            observe('operator_result', retain_operator_result)
            return value

        ExecutionTimePredictionModelManager._create_estimator_and_params = refuse_fit
        ExecutionTimePredictionModelManager._fit_single_model = record_load
        SklearnMoEExecutionTimePredictor._predict_step5_position_execution = record_position
        SklearnMoEExecutionTimePredictor._predict_step5_ffn_operator = record_operator
        try:
            sys.argv = argv[3:]
            config = SimulationConfig.create_from_cli_args()
            assert all(c.replica_config.moe_routing_distribution_type == 'position_cyclic'
                and not c.execution_time_predictor_config.enable_dummy_mode for c in config.get_clusters().values())
            state['configuration_parsed'] = True
            set_seeds(config.seed)
            observe('parsed_configuration_state', save)
            simulator = Simulator(config)
            state['simulator_initialization_complete'] = True
            state['next_action'] = 'Execute the exact position-priced workload and retain strict query rejections'
            observe('initialized_simulator_state', save)
            simulator.run()
            request_files = list((output / 'metrics').rglob('request_metrics.csv'))
            assert len(request_files) == 1
            trace = Path(argv[argv.index('--trace_request_generator_config_trace_file') + 1])
            with trace.open() as stream:
                arrivals = list(csv.DictReader(stream))
            with request_files[0].open() as stream:
                requests = list(csv.DictReader(stream))
            assert len(requests) == len(arrivals)
            assert {int(row['Request Id']) for row in requests} == set(range(len(arrivals)))
            for row in requests:
                expected = arrivals[int(row['Request Id'])]
                assert int(row['request_num_prefill_tokens']) == int(expected['num_prefill_tokens'])
                assert int(row['request_num_decode_tokens']) == int(expected['num_decode_tokens'])
            metrics = summarize(request_files[0].parent, trace)
            state['request_identity_and_tokens_verified'] = True
            state.update(runtime_complete=True, request_metrics=metrics,
                canonical_position_schedule_coverage=bool(inputs['PREFILL'] and inputs['DECODE']
                    and state['position_prices_executed'] and state['successful_position_calls'] > 0
                    and state['observation_verified'] and state['first_rejection'] is None
                    and not state.get('cache_miss_reached')),
                status='COMPLETE', next_action='Review actual coverage, all retained admission limits and routing before clean G/E')
        except ObserverStopped:
            state.update(status='STOPPED', stop_signal=stopping['signal'], stop_requested_at_utc=stopping['requested_at_utc'],
                next_action='Audit the retained prefix; a stopped run cannot prove coverage of the unexecuted schedule')
        except Exception as error:
            state.update(status='FAILED', exception_type=type(error).__name__, error=str(error),
                next_action='Diagnose the original initialization or query rejection; preserve the complete prior missing-key inventory')
            observe('original_traceback_file', (output / 'exception.txt').write_text, traceback.format_exc())
            observe('original_traceback_stderr', traceback.print_exc)
        finally:
            # A signal during finalization is ignored; `timeout -k` remains the backstop.
            stopping.setdefault('raised', True)
            ExecutionTimePredictionModelManager._create_estimator_and_params = originals[0]
            ExecutionTimePredictionModelManager._fit_single_model = originals[1]
            SklearnMoEExecutionTimePredictor._predict_step5_position_execution = originals[2]
            SklearnMoEExecutionTimePredictor._predict_step5_ffn_operator = originals[3]
            for role, items in inputs.items():
                def retain_inputs():
                    with gzip.open(output / f'{role.lower()}_inputs.json.gz', 'xt') as stream:
                        json.dump(dict(schema_version=SCHEMA_VERSION, routing_runtime_path='position_cyclic', inputs=items), stream)

                observe(f'{role.lower()}_inputs_export', retain_inputs)
            streams.close()
            state.update(finished_at_utc=stamp(), unique_successful_operator_queries=len(queries),
                successful_method_calls=dict(methods), observed_unique_inputs={k: len(v) for k, v in inputs.items()},
                limitation='A strict rejected prefix does not enumerate later unexecuted position-priced demands')
            if not state['observation_verified'] and state['status'] == 'COMPLETE':
                state['status'] = 'UNVERIFIED'
            observe('terminal_state', save)
    print(json.dumps({k: state.get(k) for k in ('case', 'status', 'simulator_initialization_complete',
        'runtime_complete', 'position_prices_executed', 'successful_operator_calls', 'error')}, indent=2), flush=True)
    return 0 if state['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
